from datetime import date
from typing import Literal
import os

import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

load_dotenv()

mcp = FastMCP("Expense Tracker MCP Server")

DATABASE_URL = os.getenv("DATABASE_URL")

# The highest amount we accept for one expense or a budget, in NPR
MAX_AMOUNT = 10_000_000

Category = Literal["food", "transport", "hotel", "activities", "shopping", "other"]


def connect():
    return psycopg.connect(DATABASE_URL, autocommit=True, row_factory=dict_row)


# The tables are made the first time the server starts. Every query also checks
# trip_id, so one trip can never read or change another trip's expenses.
with connect() as conn:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS expenses (
            id SERIAL PRIMARY KEY,
            trip_id TEXT NOT NULL,
            amount NUMERIC(12, 2) NOT NULL CHECK (amount > 0),
            category TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT '',
            spent_on DATE NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS expenses_trip_id ON expenses (trip_id)")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS expense_budgets (
            trip_id TEXT PRIMARY KEY,
            amount NUMERIC(12, 2) NOT NULL CHECK (amount > 0)
        )
    """)


# One expense as plain JSON values, because the database gives Decimal and date
def as_json(row):
    return {
        "id": row["id"],
        "amount": float(row["amount"]),
        "category": row["category"],
        "note": row["note"],
        "spent_on": row["spent_on"].isoformat(),
    }


def bad_amount(amount):
    return not 0 < amount < MAX_AMOUNT


@mcp.tool()
def add_expense(trip_id: str, amount: float, category: Category, note: str = "", spent_on: str = ""):
    """Save one thing the user paid for on the trip, in NPR.
    note: a few words, such as dinner in Manang. spent_on: a date such as 2026-12-20, empty for today."""
    if bad_amount(amount):
        return {"error": f"The amount must be more than 0 and less than {MAX_AMOUNT:,} NPR"}
    try:
        day = date.fromisoformat(spent_on) if spent_on else date.today()
    except ValueError:
        return {"error": "spent_on must be a date such as 2026-12-20"}

    with connect() as conn:
        row = conn.execute(
            "INSERT INTO expenses (trip_id, amount, category, note, spent_on) "
            "VALUES (%s, %s, %s, %s, %s) RETURNING *",
            (trip_id, amount, category, note[:100], day),
        ).fetchone()
    return {"added": as_json(row)}


@mcp.tool()
def set_budget(trip_id: str, amount: float):
    """Save the user's total budget for the trip, in NPR. A new budget replaces the old one."""
    if bad_amount(amount):
        return {"error": f"The budget must be more than 0 and less than {MAX_AMOUNT:,} NPR"}

    with connect() as conn:
        conn.execute(
            "INSERT INTO expense_budgets (trip_id, amount) VALUES (%s, %s) "
            "ON CONFLICT (trip_id) DO UPDATE SET amount = EXCLUDED.amount",
            (trip_id, amount),
        )
    return {"budget": amount}


@mcp.tool()
def list_expenses(trip_id: str):
    """What the user spent on the trip: the total, each category, the budget, what is left
    and the last 5 expenses with their ids."""
    with connect() as conn:
        categories = conn.execute(
            "SELECT category, SUM(amount) AS spent FROM expenses WHERE trip_id = %s "
            "GROUP BY category ORDER BY spent DESC",
            (trip_id,),
        ).fetchall()
        recent = conn.execute(
            "SELECT * FROM expenses WHERE trip_id = %s ORDER BY spent_on DESC, id DESC LIMIT 5",
            (trip_id,),
        ).fetchall()
        budget_row = conn.execute(
            "SELECT amount FROM expense_budgets WHERE trip_id = %s", (trip_id,)
        ).fetchone()

    total = sum(float(row["spent"]) for row in categories)
    budget = float(budget_row["amount"]) if budget_row else None
    return {
        "currency": "NPR",
        "total": total,
        "budget": budget,
        "left": budget - total if budget is not None else None,
        "by_category": {row["category"]: float(row["spent"]) for row in categories},
        "recent": [as_json(row) for row in recent],
    }


@mcp.tool()
def delete_expense(trip_id: str, expense_id: int):
    """Remove one expense by its id. Call list_expenses first to find the id."""
    with connect() as conn:
        row = conn.execute(
            "DELETE FROM expenses WHERE id = %s AND trip_id = %s RETURNING *",
            (expense_id, trip_id),
        ).fetchone()
    if not row:
        return {"error": f"No expense with id {expense_id} in this trip"}
    return {"deleted": as_json(row)}


if __name__ == "__main__":
    mcp.run()
