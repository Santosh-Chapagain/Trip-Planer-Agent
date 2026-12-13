import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import run_travel_agent, continue_travel_agent

BASE_DIR = Path(__file__).parent
logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="Trip Planner")

# Serves style.css and script.js
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


# What the page sends
class TripRequest(BaseModel):
    query: str = Field(min_length=1, max_length=350)
    thread_id: str | None = None


# What the page sends when the user approves the plan or asks for changes
class ApprovalRequest(BaseModel):
    thread_id: str
    approved: bool
    changes: str = Field(default="", max_length=200)


# What the page gets back
class TripResponse(BaseModel):
    thread_id: str
    waiting_for_approval: bool
    is_blocked: bool
    answer: str
    flight_results: str
    hotel_results: str
    weather_results: str
    budget_results: str
    itinerary: str


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "template" / "index.html")


# Plain "def" (not "async def") so a long trip plan does not block other users
@app.post("/api/plan", response_model=TripResponse)
def plan_trip(request: TripRequest):
    try:
        return run_travel_agent(request.query, request.thread_id)
    except Exception:
        # The full error goes to the terminal, the user sees a simple message
        logger.exception("Trip planning failed")
        raise HTTPException(
            status_code=500,
            detail="We couldn't plan this trip. Please try again in a moment.",
        )


@app.post("/api/approve", response_model=TripResponse)
def approve_trip(request: ApprovalRequest):
    try:
        return continue_travel_agent(request.thread_id, request.approved, request.changes)
    except Exception:
        logger.exception("Trip approval failed")
        raise HTTPException(
            status_code=500,
            detail="We couldn't continue this trip. Please try again in a moment.",
        )
