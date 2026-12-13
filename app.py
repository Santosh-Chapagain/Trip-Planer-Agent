import json
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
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


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "template" / "index.html")


# Sends each event as one line of JSON, as soon as it is ready.
# FastAPI runs this in a worker thread, so a long trip doesn't block other users.
def send_events(events):
    try:
        for event in events:
            yield json.dumps(event) + "\n"
    except Exception:
        # The full error goes to the terminal, the user sees a simple message
        logger.exception("Trip planning failed")
        message = "We couldn't finish this. Please try again in a moment."
        yield json.dumps({"type": "error", "message": message}) + "\n"


def stream_response(events):
    return StreamingResponse(
        send_events(events),
        media_type="application/x-ndjson",
        # Stops proxies from holding the events back until the end
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/plan")
def plan_trip(request: TripRequest):
    return stream_response(run_travel_agent(request.query, request.thread_id))


@app.post("/api/approve")
def approve_trip(request: ApprovalRequest):
    return stream_response(
        continue_travel_agent(request.thread_id, request.approved, request.changes)
    )
