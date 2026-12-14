import json
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import run_travel_agent

BASE_DIR = Path(__file__).parent
logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="Trip Planner")

# Serves style.css and script.js
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


# What the page sends
class TripRequest(BaseModel):
    query: str = Field(min_length=1, max_length=350)
    thread_id: str | None = None
    # Sent only if the user shares their location
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)
    city: str | None = Field(default=None, max_length=60)


@app.get("/")
def home():
    # no-cache: the browser checks for a new page each time, so it gets the newest ?v= files
    return FileResponse(BASE_DIR / "template" / "index.html", headers={"Cache-Control": "no-cache"})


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
    return stream_response(run_travel_agent(
        request.query, request.thread_id, request.lat, request.lon, request.city
    ))
