# Trip Planner Agent

A multi-agent AI travel planner. Describe your trip in one message and get flights, hotels, weather, a budget check and a day-by-day itinerary. You approve the plan, or ask for changes, before the final plan is written.

> Plan a 7 days trip from Nepal to Thailand under 2 lakhs

## How it works

A supervisor agent reads each message and runs only the agents it needs, in a LangGraph workflow:

```mermaid
flowchart TD
    User([Your message]) --> Supervisor[Supervisor agent<br>with guardrail]
    Supervisor -- off topic --> Blocked([Blocked])
    Supervisor -- chosen agents --> Agents[Flight, hotel, weather,<br>budget and itinerary agents]
    Supervisor -- general question --> Final
    Agents -- trip plan --> Approval{Human approval}
    Agents -- small question --> Final[Final agent]
    Approval -- approve --> Final
    Approval -- request changes --> Supervisor
    Final --> Plan([Final answer])
```

| Agent | What it does |
|---|---|
| Supervisor agent | Blocks messages that are not about travel, then chooses which agents to run and finds the destination city |
| Flight agent | Finds the airports and writes a flight report: airlines, duration, fare range, peak season and booking advice |
| Hotel agent | Searches the web for hotels |
| Weather agent | Gets the current weather and a 5-day forecast with daily low and high temperatures |
| Budget agent | Estimates each cost, checks it against your budget, and lists budget risks and ways to save |
| Itinerary agent | Writes a day-by-day plan that fits the weather and budget |
| Final agent | Combines everything into one clear answer |

### What runs for each message

| Message | Agents |
|---|---|
| "Write me a Python program" | None, blocked by the guardrail |
| "Best hotels in Pokhara" | Hotel, then final |
| "What food should I try in Bangkok?" | Final only |
| "Plan a 7 days trip from Nepal to Thailand under 2 lakhs" | Flight, hotel, weather, budget, itinerary, then human approval |

### Guardrail

The guardrail is an LLM check, not a keyword list. It allows travel topics such as trips, flights, hotels, weather, itineraries, food, places to visit, visas, packing and travel budget. Everything else gets a short message asking for a travel question.

### Human approval

For a full trip, the workflow pauses after the itinerary. The page shows the draft itinerary, budget, flight report, hotels and weather, then asks: **"Happy with this plan?"**

- **Approve plan** sends everything to the final agent, which writes the final plan.
- **Request changes**, such as "Choose cheaper hotels", sends the change back to the supervisor. It reruns only the agents the change affects, plus the budget and itinerary agents, and keeps the other results.

| Change request | Agents that run again |
|---|---|
| "Choose cheaper hotels" | Hotel, budget, itinerary |
| "Find cheaper flights" | Flight, budget, itinerary |
| "Add more beaches" | Budget, itinerary |
| "Go to Japan instead" | All five |

The paused plan is saved in PostgreSQL, so it can still be approved after the app restarts.

### Budget

The LLM estimates each cost (flights, hotels, food, local transport, activities and visa) in your budget's currency. Python adds them up, so the total is always the sum of the rows. The report says whether the trip is within budget or over it, and by how much.

## Tech stack

- **Agents:** LangGraph, with `openai/gpt-oss-20b` on Groq
- **Tools:** MCP servers, connected with `langchain-mcp-adapters`
- **Backend:** FastAPI
- **Frontend:** HTML, CSS and JavaScript
- **Database:** PostgreSQL, which stores the conversation state and paused plans

### MCP servers

| Server | Used by | How it runs |
|---|---|---|
| Tavily | Flight and hotel agents (web search) | Tavily's hosted server, over HTTP |
| Aviationstack | Flight agent (airline routes) | `aviationstack-mcp` package, started locally |
| Weather | Weather agent | `custom_weather_mcp.py`, this project's own server for OpenWeather |

The flight agent also gets live flights from Aviationstack with `tools/flight_tool.py`.

## Setup

### 1. Get the code

```bash
git clone https://github.com/Santosh-Chapagain/Trip-Planer-Agent.git
cd Trip-Planer-Agent
```

### 2. Add your keys

Create a file named `.env` in the project folder:

```env
GROQ_API_KEY=your_groq_key
TAVILY_API_KEY=your_tavily_key
AVIATIONSTACK_API_KEY=your_aviationstack_key
OPENWEATHER_API_KEY=your_openweather_key
DATABASE_URL=postgresql://user:password@host:5432/database

# Optional: departure airport when the message only names a destination (default: DAC, Dhaka)
DEFAULT_ORIGIN_IATA=KTM
```

The app connects to PostgreSQL over SSL. If your database doesn't support SSL, add `?sslmode=disable` to the end of `DATABASE_URL`.

Never commit `.env`. It is already listed in `.gitignore`.

### 3. Run the app

**With Docker:**

```bash
docker compose up --build
```

**Without Docker** (Python 3.13):

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Then open http://localhost:8000.

### 4. Test from the terminal

```bash
python test.py
```

`test.py` runs one trip. A full trip stops at human approval, so it prints the draft itinerary, not the final plan.

## API

Interactive docs are at http://localhost:8000/docs.

### `POST /api/plan`

Starts a new request.

```json
{
  "query": "Plan a 7 days trip from Nepal to Thailand under 2 lakhs",
  "thread_id": null
}
```

`query` can be up to 350 characters. Leave `thread_id` empty for a new trip.

### `POST /api/approve`

Continues a plan that is waiting for approval.

```json
{
  "thread_id": "user_3f2a...",
  "approved": false,
  "changes": "Choose cheaper hotels"
}
```

Send `"approved": true` to get the final plan. To ask for changes, send `"approved": false` and describe them in `changes` (up to 200 characters).

### Response

Both endpoints return the same shape:

```json
{
  "thread_id": "user_3f2a...",
  "waiting_for_approval": true,
  "is_blocked": false,
  "answer": "The draft itinerary while waiting, otherwise the final answer, in markdown",
  "flight_results": "Flight report",
  "hotel_results": "Hotels found",
  "weather_results": "Current weather and forecast, as JSON text",
  "budget_results": "Budget report",
  "itinerary": "Day-by-day plan"
}
```

A result is an empty string when its agent didn't run.

## Project structure

```
├── app.py                   FastAPI routes
├── backend.py               Agents, guardrail, human approval and LangGraph workflow
├── mcp_client_test.py       Connects to the Tavily, Aviationstack and weather MCP servers
├── custom_weather_mcp.py    Weather MCP server (OpenWeather)
├── tools/
│   ├── flight_tool.py       Aviationstack live flight search
│   └── tavily.py            Old Tavily search, replaced by the MCP server
├── template/index.html      Web page
├── static/
│   ├── style.css            Page styling
│   └── script.js            Sends requests, shows results and the approval box
├── test.py                  Runs the agents from the terminal
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## Current limits

- **Prices are estimates.** Aviationstack doesn't return fares, so the airfare and the budget are LLM estimates. Currency conversion is also estimated, not live.
- **Airline routes need a paid Aviationstack plan.** On the free plan the route search returns an error, and the flight agent relies on live flights and web results instead. The free plan allows 100 requests a month, and a full trip uses about 2.
- **Current flights only.** Live flights are today's flights, not flights on your travel dates.
- **Weather covers one city for 5 days.** For later dates, the plan uses typical weather for the season and says it is an estimate.
- **No follow-up questions yet.** The agents only read the newest message, so include the full trip details each time. Change requests during approval do work.
- **Free LLM plan limits.** A full trip makes about 7 LLM calls. If Groq returns a rate limit error, wait a minute and try again.
- **Long waits before approving** may drop the database connection. The plan stays saved, but the app needs a restart.

## Planned

- Output guardrail
- LangSmith tracing
