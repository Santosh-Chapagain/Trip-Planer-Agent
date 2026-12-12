# Trip Planner Agent

A multi-agent AI travel planner. Describe your trip in one message and get flights, hotels, a day-by-day itinerary and an estimated budget.

> Plan a 7 days trip from Nepal to Thailand under 2 lakhs

## How it works

Four agents run one after another in a LangGraph workflow:

```mermaid
flowchart LR
    User([Your message]) --> Flight[Flight agent]
    Flight --> Hotel[Hotel agent]
    Hotel --> Itinerary[Itinerary agent]
    Itinerary --> Final[Final agent]
    Final --> Plan([Trip plan])
```

| Agent | What it does |
|---|---|
| Flight agent | Finds the route in your message and gets live flights from AviationStack |
| Hotel agent | Searches the web for hotels with Tavily |
| Itinerary agent | Writes a day-by-day plan from the flights and hotels |
| Final agent | Combines everything into one clear answer |

## Tech stack

- **Agents:** LangGraph, with a Groq-hosted LLM
- **Backend:** FastAPI
- **Frontend:** HTML, CSS and JavaScript
- **Database:** PostgreSQL, which stores the conversation state
- **Data:** AviationStack for flights, Tavily for web search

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

## API

Interactive docs are at http://localhost:8000/docs.

### `POST /api/plan`

Request:

```json
{
  "query": "Plan a 7 days trip from Nepal to Thailand under 2 lakhs",
  "thread_id": null
}
```

`query` can be up to 350 characters. Leave `thread_id` empty for a new trip, or send back the one you received to keep using the same thread.

Response:

```json
{
  "thread_id": "user_3f2a...",
  "answer": "The full trip plan, in markdown",
  "flight_results": "Flights found by the flight agent",
  "hotel_results": "Hotel information found by the hotel agent"
}
```

## Project structure

```
├── app.py                 FastAPI routes
├── backend.py             Agents and LangGraph workflow
├── tools/
│   ├── flight_tool.py     AviationStack flight search
│   └── tavily.py          Tavily web search
├── template/index.html    Web page
├── static/
│   ├── style.css          Page styling
│   └── script.js          Sends requests and shows the plan
├── test.py                Runs the agents from the terminal
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## Current limits

- **Direct flights only.** Routes that need a connection, such as Nepal to the US, may show no flights.
- **No ticket prices.** AviationStack returns flight status, not fares, so flight costs in the plan are estimates.
- **Current flights only.** Results are live flights, not flights on your travel dates.
- **No follow-up questions yet.** Conversations are saved, but the agents only read the newest message, so include the full trip details each time.

## Planned

- Supervisor agent to route tasks
- Budget and weather agents
- MCP servers for the external tools
- Input and output guardrails
- Human approval before the final plan
- LangSmith tracing
