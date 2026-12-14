# Trip Planner Agent

A multi-agent AI travel agent you chat with. Describe your trip and get flights, hotels, weather, a budget check and a day-by-day itinerary. Then keep chatting to change anything, and approve the plan before the final version is written.

> Plan a 7 days trip from Nepal to Thailand under 2 lakhs
>
> Make day 3 more relaxing
>
> Choose cheaper hotels

## How it works

A supervisor agent reads each chat message and runs only the agents it needs, in a LangGraph workflow:

```mermaid
flowchart TD
    User([Chat message]) --> Supervisor[Supervisor agent<br>with guardrail]
    Supervisor -- off topic --> Blocked([Blocked])
    Supervisor -- chosen agents --> Agents[Flight, hotel, weather,<br>budget and itinerary agents]
    Supervisor -- question --> Final
    Agents -- new itinerary --> Approval{Human approval}
    Agents -- small question --> Final[Final agent]
    Approval -- approve --> Final
    Approval -. or send a new message .-> User
    Final --> Plan([Answer])
```

While the agents work, the page shows each one as it starts and finishes, like this:

```
▾ Working on it... 12s
  ✓ Supervisor is reading your message
  ✓ Flight agent is checking airlines and fares
  ● Hotel agent is searching places to stay
```

| Agent | What it does |
|---|---|
| Supervisor agent | Blocks messages that are not about travel, updates the trip request with the new message, chooses which agents to run and finds the destination city |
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

### Chat

The trip is saved between messages. After every message, the supervisor rewrites the full trip request, for example *"Plan a 7 days trip from Nepal to Thailand under 2 lakhs, with cheaper hotels"*. The other agents read this request, so they always see the whole trip.

A change reruns only the agents it affects, plus the budget and itinerary agents. The other results are kept, and the itinerary agent changes only what was asked.

| Message after a plan | Agents that run |
|---|---|
| "Make day 3 more relaxing" | Budget, itinerary |
| "Choose cheaper hotels" | Hotel, budget, itinerary |
| "Find cheaper flights" | Flight, budget, itinerary |
| "Is day 2 too busy?" | None, answered from the saved plan |
| "Go to Japan instead" | All five, with the old results cleared |

### Human approval

Every new itinerary pauses the workflow. The page shows the draft itinerary with the budget, flight report, hotels and weather, then asks: **"Happy with this plan?"**

- **Approve plan** sends everything to the final agent, which writes the final plan.
- **To change it instead,** the user just sends a new chat message.

The paused plan is saved in PostgreSQL, so it can still be approved after the app restarts.

### Saved trips

Each chat is saved in the browser's `localStorage`, so refreshing the page brings it back. **My trips** lists saved chats, newest first, and opens or deletes them. **New trip** starts a new chat.

- The browser saves what was shown: each message, its steps and its answer.
- The agents' memory stays in PostgreSQL under the chat's `thread_id`, so a reopened trip can still be changed or approved.
- Up to 20 trips are kept. If storage is full, the oldest trips are dropped.
- A chat that was only blocked by the guardrail is not saved.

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

`test.py` runs one trip and prints each step as it runs. A full trip stops at human approval, so it prints the draft itinerary, not the final plan.

## API

### `POST /api/plan`

Sends a chat message.

```json
{
  "query": "Plan a 7 days trip from Nepal to Thailand under 2 lakhs",
  "thread_id": null
}
```

`query` can be up to 350 characters. Leave `thread_id` empty for a new chat, and send back the one you received for follow-up messages.

### `POST /api/approve`

Approves a plan that is waiting for approval.

```json
{
  "thread_id": "user_3f2a...",
  "approved": true
}
```

`"approved": false` with a `changes` text (up to 200 characters) works too. It is handled like a new chat message.

### Response

Both endpoints stream events while the agents work, one JSON object per line (`application/x-ndjson`):

```
{"type": "step_start", "agent": "flight_agent", "label": "Flight agent is checking airlines and fares"}
{"type": "step_done", "agent": "flight_agent"}
...
{"type": "answer", "thread_id": "user_3f2a...", "waiting_for_approval": true, ...}
```

The last event is the answer:

```json
{
  "type": "answer",
  "thread_id": "user_3f2a...",
  "waiting_for_approval": true,
  "is_blocked": false,
  "answer": "The draft itinerary while waiting, otherwise the answer, in markdown",
  "flight_results": "Flight report",
  "hotel_results": "Hotels found",
  "weather_results": "Current weather and forecast, as JSON text",
  "budget_results": "Budget report",
  "itinerary": "Day-by-day plan",
  "llm_calls": 7
}
```

Results from earlier messages in the same chat are kept. A result is an empty string when its agent hasn't run in this chat. If something fails, the last event is `{"type": "error", "message": "..."}` instead.

## Project structure

```
├── app.py                   FastAPI routes, streams the agent events
├── backend.py               Agents, guardrail, chat, human approval and LangGraph workflow
├── mcp_client.py            Connects to the Tavily, Aviationstack and weather MCP servers
├── custom_weather_mcp.py    Weather MCP server (OpenWeather)
├── tools/
│   ├── flight_tool.py       Aviationstack live flight search
│   └── tavily.py            Old Tavily search, replaced by the MCP server
├── template/index.html      Web page
├── static/
│   ├── style.css            Page styling
│   └── script.js            Chat, live agent steps, results, Approve button and saved trips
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
- **One trip per chat.** Asking about a different trip in the same chat starts a new trip and clears the old one.
- **Saved trips stay in one browser.** They don't appear on another device or browser, and anyone using the same browser can see them. Deleting a trip removes only the browser copy; the agent memory stays in PostgreSQL.
- **Free LLM plan limits.** A full trip makes about 7 LLM calls. If Groq returns a rate limit error, wait a minute and try again.
- **Long waits before approving** may drop the database connection. The plan stays saved, but the app needs a restart.

## Planned

- Output guardrail
- LangSmith tracing
