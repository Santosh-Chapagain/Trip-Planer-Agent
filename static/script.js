const form = document.getElementById("chat-form");
const messageBox = document.getElementById("message");
const sendButton = document.getElementById("send");
const newTripButton = document.getElementById("new-trip");
const myTripsButton = document.getElementById("my-trips");
const locationButton = document.getElementById("location-button");
const tripsPanel = document.getElementById("trips");
const tripList = document.getElementById("trip-list");
const noTrips = document.getElementById("no-trips");
const welcome = document.getElementById("welcome");
const messages = document.getElementById("messages");
const homeCity = document.getElementById("home-city");
const useLocation = document.getElementById("use-location");
const locationNote = document.getElementById("location-note");

// The backend creates this ID. Sending it back continues the same chat.
let threadId = null;

// The results from the previous answer, so each answer shows only what changed
let lastPlan = null;

// True while the agents are working
let isBusy = false;

// The side results the backend sends, and their titles
const PANELS = [
  ["budget_results", "Budget"],
  ["transport_results", "Transport report"],
  ["hotel_results", "Hotels found"],
  ["places_results", "Places to visit"],
  ["weather_results", "Weather"],
];


// ---------- Talking to FastAPI ----------

// Sends data to FastAPI and calls onEvent for every event it sends back.
// The backend sends one JSON event per line while the agents work.
async function streamRequest(url, data, onEvent) {
  let response;

  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
  } catch {
    throw new Error("Can't reach the server. Check your internet connection, then try again.");
  }

  if (!response.ok) {
    throw new Error("Something went wrong. Please try again.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop(); // the last line may not be complete yet

    for (const line of lines) {
      if (line.trim()) onEvent(JSON.parse(line));
    }
  }
}


// ---------- Building messages ----------

// Adds an empty message to the chat. "who" is "user" or "bot".
function addMessage(who) {
  const message = document.createElement("div");
  message.className = `message ${who}`;
  messages.append(message);
  return message;
}


function addUserMessage(text) {
  addMessage("user").textContent = text;
}


// The list of agents at the top of an answer, like "thinking" in a chat app.
// It is open while the agents work, then folds up.
function makeSteps(waitingText) {
  const box = document.createElement("details");
  box.className = "steps";
  box.open = true;

  const summary = document.createElement("summary");
  summary.textContent = waitingText;

  const list = document.createElement("ol");
  box.append(summary, list);

  // Counts the seconds while the agents work
  const started = Date.now();
  const seconds = () => Math.round((Date.now() - started) / 1000);
  const timer = setInterval(() => {
    summary.textContent = `${waitingText} ${seconds()}s`;
  }, 1000);

  return {
    box: box,

    start(agent, label) {
      const step = document.createElement("li");
      step.className = "running";
      step.dataset.agent = agent;
      step.textContent = label;
      list.append(step);
      scrollToBottom();
    },

    finish(agent) {
      const step = list.querySelector(`[data-agent="${agent}"].running`);
      if (step) step.className = "done";
    },

    // Called when the answer arrives, or when something fails.
    // A saved trip passes in the seconds it took the first time.
    stop(time = seconds()) {
      clearInterval(timer);

      // A step still running here did not finish
      list.querySelectorAll(".running").forEach((step) => (step.className = "failed"));

      const count = list.children.length;
      if (count === 0) {
        box.remove();
        return time;
      }
      summary.textContent = `Used ${count} step${count === 1 ? "" : "s"} in ${time}s`;
      box.open = list.querySelector(".failed") !== null;
      return time;
    },

    // The text of every step, to save with the trip
    labels() {
      return [...list.children].map((step) => step.textContent);
    },
  };
}


function addError(text, message) {
  const error = document.createElement("p");
  error.className = "error-text";
  error.textContent = text;
  message.classList.add("error");
  message.append(error);
}


// One line of the forecast: day, weather, low and high temperature
function makeDay(item) {
  const row = document.createElement("li");
  const day = new Date(item.date + "T00:00").toLocaleDateString("en", {
    weekday: "short", day: "numeric", month: "short",
  });

  const temperature = `${Math.round(item.low_c)}° / ${Math.round(item.high_c)}°C`;

  for (const text of [day, item.weather, temperature]) {
    const cell = document.createElement("span");
    cell.textContent = text;
    row.append(cell);
  }
  return row;
}


// The backend sends two JSON texts, one after the other: weather now, then the forecast
function makeWeather(text) {
  const box = document.createElement("div");
  box.className = "weather";

  try {
    const [now, next] = JSON.parse("[" + text.replace("}\n{", "},{") + "]");
    const current = document.createElement("p");
    const days = document.createElement("ul");

    current.textContent =
      `${now.city} now: ${Math.round(now.temperature_c)}°C, ${now.condition}. Feels like ${Math.round(now.feels_like_c)}°C.`;
    days.append(...next.forecast.map(makeDay));
    box.append(current, days);
  } catch {
    box.textContent = "No forecast found for this destination.";
  }
  return box;
}


// Collapsible boxes with the agents' results. Only results that changed are shown.
function makePanels(plan) {
  const panels = document.createElement("div");
  panels.className = "panels";

  for (const [key, title] of PANELS) {
    // Trips saved before a result existed don't have it, so use "" for those
    const text = (plan[key] || "").trim();
    const isUnchanged = lastPlan && lastPlan[key] === plan[key];
    if (!text || isUnchanged) continue;

    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = title;

    let body;
    if (key === "weather_results") {
      body = makeWeather(text);
    } else {
      // Reports are markdown too, so their source links can be clicked
      body = document.createElement("div");
      body.className = "panel-text";
      body.innerHTML = DOMPurify.sanitize(marked.parse(text));
    }

    details.append(summary, body);
    panels.append(details);
  }
  return panels;
}


// Links in answers open in a new tab, so the chat stays open
DOMPurify.addHook("afterSanitizeAttributes", (node) => {
  if (node.tagName === "A") {
    node.setAttribute("target", "_blank");
    node.setAttribute("rel", "noopener noreferrer");
  }
});


// ---------- Option cards: buses, jeeps, flights and hotels ----------

const CARD_KINDS = {
  bus: "Bus", jeep: "Jeep", flight: "Flight", hotel: "Hotel", place: "Place", buspark: "Bus park",
};


// Adds a small text element. textContent, never HTML: card text comes from web search.
function addText(parent, tag, className, text) {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  parent.append(element);
  return element;
}


// Only normal web links become buttons, never something like "javascript:"
function safeLink(link) {
  try {
    const url = new URL(link);
    return url.protocol === "https:" || url.protocol === "http:" ? url.href : null;
  } catch {
    return null;
  }
}


function addButton(parent, text, href) {
  const button = addText(parent, "a", "card-button", text);
  button.href = href;
  if (!href.startsWith("tel:")) {
    button.target = "_blank";
    button.rel = "noopener noreferrer";
  }
}


function makeCard(card) {
  const box = document.createElement("div");
  box.className = "card";

  addText(box, "p", "card-kind", CARD_KINDS[card.kind] || card.kind);
  addText(box, "p", "card-title", card.title);
  if (card.details) addText(box, "p", "card-details", card.details);
  // A bus park has no price, so it sends null and shows no price line
  if (card.price !== null) {
    const price = addText(box, "p", "card-price", card.price || "Price not listed");
    if (!card.price) price.classList.add("unknown");
  }

  const buttons = document.createElement("div");
  buttons.className = "card-buttons";

  const link = safeLink(card.link);
  if (link) addButton(buttons, card.link_label, link);

  // Only digits and "+" go into the phone link
  const phone = (card.phone || "").replace(/[^\d+]/g, "");
  if (phone.length >= 7) addButton(buttons, "Call", `tel:${phone}`);

  const map = safeLink(card.map);
  if (map) addButton(buttons, "Map", map);

  if (buttons.children.length) box.append(buttons);
  return box;
}


// The cards, grouped: each part of the journey, then places to stay
function makeCards(cards) {
  const box = document.createElement("div");
  box.className = "cards";
  let grid = null;
  let group = null;

  for (const card of cards) {
    if (card.group !== group) {
      group = card.group;
      addText(box, "p", "card-group", group);
      grid = document.createElement("div");
      grid.className = "card-grid";
      box.append(grid);
    }
    grid.append(makeCard(card));
  }
  return box;
}


// Buttons under a question from the agents, so the user can answer with one tap:
// "Share my location", or a choice such as "By bus or jeep".
// question is the user's message, sent again once the location is shared.
function makeQuestionButtons(plan, question) {
  const box = document.createElement("div");
  box.className = "question-buttons";
  const row = addText(box, "div", "question-row", "");
  const note = addText(box, "p", "location-ask-note", "");

  if (plan.needs_location) {
    const share = addText(row, "button", "location-share", "Share my location");
    share.type = "button";
    share.addEventListener("click", async () => {
      if (isBusy) return;
      if (!(await getLocation())) {
        note.textContent = LOCATION_BLOCKED;
        return;
      }
      // Keep sharing it for the next messages too, like the Location menu does
      useLocation.checked = true;
      localStorage.setItem(USE_LOCATION_KEY, "yes");
      sendMessage(question);
    });
  }

  for (const choice of plan.choices || []) {
    const button = addText(row, "button", "choice", choice);
    button.type = "button";
    button.addEventListener("click", () => {
      if (!isBusy) sendMessage(choice);
    });
  }
  return box;
}


// The bot's answer: the text, the option cards and the changed results.
// It goes into the message that already holds the list of steps.
// question is the user's message, for the buttons under a question.
// It is empty for older turns of a saved trip, so they show no buttons.
function addAnswer(plan, message, question) {
  if (plan.is_blocked) message.classList.add("blocked");

  // The answer is markdown: marked turns it into HTML, DOMPurify removes unsafe code
  const answer = document.createElement("div");
  answer.className = "answer";
  answer.innerHTML = DOMPurify.sanitize(marked.parse(plan.answer));
  message.append(answer);

  const hasChoices = plan.choices && plan.choices.length;
  if (question && (plan.needs_location || hasChoices)) {
    message.append(makeQuestionButtons(plan, question));
  }

  // Trips saved before cards existed have none
  if (plan.cards && plan.cards.length) {
    message.append(makeCards(plan.cards));
  }

  if (!plan.is_blocked) {
    message.append(makePanels(plan));
    lastPlan = plan;
  }
}


// ---------- The conversation ----------

function setBusy(busy) {
  isBusy = busy;
  sendButton.disabled = busy;
  newTripButton.disabled = busy;
  myTripsButton.disabled = busy;
  locationButton.disabled = busy;
}


function scrollToBottom() {
  window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
}


// Sends one chat message and shows the steps and the answer
async function talk(url, data, userText, waitingText) {
  if (isBusy) return;
  setBusy(true);
  welcome.hidden = true;
  messageBox.placeholder = "Ask or change anything";

  addUserMessage(userText);

  // The bot's message starts with the list of steps, the answer comes below it
  const message = addMessage("bot");
  const steps = makeSteps(waitingText);
  message.append(steps.box);
  scrollToBottom();

  let gotAnswer = false;

  try {
    // A new message also sends where the user is, if they turned that on
    if (url === "/api/plan" && useLocation.checked) {
      Object.assign(data, await getLocation());
    }

    await streamRequest(url, data, (event) => {
      if (event.type === "step_start") steps.start(event.agent, event.label);
      if (event.type === "step_done") steps.finish(event.agent);
      if (event.type === "error") throw new Error(event.message);

      if (event.type === "answer") {
        gotAnswer = true;
        threadId = event.thread_id;
        const seconds = steps.stop();
        addAnswer(event, message, userText);
        saveTurn({ user: userText, steps: steps.labels(), seconds: seconds, plan: event });
      }
    });

    if (!gotAnswer) throw new Error("The connection was lost. Please try again.");
  } catch (error) {
    steps.stop();
    addError(error.message, message);
  } finally {
    setBusy(false);
    scrollToBottom();
  }
}


function sendMessage(text) {
  // The question is answered now, so its buttons go
  document.querySelectorAll(".question-buttons").forEach((box) => box.remove());
  talk(
    "/api/plan",
    { query: text, thread_id: threadId, city: homeCity.value.trim() || null },
    text,
    "Working on it..."
  );
}


// ---------- Saved trips, kept in this browser ----------
// Each trip is one chat: its thread ID, a title and every turn
// (the user's message, the steps and the answer), so it can be shown again.
// The agents' memory of the trip stays in the backend's database,
// so a reopened trip can be continued.

const TRIPS_KEY = "trips";
const OPEN_TRIP_KEY = "open-trip";
const MAX_TRIPS = 20;


function loadTrips() {
  try {
    return JSON.parse(localStorage.getItem(TRIPS_KEY)) || [];
  } catch {
    return [];
  }
}


function storeTrips(trips) {
  // If the browser's storage is full, drop the oldest trips until it fits
  while (true) {
    try {
      localStorage.setItem(TRIPS_KEY, JSON.stringify(trips));
      return;
    } catch {
      if (trips.length === 0) return;
      trips.pop();
    }
  }
}


// Adds one turn to the open trip, and moves that trip to the top of the list
function saveTurn(turn) {
  const trips = loadTrips();
  let trip = trips.find((saved) => saved.id === threadId);

  if (trip) {
    trips.splice(trips.indexOf(trip), 1);
  } else {
    // A chat that only got blocked is not worth saving
    if (turn.plan.is_blocked) return;
    trip = { id: threadId, title: turn.user.slice(0, 60), turns: [] };
  }

  trip.turns.push(turn);
  trip.updated = Date.now();
  trips.unshift(trip);

  storeTrips(trips.slice(0, MAX_TRIPS));
  localStorage.setItem(OPEN_TRIP_KEY, threadId);
}


// Empties the chat, ready for a new trip
function clearChat() {
  threadId = null;
  lastPlan = null;
  messages.replaceChildren();
  welcome.hidden = false;
  messageBox.placeholder = "Where do you want to go?";
}


// Shows a saved trip again, turn by turn, the same way it looked the first time
function showTrip(trip) {
  clearChat();
  threadId = trip.id;
  welcome.hidden = true;
  messageBox.placeholder = "Ask or change anything";

  for (const turn of trip.turns) {
    addUserMessage(turn.user);

    const message = addMessage("bot");
    const steps = makeSteps("");
    message.append(steps.box);
    turn.steps.forEach((label, index) => {
      steps.start(index, label);
      steps.finish(index);
    });
    steps.stop(turn.seconds);

    // Only the last turn can still be waiting for an answer
    const isLast = turn === trip.turns.at(-1);
    addAnswer(turn.plan, message, isLast ? turn.user : "");
  }

  localStorage.setItem(OPEN_TRIP_KEY, trip.id);
  window.scrollTo(0, document.body.scrollHeight);
}


function deleteTrip(id) {
  storeTrips(loadTrips().filter((trip) => trip.id !== id));
  if (id === threadId) startNewTrip();
  showTripList();
}


// Fills the "My trips" panel, newest first
function showTripList() {
  const trips = loadTrips();
  noTrips.hidden = trips.length > 0;
  tripList.replaceChildren();

  for (const trip of trips) {
    const item = document.createElement("li");
    if (trip.id === threadId) item.className = "open";

    const open = document.createElement("button");
    open.className = "trip-open";
    open.type = "button";

    const title = document.createElement("span");
    title.className = "trip-title";
    title.textContent = trip.title;

    const date = document.createElement("span");
    date.className = "trip-date";
    date.textContent = new Date(trip.updated).toLocaleDateString("en", {
      day: "numeric", month: "short",
    });

    open.append(title, date);
    open.addEventListener("click", () => {
      tripsPanel.hidePopover();
      showTrip(trip);
    });

    const remove = document.createElement("button");
    remove.className = "trip-delete";
    remove.type = "button";
    remove.textContent = "×";
    remove.setAttribute("aria-label", `Delete ${trip.title}`);
    remove.addEventListener("click", () => {
      if (confirm(`Delete "${trip.title}" from this browser?`)) deleteTrip(trip.id);
    });

    item.append(open, remove);
    tripList.append(item);
  }
}


// The list is filled each time the panel opens, so it is always up to date
tripsPanel.addEventListener("beforetoggle", (event) => {
  if (event.newState === "open") showTripList();
});


// ---------- Location, kept in this browser ----------

const CITY_KEY = "home-city";
const USE_LOCATION_KEY = "use-location";
const LOCATION_TEXT = "Sent with each message, rounded to about 100 m.";
const LOCATION_BLOCKED = "Location is blocked. Allow it in your browser's site settings, then try again.";


// Asks the browser where the user is. Gives null if the user says no, or it fails.
function getLocation() {
  return new Promise((resolve) => {
    if (!navigator.geolocation) {
      resolve(null);
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (position) => resolve({ lat: position.coords.latitude, lon: position.coords.longitude }),
      () => resolve(null),
      // A spot from the last 5 minutes is fine, and much faster
      { timeout: 10000, maximumAge: 300000 }
    );
  });
}


homeCity.value = localStorage.getItem(CITY_KEY) || "";
useLocation.checked = localStorage.getItem(USE_LOCATION_KEY) === "yes";

homeCity.addEventListener("change", () => {
  localStorage.setItem(CITY_KEY, homeCity.value.trim());
});

useLocation.addEventListener("change", async () => {
  locationNote.textContent = LOCATION_TEXT;

  // Ask for permission now, not in the middle of sending a message
  if (useLocation.checked && !(await getLocation())) {
    useLocation.checked = false;
    locationNote.textContent = LOCATION_BLOCKED;
  }
  localStorage.setItem(USE_LOCATION_KEY, useLocation.checked ? "yes" : "no");
});


// ---------- Buttons and keys ----------

form.addEventListener("submit", (event) => {
  event.preventDefault();

  const text = messageBox.value.trim();
  if (!text || isBusy) return;

  messageBox.value = "";
  resizeMessageBox();
  sendMessage(text);
});


// Enter sends the message. Shift + Enter starts a new line.
messageBox.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});


// The chat box grows with the text, up to a limit set in style.css
function resizeMessageBox() {
  messageBox.style.height = "auto";
  messageBox.style.height = `${messageBox.scrollHeight}px`;
}

messageBox.addEventListener("input", resizeMessageBox);


// The example buttons on the welcome screen send their text
document.querySelectorAll(".example").forEach((button) => {
  button.addEventListener("click", () => sendMessage(button.textContent));
});


function startNewTrip() {
  clearChat();
  localStorage.removeItem(OPEN_TRIP_KEY);
  messageBox.focus();
}

newTripButton.addEventListener("click", startNewTrip);


// After a refresh, show the trip that was open
const openTrip = loadTrips().find((trip) => trip.id === localStorage.getItem(OPEN_TRIP_KEY));
if (openTrip) showTrip(openTrip);
