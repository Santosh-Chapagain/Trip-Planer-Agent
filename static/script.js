// Yatra: the page for the Nepal travel agents.
// The home page, then the trip view: a chat with the guides on the left, the trip board on the right.
// The agents answer through /api/plan, one line of JSON for each event:
// step_start and step_done while they work, then answer (or error).

// ========================= Photos (Unsplash, free licence) =========================

const PHOTOS = {
  hero: { id: "1544735716-392fe2489ffa", by: "Sebastian Pena Lambarri" },
  pokhara: { id: "1562462181-b228e3cff9ad", by: "Meera Pankhania" },
  everest: { id: "1589182373726-e4f658ab50f0", by: "Sébastien Goldberg" },
  chitwan: { id: "1534215782964-d58601aa091c", by: "Kedar Bhusal" },
  lumbini: { id: "1578235107258-f6e405a4ffc0", by: "Prayush Poudel" },
  rara: { id: "1631873505041-6851e1f730ca", by: "ashok acharya" },
  mustang: { id: "1540876391606-b23004064563", by: "Samrat Khadka" },
  bandipur: { id: "1540883214770-08e60a9bfd97", by: "Samrat Khadka" },
  tilicho: { id: "1599224093049-80d0fc9fbab2", by: "Jagat Thapa" },
};

function photoUrl(key, width) {
  return `https://images.unsplash.com/photo-${PHOTOS[key].id}?w=${width}&q=75&auto=format&fit=crop`;
}

// ========================= Home page content =========================

// words: a destination that contains one of these words gets this photo on the trip board
const DESTINATIONS = [
  { key: "pokhara", name: "Pokhara", region: "Gandaki", about: "Lakeside calm under the Annapurna range.", words: ["pokhara", "sarangkot"] },
  { key: "everest", name: "Everest region", region: "Koshi", about: "Sherpa villages and the roof of the world.", words: ["everest", "lukla", "namche", "khumbu", "solukhumbu"] },
  { key: "chitwan", name: "Chitwan", region: "Bagmati", about: "Rhinos, jungle walks and Tharu villages.", words: ["chitwan", "sauraha"] },
  { key: "lumbini", name: "Lumbini", region: "Lumbini", about: "Birthplace of the Buddha, peaceful gardens.", words: ["lumbini"] },
  { key: "rara", name: "Rara Lake", region: "Karnali", about: "Nepal's biggest lake, wild and quiet.", words: ["rara", "mugu"] },
  { key: "mustang", name: "Upper Mustang", region: "Gandaki", about: "Desert canyons and the walled city of Lo.", words: ["mustang", "lo manthang", "jomsom", "muktinath"] },
  { key: "bandipur", name: "Bandipur", region: "Gandaki", about: "Old Newar hill town with mountain views.", words: ["bandipur"] },
  { key: "tilicho", name: "Tilicho Lake", region: "Gandaki", about: "One of the world's highest lakes, at 4,900 m.", words: ["tilicho", "manang"] },
];

// question: what the chip sends. An empty question puts "fill" in the chat box instead.
const QUICK_STARTS = [
  { icon: "icon-route", label: "Plan a trip", question: "Plan a 5 day trip to Pokhara" },
  { icon: "icon-bus", label: "Bus & flights", question: "How do I get to Pokhara by bus?" },
  { icon: "icon-bed", label: "Hotels near me", question: "Hotels near me" },
  { icon: "icon-car", label: "Ride in town", question: "Ride to the nearest bus park" },
  { icon: "icon-pin", label: "Places to visit", question: "Places to visit in Bandipur" },
  { icon: "icon-wallet", label: "Track spending", question: "", fill: "Spent 800 on dinner" },
];

// Each agent shown as a local guide. The keys are the backend's agent names.
const GUIDES = {
  supervisor_agent: { name: "Lead guide", icon: "icon-compass", about: "Reads your question and calls only the guides it needs." },
  transport_agent: { name: "Transport guide", icon: "icon-bus", about: "Finds the fastest route, bus parks and ticket counters." },
  ride_agent: { name: "Ride guide", icon: "icon-car", about: "Gets you to the bus park or hotel by taxi or ride app." },
  hotel_agent: { name: "Stay guide", icon: "icon-bed", about: "Hotels and guest houses from booking sites and the map." },
  places_agent: { name: "Places guide", icon: "icon-pin", about: "Sights, viewpoints and hidden spots, with distances." },
  weather_agent: { name: "Weather guide", icon: "icon-cloud", about: "Forecast for where you are going, and what to pack." },
  budget_agent: { name: "Budget guide", icon: "icon-wallet", about: "Checks the trip against the budget you give." },
  itinerary_agent: { name: "Planner", icon: "icon-calendar", about: "Turns it all into a day by day plan." },
  expense_agent: { name: "Wallet keeper", icon: "icon-wallet", about: "Tracks what you spend against your budget." },
  final_agent: { name: "Lead guide", icon: "icon-compass" },
};

// ========================= State =========================

const app = {
  threadId: null,       // the chat with the agents; its memory is kept in the backend
  isBusy: false,
  trip: null,           // what the trip board shows, built from the answers
  activeTab: "route",
  map: null,
  mapLayer: null,
  mapPoints: [],        // every pin on the map, to zoom so all of them show
};

const TRIPS_KEY = "trips";
const OPEN_TRIP_KEY = "open-trip";
const USE_LOCATION_KEY = "use-location";
const MAX_TRIPS = 20;
const LOCATION_BLOCKED = "Location is blocked. Allow it in your browser's site settings.";

// ========================= Small helpers =========================

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#${name}`);
  svg.append(use);
  return svg;
}

// Only http and https links: never javascript: or other schemes
function safeLink(url) {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:" ? parsed.href : "";
  } catch {
    return "";
  }
}

function linkButton(label, url, iconName) {
  const href = safeLink(url);
  if (!href) return null;
  const link = element("a", "ghost-button");
  link.href = href;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  if (iconName) link.append(icon(iconName));
  link.append(document.createTextNode(label));
  return link;
}

function money(amount) {
  return `NPR ${Math.round(amount).toLocaleString("en")}`;
}

// The agents write markdown: marked turns it into HTML, DOMPurify removes unsafe code
function markdown(text, className) {
  const box = element("div", className);
  box.innerHTML = DOMPurify.sanitize(marked.parse(text || ""));
  return box;
}

// Links in answers open in a new tab, so the chat stays open
DOMPurify.addHook("afterSanitizeAttributes", (node) => {
  if (node.tagName === "A") {
    node.setAttribute("target", "_blank");
    node.setAttribute("rel", "noopener noreferrer");
  }
});

// The photo for a destination, such as "Tilicho, Manang", or the Himalaya photo
function photoFor(destination) {
  const name = (destination || "").toLowerCase();
  const match = DESTINATIONS.find((place) => place.words.some((word) => name.includes(word)));
  return match ? match.key : "hero";
}

const MODE_ICONS = { bus: "icon-bus", jeep: "icon-car", flight: "icon-route", ride: "icon-car", buspark: "icon-pin", agency: "icon-phone" };
const TRAVEL_NAMES = { road: "By bus or jeep", flight: "By flight" };

// ========================= Views =========================

function showView(view) {
  for (const name of ["home", "trip", "trips"]) {
    document.getElementById(`${name}-view`).hidden = name !== view;
  }
  if (view === "trips") renderSavedTrips();
  if (view === "home") renderContinueButton();
  if (view === "trip") setTimeout(fitMap, 50);
  window.scrollTo(0, 0);
}

// ========================= Home =========================

function renderHome() {
  const quickStarts = document.getElementById("quick-starts");
  for (const start of QUICK_STARTS) {
    const chip = element("button", "chip");
    chip.type = "button";
    chip.append(icon(start.icon), document.createTextNode(start.label));
    chip.addEventListener("click", () => {
      if (start.question) {
        startNewTrip(start.question);
      } else {
        // Spending belongs to the open trip, so it goes to that chat
        showView("trip");
        const input = document.getElementById("chat-input");
        input.value = start.fill;
        input.focus();
      }
    });
    quickStarts.append(chip);
  }

  const grid = document.getElementById("destination-grid");
  for (const place of DESTINATIONS) {
    const card = element("button", "destination");
    card.type = "button";
    const photo = element("img");
    photo.src = photoUrl(place.key, 700);
    photo.alt = "";
    photo.loading = "lazy";
    const text = element("div");
    text.append(
      element("span", "destination-region", place.region),
      element("h3", "", place.name),
      element("p", "", place.about),
    );
    const cta = element("span", "destination-cta", "Plan this trip");
    cta.append(icon("icon-arrow"));
    text.append(cta);
    card.append(photo, text);
    card.addEventListener("click", () => startNewTrip(`Plan a trip to ${place.name}`));
    grid.append(card);
  }

  const guideList = document.getElementById("guide-list");
  for (const guide of Object.values(GUIDES)) {
    if (!guide.about) continue;
    const item = element("li", "guide-item");
    const badge = element("span", "guide-icon");
    badge.append(icon(guide.icon));
    const text = element("div");
    text.append(element("h3", "", guide.name), element("p", "", guide.about));
    item.append(badge, text);
    guideList.append(item);
  }

  const names = [...new Set(Object.values(PHOTOS).map((photo) => photo.by))];
  document.getElementById("photo-credits").textContent = `Photos on Unsplash by ${names.join(", ")}.`;
}

// "Continue: ..." under the home search, for the trip that was open last
function renderContinueButton() {
  const button = document.getElementById("continue-trip");
  const trip = loadTrips().find((saved) => saved.id === localStorage.getItem(OPEN_TRIP_KEY));
  button.hidden = !trip;
  if (trip) {
    button.replaceChildren(icon("icon-arrow"), document.createTextNode(`Continue: ${trip.title}`));
    button.onclick = () => showTrip(trip);
  }
}

// ========================= Location =========================

function usesLocation() {
  return localStorage.getItem(USE_LOCATION_KEY) === "yes";
}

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
      { timeout: 10000, maximumAge: 300000 },
    );
  });
}

// The header button shows whether the location is shared
function showLocationButton(isOn, isBlocked) {
  const button = document.getElementById("header-location");
  button.querySelector("span").textContent = isBlocked ? "Location blocked" : isOn ? "Location on" : "Share location";
  button.title = isBlocked ? LOCATION_BLOCKED : isOn ? "Your location is sent with each message. Tap to stop." : "";
  button.classList.toggle("is-shared", isOn);
}

// Turns sharing on (after the browser says yes) or off. Gives true if it is on.
async function setUseLocation(turnOn) {
  const isBlocked = turnOn && !(await getLocation());
  const isOn = turnOn && !isBlocked;
  localStorage.setItem(USE_LOCATION_KEY, isOn ? "yes" : "no");
  showLocationButton(isOn, isBlocked);
  return isOn;
}

// ========================= Chat =========================

function scrollChat() {
  const messages = document.getElementById("messages");
  messages.scrollTop = messages.scrollHeight;
}

function addUserMessage(text) {
  const message = element("div", "message user", text);
  document.getElementById("messages").append(message);
  scrollChat();
}

function addGuideMessage() {
  const message = element("div", "message guide");
  document.getElementById("messages").append(message);
  scrollChat();
  return message;
}

// The live "guides at work" list for one message
function makeWorkLog() {
  const log = element("details", "work-log");
  log.open = true;
  const summary = element("summary", "", "Your guides are working…");
  const list = element("ul");
  log.append(summary, list);
  document.getElementById("messages").append(log);
  const startedAt = Date.now();
  const labels = [];

  return {
    start(agent, label) {
      const guide = GUIDES[agent] || { name: "Guide", icon: "icon-compass" };
      const step = element("li", "work-step is-working");
      step.dataset.agent = agent;
      const text = element("span");
      text.append(element("strong", "", guide.name), document.createTextNode(` · ${label}`));
      step.append(icon(guide.icon), text, element("span", "work-status"));
      list.append(step);
      labels.push([agent, label]);
      scrollChat();
    },
    finish(agent) {
      const step = [...list.children].reverse().find((item) => item.dataset.agent === agent);
      if (step) step.className = "work-step is-done";
    },
    // Folds the list up and gives the seconds it took
    stop(savedSeconds) {
      const seconds = savedSeconds ?? Math.round((Date.now() - startedAt) / 1000);
      const helpers = new Set(labels.map(([agent]) => (GUIDES[agent] || {}).name));
      summary.textContent = helpers.size
        ? `${helpers.size} guide${helpers.size === 1 ? "" : "s"} helped · ${seconds}s`
        : `${seconds}s`;
      log.open = false;
      return seconds;
    },
    labels: () => labels,
  };
}

// Buttons under a guide's question: Share my location, or choices such as "By bus"
function addAnswerButtons(message, answer, question) {
  const row = element("div", "message-buttons");
  if (question && answer.needs_location) {
    const share = element("button", "primary-button");
    share.type = "button";
    share.append(icon("icon-locate"), document.createTextNode("Share my location"));
    const note = element("p", "location-note");
    share.addEventListener("click", async () => {
      if (app.isBusy) return;
      if (!(await setUseLocation(true))) {
        note.textContent = LOCATION_BLOCKED;
        return;
      }
      talk(question);  // ask again, now with the location
    });
    row.append(share, note);
  }
  if (question) {
    for (const choice of answer.choices || []) {
      const button = element("button", "chip", choice);
      button.type = "button";
      button.addEventListener("click", () => talk(choice));
      row.append(button);
    }
  }
  if (question && answer.cards && answer.cards.length) {
    // On phones the board is a separate panel
    const onTheGo = answer.cards.every((card) => card.on_the_go);
    const open = element("button", "chip mobile-only", onTheGo ? "Open On the go" : "Open trip board");
    open.type = "button";
    open.addEventListener("click", () => showMobilePanel(app.activeTab));
    row.append(open);
  }
  if (row.children.length) message.append(row);
}

// One guide answer: the text, its buttons, and the board
function showAnswer(answer, message, question) {
  if (answer.is_blocked) message.classList.add("blocked");
  message.append(markdown(answer.answer, "answer"));
  addAnswerButtons(message, answer, question);
  updateBoard(answer);
}

function addError(text, message) {
  message.classList.add("error");
  message.append(element("p", "error-text", text));
}

function setBusy(busy) {
  app.isBusy = busy;
  document.getElementById("send-button").disabled = busy;
}

// Reads the answer stream: one JSON event on each line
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
    buffer = lines.pop();  // the last line may not be complete yet
    for (const line of lines) {
      if (line.trim()) onEvent(JSON.parse(line));
    }
  }
}

// Sends one message to the agents and shows their work and answer
async function talk(text) {
  const question = text.trim();
  if (!question || app.isBusy) return;
  setBusy(true);
  showView("trip");
  document.querySelectorAll(".message-buttons").forEach((row) => row.remove());
  addUserMessage(question);

  const log = makeWorkLog();
  const message = addGuideMessage();
  let gotAnswer = false;

  try {
    const data = { query: question, thread_id: app.threadId };
    // Each message also sends where the user is, if they turned that on
    if (usesLocation()) Object.assign(data, await getLocation());

    await streamRequest("/api/plan", data, (event) => {
      if (event.type === "step_start") log.start(event.agent, event.label);
      if (event.type === "step_done") log.finish(event.agent);
      if (event.type === "error") throw new Error(event.message);
      if (event.type === "answer") {
        gotAnswer = true;
        app.threadId = event.thread_id;
        const seconds = log.stop();
        showAnswer(event, message, question);
        saveTurn({ user: question, steps: log.labels(), seconds, plan: event });
      }
    });
    if (!gotAnswer) throw new Error("The connection was lost. Please try again.");
  } catch (error) {
    log.stop();
    addError(error.message, message);
  } finally {
    setBusy(false);
    scrollChat();
  }
}

// ========================= Trip board =========================

// short: the name in the phone's bottom bar
const TABS = [
  { key: "plan", label: "Day by day", short: "Days", icon: "icon-calendar" },
  { key: "route", label: "Route", icon: "icon-route" },
  { key: "stay", label: "Stay", icon: "icon-bed" },
  { key: "places", label: "Places", icon: "icon-pin" },
  { key: "weather", label: "Weather", icon: "icon-cloud" },
  { key: "wallet", label: "Wallet", icon: "icon-wallet" },
  { key: "go", label: "On the go", icon: "icon-locate" },  // shown only after a ride or "near me"
];

function hasPlan(trip) {
  return Boolean((trip.plan_days && trip.plan_days.length) || trip.itinerary);
}

function cardTab(card) {
  if (card.on_the_go) return "go";  // a ride, or hotels and places near the user now
  if (card.kind === "hotel") return "stay";
  if (card.kind === "place") return "places";
  return "route";
}

function cardSlot(card) {
  return card.on_the_go ? `go-${card.kind}` : cardTab(card);
}

// Adds one answer to the board. A new destination starts a new board.
// A follow-up only changes what it brought, such as new hotels.
function updateBoard(answer) {
  if (answer.is_blocked) return;
  const old = app.trip || {};
  // A ride or "near me" answer is a question on the road: it never starts a new board
  const cards = answer.cards || [];
  const onTheGo = cards.length > 0 && cards.every((card) => card.on_the_go);
  const isNewTrip = !onTheGo && Boolean(answer.destination && old.destination && answer.destination !== old.destination);
  const trip = isNewTrip ? { expenses: old.expenses } : { ...old };

  for (const key of ["origin", "destination", "travel_by", "origin_point", "destination_point", "itinerary", "budget_results"]) {
    if (answer[key]) trip[key] = answer[key];
  }
  for (const key of ["route_legs", "weather_days"]) {
    if (answer[key] && answer[key].length) trip[key] = answer[key];
  }
  if (answer.plan_days && answer.plan_days.length) {
    trip.plan_days = answer.plan_days;
    trip.plan_tips = answer.plan_tips || [];
  }
  if (answer.expenses && answer.expenses.currency) trip.expenses = answer.expenses;
  if (answer.user_point) trip.user_point = answer.user_point;

  if (cards.length) {
    // Replace only the cards of the same slot: plan cards by tab, such as all hotels for
    // "cheaper hotels". On the go cards by kind, so a new ride replaces only the last ride.
    const slots = new Set(cards.map(cardSlot));
    trip.cards = [...(trip.cards || []).filter((card) => !slots.has(cardSlot(card))), ...cards];
  }

  app.trip = trip;

  // Open the tab this answer is about
  let tab = app.activeTab;
  if (answer.expenses && answer.expenses.currency) tab = "wallet";
  else if (answer.plan_days && answer.plan_days.length) tab = "plan";
  else if (cards.length) tab = cardTab(cards[0]);
  else if (answer.weather_days && answer.weather_days.length) tab = "weather";
  app.activeTab = tab;
  renderBoard();
}

function renderBoard() {
  const trip = app.trip || {};
  const cards = trip.cards || [];

  // Header: photo, route and chips
  document.getElementById("board-photo").src = photoUrl(photoFor(trip.destination), 1400);
  document.getElementById("board-eyebrow").textContent = trip.origin ? `From ${trip.origin}` : "Your trip";
  document.getElementById("board-route").textContent = trip.destination
    ? `${trip.origin ? `${trip.origin} → ` : ""}${trip.destination}`
    : cards.length ? "Your trip" : "Ask your guide to begin";
  const chips = document.getElementById("board-chips");
  chips.replaceChildren();
  function chip(iconName, text) {
    const item = element("span", "board-chip");
    item.append(icon(iconName), document.createTextNode(text));
    chips.append(item);
  }
  if (TRAVEL_NAMES[trip.travel_by]) chip(trip.travel_by === "flight" ? "icon-route" : "icon-bus", TRAVEL_NAMES[trip.travel_by]);
  if (trip.route_legs) chip("icon-route", `${trip.route_legs.length} part${trip.route_legs.length === 1 ? "" : "s"}`);
  if (trip.weather_days) chip(skyIcon(trip.weather_days[0].sky), `${trip.weather_days[0].high}° · ${trip.weather_days[0].sky}`);
  if (trip.expenses) chip("icon-wallet", `${money(trip.expenses.total)} spent`);

  // Tabs, with a count of options in each
  const counts = {};
  for (const card of cards) counts[cardTab(card)] = (counts[cardTab(card)] || 0) + 1;
  const tabs = document.getElementById("board-tabs");
  tabs.replaceChildren();
  for (const tab of TABS) {
    if (tab.key === "plan" && !hasPlan(trip)) continue;
    if (tab.key === "go" && !counts.go) continue;
    const button = element("button", "board-tab");
    button.type = "button";
    button.setAttribute("role", "tab");
    button.id = `tab-${tab.key}`;
    button.setAttribute("aria-controls", `panel-${tab.key}`);
    button.append(icon(tab.icon), document.createTextNode(tab.label));
    if (counts[tab.key]) button.append(element("span", "tab-count", String(counts[tab.key])));
    button.addEventListener("click", () => selectTab(tab.key));
    tabs.append(button);
  }

  document.getElementById("tab-panels").replaceChildren(
    makePanel("plan", renderPlan(trip)),
    makePanel("route", renderRoute(trip)),
    makePanel("stay", renderStay(trip)),
    makePanel("places", renderPlaces(trip)),
    makePanel("weather", renderWeather(trip)),
    makePanel("wallet", renderWallet(trip)),
    makePanel("go", renderGo(trip)),
  );
  if (app.activeTab === "plan" && !hasPlan(trip)) app.activeTab = "route";
  if (app.activeTab === "go" && !counts.go) app.activeTab = "route";
  renderBottomNav();
  selectTab(app.activeTab);
  renderMap(trip);
}

function makePanel(key, content) {
  const panel = element("div", "tab-panel");
  panel.id = `panel-${key}`;
  panel.setAttribute("role", "tabpanel");
  panel.setAttribute("aria-labelledby", `tab-${key}`);
  panel.append(content);
  return panel;
}

function selectTab(key) {
  app.activeTab = key;
  for (const button of document.querySelectorAll(".board-tab")) {
    button.setAttribute("aria-selected", String(button.id === `tab-${key}`));
  }
  for (const panel of document.querySelectorAll(".tab-panel")) {
    panel.hidden = panel.id !== `panel-${key}`;
  }
  // The map shows the plan, or for On the go only "You are here" and what is near
  if (app.map && (key === "go") !== (app.mapMode === "go")) renderMap(app.trip || {});
  const onBoard = document.body.dataset.mobilePanel !== "chat";
  for (const button of document.querySelectorAll("#bottom-nav button")) {
    button.setAttribute("aria-current", String(onBoard ? button.dataset.panel === key : button.dataset.panel === "chat"));
  }
}

function emptyState(text) {
  const box = element("div", "empty-board");
  box.append(icon("icon-compass"), element("p", "", text));
  return box;
}

// One option card: bus, jeep, flight, bus park, ride, hotel or place
function makeOption(card) {
  const box = element("article", "option");
  const top = element("div", "option-top");
  top.append(element("span", "option-title", card.title));
  if (card.price) top.append(element("span", "option-price", card.price));
  box.append(top);
  if (card.details) box.append(element("p", "option-details", card.details));

  const links = element("div", "option-links");
  if (card.link_label) links.append(linkButton(card.link_label, card.link, "icon-link") || "");
  for (const rideApp of card.apps || []) links.append(linkButton(rideApp.label, rideApp.link, "icon-car") || "");
  if (card.phone) {
    const call = element("a", "ghost-button");
    call.href = `tel:${card.phone.replace(/[^\d+]/g, "")}`;  // only digits and +
    call.append(icon("icon-phone"), document.createTextNode(`Call ${card.phone}`));
    links.append(call);
  }
  if (card.map) links.append(linkButton("Map", card.map, "icon-pin") || "");
  if (links.children.length) box.append(links);
  return box;
}

function makeStop(iconName, title, note, cards, emptyText) {
  const stop = element("li", "leg");
  const marker = element("span", "leg-marker");
  marker.append(icon(iconName));
  stop.append(marker, element("h3", "", title));
  if (note) stop.append(element("p", "leg-note", note));
  const list = element("div", "option-list");
  cards.forEach((card) => list.append(makeOption(card)));
  if (!cards.length && emptyText) list.append(element("p", "option-details", emptyText));
  stop.append(list);
  return stop;
}

// Route: one timeline stop for each part of the journey, then bus parks and rides
function renderRoute(trip) {
  const cards = (trip.cards || []).filter((card) => cardTab(card) === "route");
  const legs = trip.route_legs || [];
  if (!cards.length && !legs.length) return emptyState("Your route shows here once your guide finds it.");

  const timeline = element("ol", "timeline");
  for (const leg of legs) {
    const legCards = cards.filter((card) => card.group === leg.group);
    timeline.append(makeStop(MODE_ICONS[leg.mode] || "icon-route", leg.group, leg.note, legCards, legEmptyText(leg)));
  }
  const legGroups = legs.map((leg) => leg.group);
  const otherGroups = [...new Set(cards.map((card) => card.group))].filter((group) => !legGroups.includes(group));
  for (const group of otherGroups) {
    const groupCards = cards.filter((card) => card.group === group);
    timeline.append(makeStop(MODE_ICONS[groupCards[0].kind] || "icon-pin", group, "", groupCards));
  }
  return timeline;
}

// What a part of the journey with no options says
function legEmptyText(leg) {
  return leg.local
    ? "Local bus or taxi. No booking needed."
    : "No bookings found online. Call a travel agency in the Route tab to ask about a seat.";
}

// "Dharan, Sunsari" and "dharan" are the same town
function sameTown(first, second) {
  const short = (name) => (name || "").split(",")[0].trim().toLowerCase();
  return Boolean(first && second) && short(first) === short(second);
}

// The nights of the day plan spent in a town: "Night 1", "Nights 3–6" or "Nights 2, 5"
function nightsIn(trip, town) {
  const nights = (trip.plan_days || []).filter((day) => sameTown(day.sleep_in, town)).map((day) => day.day);
  if (!nights.length) return "";
  if (nights.length === 1) return `Night ${nights[0]}`;
  const inRow = nights.every((night, index) => index === 0 || night === nights[index - 1] + 1);
  return `Nights ${inRow ? `${nights[0]}–${nights.at(-1)}` : nights.join(", ")}`;
}

const NO_HOTELS = "No hotels found online here. Ask at local lodges when you arrive.";

// Stay: hotels town by town, with the nights of the day plan spent there.
// A night in a town where no hotel was found still shows, so every night has a place.
function renderStay(trip) {
  const hotels = (trip.cards || []).filter((card) => card.kind === "hotel" && !card.on_the_go);
  const sleepTowns = (trip.plan_days || []).map((day) => day.sleep_in).filter(Boolean);
  const towns = [];
  // Older answers have no town, only a group such as "Places to stay"
  for (const town of [...sleepTowns, ...hotels.map((card) => card.town || card.group)]) {
    if (!towns.some((known) => sameTown(known, town))) towns.push(town);
  }
  if (!towns.length) return emptyState("Ask your guide for places to stay.");

  const timeline = element("ol", "timeline");
  for (const town of towns) {
    const inTown = hotels.filter((card) => sameTown(card.town || card.group, town));
    const nights = nightsIn(trip, town);
    const title = nights ? `${nights} · ${town}` : inTown[0]?.group || `Stay in ${town}`;
    timeline.append(makeStop("icon-bed", title, "", inTown, NO_HOTELS));
  }
  return timeline;
}

// Places: day by day when there is a day plan, then the rest town by town
function renderPlaces(trip) {
  const places = (trip.cards || []).filter((card) => card.kind === "place" && !card.on_the_go);
  if (!places.length) return emptyState("Ask your guide what to see.");

  const timeline = element("ol", "timeline");
  const planned = new Set();
  for (const day of trip.plan_days || []) {
    const dayPlaces = places.filter((card) => day.places.includes(card.title));
    if (!dayPlaces.length) continue;
    dayPlaces.forEach((card) => planned.add(card));
    timeline.append(makeStop("icon-calendar", `Day ${day.day} · ${day.title}`, "", dayPlaces));
  }
  const rest = places.filter((card) => !planned.has(card));
  for (const group of new Set(rest.map((card) => card.group))) {
    const title = planned.size ? `More to see · ${group.replace(/^Places in /, "")}` : group;
    timeline.append(makeStop("icon-pin", title, "", rest.filter((card) => card.group === group)));
  }
  return timeline;
}

// On the go: the last ride, and hotels and places near the user now, apart from the trip plan
function renderGo(trip) {
  const cards = (trip.cards || []).filter((card) => card.on_the_go);
  if (!cards.length) return emptyState("Ask for a ride, or for hotels and places near you.");
  const icons = { ride: "icon-car", hotel: "icon-bed", place: "icon-pin" };
  const timeline = element("ol", "timeline");
  for (const group of new Set(cards.map((card) => card.group))) {
    const groupCards = cards.filter((card) => card.group === group);
    timeline.append(makeStop(icons[groupCards[0].kind] || "icon-locate", group, "", groupCards));
  }
  return timeline;
}

// One part of a day card: a heading, a note, and its option cards
function daySection(iconName, title, note, cards, emptyText) {
  const section = element("section", "day-section");
  const heading = element("h4");
  heading.append(icon(iconName), document.createTextNode(title));
  section.append(heading);
  if (note) section.append(element("p", "leg-note", note));
  const list = element("div", "option-list");
  cards.forEach((card) => list.append(makeOption(card)));
  if (!cards.length && emptyText) list.append(element("p", "option-details", emptyText));
  section.append(list);
  return section;
}

// Day by day: each day with its travel, places and where to sleep, all from the real results.
// Older answers have only the plan as text.
function renderPlan(trip) {
  const days = trip.plan_days || [];
  if (!days.length) return trip.itinerary ? markdown(trip.itinerary, "plan-text") : emptyState("Ask for a day by day plan.");
  const cards = (trip.cards || []).filter((card) => !card.on_the_go);
  const legs = trip.route_legs || [];

  const list = element("div", "day-list");
  for (const day of days) {
    // The approved day card: the number on the left, the day on the right
    const card = element("article", "day");
    const number = element("div", "day-number");
    number.append(element("small", "", "DAY"), document.createTextNode(String(day.day)));
    const box = element("div", "day-body");
    const activities = element("ul", "day-activities");
    day.activities.forEach((line) => activities.append(element("li", "", line)));
    box.append(element("h3", "", day.title), activities);
    card.append(number, box);

    for (const group of day.groups) {
      const leg = legs.find((item) => item.group === group) || {};
      const legCards = cards.filter((card) => card.group === group);
      box.append(daySection(MODE_ICONS[leg.mode] || "icon-route", group, leg.note, legCards, legEmptyText(leg)));
    }

    const dayPlaces = cards.filter((card) => card.kind === "place" && day.places.includes(card.title));
    if (dayPlaces.length) box.append(daySection("icon-pin", "Places to visit", "", dayPlaces));

    if (day.sleep_in) {
      const hotels = cards.filter((card) => card.kind === "hotel" && sameTown(card.town, day.sleep_in));
      const section = daySection("icon-bed", `Sleep in ${day.sleep_in}`, "", hotels.slice(0, 3), NO_HOTELS);
      if (hotels.length > 3) {
        const more = element("button", "chip", `See all ${hotels.length} in Stay`);
        more.type = "button";
        more.addEventListener("click", () => selectTab("stay"));
        section.append(more);
      }
      box.append(section);
    }
    list.append(card);
  }

  if (trip.plan_tips && trip.plan_tips.length) {
    const tips = element("div", "plan-tips");
    const tipList = element("ul");
    trip.plan_tips.forEach((tip) => tipList.append(element("li", "", tip)));
    tips.append(element("h4", "", "Tips"), tipList);
    list.append(tips);
  }
  return list;
}

function skyIcon(sky) {
  const text = (sky || "").toLowerCase();
  if (text.includes("snow")) return "icon-snow";
  if (text.includes("rain") || text.includes("drizzle") || text.includes("storm")) return "icon-rain";
  if (text.includes("clear") || text.includes("sun")) return "icon-sun";
  return "icon-cloud";
}

function renderWeather(trip) {
  const days = trip.weather_days || [];
  if (!days.length) return emptyState("Ask about the weather, or plan a trip, to see the forecast.");
  const wrapper = element("div");
  wrapper.append(element("p", "panel-intro", `Next ${days.length} days in ${trip.destination || "your destination"}`));
  const list = element("div", "weather-days");
  for (const day of days) {
    const date = new Date(`${day.date}T12:00:00`);
    const name = Number.isNaN(date.getTime()) ? day.date
      : date.toLocaleDateString("en", { weekday: "short", day: "numeric", month: "short" });
    const box = element("div", "weather-day");
    box.append(element("p", "weather-place", name), icon(skyIcon(day.sky)),
      element("p", "weather-temp", `${day.high}° / ${day.low}°`), element("p", "weather-text", day.sky));
    list.append(box);
  }
  wrapper.append(list);
  const freezing = days.some((day) => day.low < 0);
  wrapper.append(element("p", "tip", freezing
    ? "Nights go below freezing. Pack a down jacket, a warm sleeping bag, gloves and sunglasses."
    : "Pack light layers, a rain jacket and sun cream."));
  return wrapper;
}

const CATEGORY_NAMES = { food: "Food", transport: "Transport", hotel: "Hotel", activities: "Activities", shopping: "Shopping", other: "Other" };

function renderWallet(trip) {
  const wrapper = element("div");
  const expenses = trip.expenses;

  if (expenses && (expenses.total || expenses.budget !== null)) {
    const summary = element("div", "wallet-summary");
    const hasBudget = expenses.budget !== null;
    summary.append(element("p", "eyebrow", "Spent on this trip"),
      element("h3", "", hasBudget ? `${money(expenses.total)} of ${money(expenses.budget)}` : money(expenses.total)));
    if (hasBudget) {
      const over = expenses.left < 0;
      summary.append(element("p", over ? "wallet-left over" : "wallet-left",
        over ? `Over budget by ${money(-expenses.left)}` : `${money(expenses.left)} left`));
      const bar = element("div", "wallet-bar");
      const fill = element("div", over ? "wallet-fill over" : "wallet-fill");
      fill.style.width = `${Math.min(100, (expenses.total / expenses.budget) * 100)}%`;
      bar.append(fill);
      summary.append(bar);
    }
    wrapper.append(summary);

    const columns = element("div", "wallet-columns");
    const categories = element("div", "wallet-box");
    categories.append(element("h4", "", "By category"));
    for (const [category, amount] of Object.entries(expenses.by_category)) {
      const row = element("div", "wallet-row");
      row.append(element("span", "", CATEGORY_NAMES[category] || category), element("span", "", money(amount)));
      categories.append(row);
    }
    const recent = element("div", "wallet-box");
    recent.append(element("h4", "", "Latest"));
    for (const item of expenses.recent) {
      const row = element("div", "wallet-row");
      const what = element("span", "", item.note || CATEGORY_NAMES[item.category] || item.category);
      what.append(element("small", "", item.spent_on));
      row.append(what, element("span", "", money(item.amount)));
      recent.append(row);
    }
    columns.append(categories, recent);
    wrapper.append(columns);
  } else {
    wrapper.append(emptyState("Nothing spent yet on this trip."));
  }

  // The budget guide's check, when the user gave a budget
  if (trip.budget_results) {
    wrapper.append(element("h4", "budget-heading", "Budget check"), markdown(trip.budget_results, "budget-check"));
  }

  // Quick messages to the wallet keeper
  const quick = element("div", "wallet-quick");
  for (const text of ["Spent 450 on lunch", "My budget is 30000", "How much have I spent?"]) {
    const button = element("button", "chip", text);
    button.type = "button";
    button.addEventListener("click", () => { showMobilePanel("chat"); talk(text); });
    quick.append(button);
  }
  wrapper.append(element("p", "tip", "Tell your guide what you spend, like \"spent 800 on dinner\". The wallet keeper saves it for this trip."), quick);
  return wrapper;
}

// ========================= Map =========================

function renderMap(trip) {
  if (!window.L) return;  // the map library did not load (offline)
  if (!app.map) {
    app.map = L.map("trip-map", { scrollWheelZoom: false }).setView([28.3, 84.1], 7);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18,
      attribution: "© OpenStreetMap contributors",
    }).addTo(app.map);
    app.mapLayer = L.layerGroup().addTo(app.map);
  }
  app.mapLayer.clearLayers();
  app.mapMode = app.activeTab === "go" ? "go" : "plan";
  const points = [];

  function pin(lat, lon, kind, label, title) {
    const marker = L.marker([lat, lon], {
      icon: L.divIcon({ className: "", html: `<div class="map-pin ${kind}"><span>${label}</span></div>`, iconSize: [28, 28], iconAnchor: [14, 28] }),
      title,
    });
    marker.bindPopup(element("strong", "", title));  // text only, never HTML from the agents
    marker.addTo(app.mapLayer);
    points.push([lat, lon]);
  }

  const onTheGo = app.mapMode === "go";
  if (onTheGo) {
    // On the go: where the user is, and the ride or the places near them
    const here = trip.user_point;
    if (here) pin(here.lat, here.lon, "you", "●", here.name || "You are here");
  } else {
    // The plan: a dashed line from the start to the destination
    const start = trip.origin_point;
    const end = trip.destination_point;
    if (start && end) {
      L.polyline([[start.lat, start.lon], [end.lat, end.lon]], { color: "#28634F", weight: 3, dashArray: "8 8" }).addTo(app.mapLayer);
    }
    if (start) pin(start.lat, start.lon, "stop", "A", start.name);
    if (end) pin(end.lat, end.lon, "stop", "B", end.name);
  }

  for (const card of trip.cards || []) {
    if (Boolean(card.on_the_go) !== onTheGo) continue;
    if (typeof card.lat !== "number" || typeof card.lon !== "number") continue;
    const label = { hotel: "H", place: "★", buspark: "B", ride: "R", agency: "T" }[card.kind] || "•";
    pin(card.lat, card.lon, card.kind, label, card.title);
  }

  app.mapPoints = points;
  fitMap();
}

// Zooms so every pin shows. Called again when the map comes on screen,
// because a hidden map can't measure its size.
function fitMap() {
  if (!app.map) return;
  app.map.invalidateSize();
  if (app.mapPoints.length) app.map.fitBounds(app.mapPoints, { padding: [30, 30], maxZoom: 13 });
  else app.map.setView([28.3, 84.1], 7);
}

// ========================= Phones: bottom tabs =========================

function showMobilePanel(panel) {
  document.body.dataset.mobilePanel = panel;
  selectTab(panel === "chat" ? app.activeTab : panel);
  if (panel !== "chat") setTimeout(fitMap, 50);
}

// Six buttons fit on a phone. On the go takes Wallet's place when it has something;
// Wallet is still in the board's tab row.
function renderBottomNav() {
  const nav = document.getElementById("bottom-nav");
  const hasGo = ((app.trip && app.trip.cards) || []).some((card) => card.on_the_go);
  const keys = ["plan", "route", "stay", "places", hasGo ? "go" : "wallet"];
  const items = [{ key: "chat", label: "Chat", icon: "icon-chat" }, ...keys.map((key) => TABS.find((tab) => tab.key === key))];
  nav.replaceChildren();
  for (const item of items) {
    const button = element("button");
    button.type = "button";
    button.dataset.panel = item.key;
    button.append(icon(item.icon), element("span", "", item.short || item.label));
    button.addEventListener("click", () => showMobilePanel(item.key));
    nav.append(button);
  }
}

// ========================= Saved trips, kept in this browser =========================
// Each trip is one chat: its thread ID, a title and every turn (the user's message,
// the guides' steps and the answer), so it can be shown again. The agents' memory
// of the trip stays in the backend's database, so a reopened trip can be continued.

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

function saveTurn(turn) {
  const trips = loadTrips();
  let trip = trips.find((saved) => saved.id === app.threadId);
  if (trip) {
    trips.splice(trips.indexOf(trip), 1);
  } else {
    if (turn.plan.is_blocked) return;  // a chat that only got blocked is not worth saving
    trip = { id: app.threadId, title: turn.user.slice(0, 60), turns: [] };
  }
  trip.turns.push(turn);
  trip.updated = Date.now();
  trips.unshift(trip);
  storeTrips(trips.slice(0, MAX_TRIPS));
  localStorage.setItem(OPEN_TRIP_KEY, app.threadId);
}

// Empties the chat and the board, ready for a new trip
function clearTrip() {
  app.threadId = null;
  app.trip = null;
  app.activeTab = "route";
  document.getElementById("messages").replaceChildren();
  localStorage.removeItem(OPEN_TRIP_KEY);
  renderBoard();
}

function startNewTrip(question) {
  if (app.isBusy) return;
  clearTrip();
  showMobilePanel("chat");
  talk(question);
}

// Shows a saved trip again, turn by turn, and rebuilds its board
function showTrip(trip) {
  if (app.isBusy) return;
  clearTrip();
  app.threadId = trip.id;
  showView("trip");
  showMobilePanel("chat");
  for (const turn of trip.turns) {
    addUserMessage(turn.user);
    const log = makeWorkLog();
    for (const [agent, label] of turn.steps) {
      log.start(agent, label);
      log.finish(agent);
    }
    log.stop(turn.seconds);
    // Only the last turn can still be waiting for an answer
    const isLast = turn === trip.turns.at(-1);
    showAnswer(turn.plan, addGuideMessage(), isLast ? turn.user : "");
  }
  localStorage.setItem(OPEN_TRIP_KEY, trip.id);
  scrollChat();
}

function renderSavedTrips() {
  const trips = loadTrips();
  const list = document.getElementById("trip-list");
  list.replaceChildren();
  document.getElementById("no-trips").hidden = trips.length > 0;

  for (const trip of trips) {
    const last = trip.turns.at(-1)?.plan || {};
    const card = element("article", "saved-trip");
    const photo = element("img");
    photo.src = photoUrl(photoFor(last.destination || trip.title), 600);
    photo.alt = "";
    photo.loading = "lazy";

    const text = element("div");
    const date = new Date(trip.updated).toLocaleDateString("en", { day: "numeric", month: "short" });
    text.append(element("h3", "", last.destination ? `${last.origin ? `${last.origin} → ` : ""}${last.destination}` : trip.title),
      element("p", "", `${trip.turns.length} message${trip.turns.length === 1 ? "" : "s"} · ${date}`));

    const actions = element("div", "saved-trip-actions");
    const open = element("button", "primary-button", "Open");
    open.type = "button";
    open.addEventListener("click", () => showTrip(trip));
    const remove = element("button", "ghost-button");
    remove.type = "button";
    remove.append(icon("icon-trash"), document.createTextNode("Delete"));
    remove.setAttribute("aria-label", `Delete ${trip.title}`);
    remove.addEventListener("click", () => {
      if (!confirm(`Delete "${trip.title}" from this browser?`)) return;
      storeTrips(loadTrips().filter((saved) => saved.id !== trip.id));
      if (trip.id === app.threadId) clearTrip();
      renderSavedTrips();
    });
    actions.append(open, remove);
    text.append(actions);
    card.append(photo, text);
    list.append(card);
  }
}

// ========================= Start =========================

renderHome();
renderBoard();  // also draws the phone's bottom bar
renderContinueButton();
// The saved choice. The browser is asked for the location only when a message is sent.
showLocationButton(usesLocation(), false);

for (const button of document.querySelectorAll("[data-go]")) {
  button.addEventListener("click", () => showView(button.dataset.go));
}

document.getElementById("header-location").addEventListener("click", () => setUseLocation(!usesLocation()));
document.getElementById("new-trip").addEventListener("click", () => {
  if (app.isBusy) return;
  clearTrip();
  showView("home");
});

document.getElementById("home-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const input = document.getElementById("home-question");
  if (input.value.trim()) startNewTrip(input.value);
  input.value = "";
});

document.getElementById("chat-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const input = document.getElementById("chat-input");
  if (!input.value.trim() || app.isBusy) return;
  talk(input.value);
  input.value = "";
});
