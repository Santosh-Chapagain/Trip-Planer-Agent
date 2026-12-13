const form = document.getElementById("trip-form");
const queryBox = document.getElementById("query");
const submitButton = document.getElementById("submit");
const newTripButton = document.getElementById("new-trip");
const errorBox = document.getElementById("error");
const steps = document.querySelectorAll(".route li");
const result = document.getElementById("result");
const answer = document.getElementById("answer");
const flightResults = document.getElementById("flight-results");
const hotelResults = document.getElementById("hotel-results");
const budgetResults = document.getElementById("budget-results");
const approvalForm = document.getElementById("approval");
const changesBox = document.getElementById("changes");
const approveButton = document.getElementById("approve");
const changeButton = document.getElementById("change");
const weatherTitle = document.getElementById("weather-title");
const weatherNow = document.getElementById("weather-now");
const weatherDays = document.getElementById("weather-days");
const weatherNote = document.getElementById("weather-note");

// The backend creates this ID. Sending it back continues the same conversation.
let threadId = null;


// status is "active" (working), "done" (finished) or "" (not started)
function setSteps(status) {
  steps.forEach((step) => (step.className = status));
}


// Marks only the steps that really ran
function showFinishedSteps(plan) {
  const finished = {
    "step-flights": plan.flight_results,
    "step-hotels": plan.hotel_results,
    "step-weather": plan.weather_results,
    "step-budget": plan.budget_results,
    "step-itinerary": plan.itinerary,
    "step-final": !plan.waiting_for_approval && !plan.is_blocked,
  };
  steps.forEach((step) => (step.className = finished[step.id] ? "done" : ""));
}


function setLoading(isLoading) {
  submitButton.disabled = isLoading;
  newTripButton.disabled = isLoading;
  approveButton.disabled = isLoading;
  changeButton.disabled = isLoading;
  submitButton.textContent = isLoading ? "Planning your trip..." : "Plan my trip";
}


function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}


// Sends data to FastAPI and returns the plan
async function sendRequest(url, data) {
  let response;

  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
  } catch {
    throw new Error("Can't reach the server. Check that it is running, then try again.");
  }

  const plan = await response.json().catch(() => ({}));

  if (!response.ok) {
    const hasMessage = typeof plan.detail === "string";
    throw new Error(hasMessage ? plan.detail : "Something went wrong. Please try again.");
  }

  return plan;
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
function showWeather(text) {
  weatherDays.replaceChildren();
  weatherNote.textContent = "";

  try {
    const [now, next] = JSON.parse("[" + text.replace("}\n{", "},{") + "]");
    const days = next.forecast.map(makeDay);

    weatherTitle.textContent = `Weather in ${now.city}`;
    weatherNow.textContent =
      `Now: ${Math.round(now.temperature_c)}°C, ${now.condition}. Feels like ${Math.round(now.feels_like_c)}°C.`;
    weatherDays.append(...days);
    weatherNote.textContent = "Lowest / highest temperature each day.";
  } catch {
    weatherTitle.textContent = "Weather";
    weatherNow.textContent = "No forecast found for this destination.";
  }
}


// Fills a side panel, or hides it when its agent did not run
function showPanel(box, text) {
  box.textContent = text;
  box.closest("details").hidden = !text;
}


function showPlan(plan) {
  // The answer is markdown: marked turns it into HTML, DOMPurify removes unsafe code
  answer.innerHTML = DOMPurify.sanitize(marked.parse(plan.answer));
  showPanel(budgetResults, plan.budget_results.trim());
  showPanel(flightResults, plan.flight_results);
  showPanel(hotelResults, plan.hotel_results);
  showWeather(plan.weather_results);
  weatherTitle.closest("details").hidden = !plan.weather_results;

  approvalForm.hidden = !plan.waiting_for_approval;
  changesBox.value = "";
  result.hidden = false;
  result.scrollIntoView({ behavior: "smooth" });
}


// Used by all three buttons: plan, approve and request changes
async function runAgents(url, data) {
  errorBox.hidden = true;
  setLoading(true);
  document.querySelector(".route").scrollIntoView({ behavior: "smooth" });

  try {
    const plan = await sendRequest(url, data);
    threadId = plan.thread_id;
    showPlan(plan);
    showFinishedSteps(plan);
  } catch (error) {
    setSteps("");
    showError(error.message);
  } finally {
    setLoading(false);
  }
}


form.addEventListener("submit", (event) => {
  event.preventDefault();

  const query = queryBox.value.trim();
  if (!query) return;

  result.hidden = true;
  setSteps("active");
  runAgents("/api/plan", { query: query, thread_id: threadId });
});


approveButton.addEventListener("click", () => {
  document.getElementById("step-final").className = "active";
  runAgents("/api/approve", { thread_id: threadId, approved: true });
});


approvalForm.addEventListener("submit", (event) => {
  event.preventDefault();

  const changes = changesBox.value.trim();
  if (!changes) return;

  setSteps("active");
  runAgents("/api/approve", { thread_id: threadId, approved: false, changes: changes });
});


newTripButton.addEventListener("click", () => {
  threadId = null;
  form.reset();
  errorBox.hidden = true;
  result.hidden = true;
  setSteps("");
  queryBox.focus();
});
