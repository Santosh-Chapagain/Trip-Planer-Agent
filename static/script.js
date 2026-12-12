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

// The backend creates this ID. Sending it back continues the same conversation.
let threadId = null;


// status is "active" (working), "done" (finished) or "" (not started)
function setSteps(status) {
  steps.forEach((step) => (step.className = status));
}


function setLoading(isLoading) {
  submitButton.disabled = isLoading;
  newTripButton.disabled = isLoading;
  submitButton.textContent = isLoading ? "Planning your trip..." : "Plan my trip";
}


function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}


// Sends the query to FastAPI and returns the plan
async function requestPlan(query) {
  let response;

  try {
    response = await fetch("/api/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: query, thread_id: threadId }),
    });
  } catch {
    throw new Error("Can't reach the server. Check that it is running, then try again.");
  }

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    const hasMessage = typeof data.detail === "string";
    throw new Error(hasMessage ? data.detail : "Something went wrong. Please try again.");
  }

  return data;
}


function showPlan(plan) {
  // The answer is markdown: marked turns it into HTML, DOMPurify removes unsafe code
  answer.innerHTML = DOMPurify.sanitize(marked.parse(plan.answer));
  flightResults.textContent = plan.flight_results;
  hotelResults.textContent = plan.hotel_results;

  result.hidden = false;
  result.scrollIntoView({ behavior: "smooth" });
}


form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const query = queryBox.value.trim();
  if (!query) return;

  errorBox.hidden = true;
  result.hidden = true;
  setLoading(true);
  setSteps("active");

  try {
    const plan = await requestPlan(query);
    threadId = plan.thread_id;
    showPlan(plan);
    setSteps("done");
  } catch (error) {
    setSteps("");
    showError(error.message);
  } finally {
    setLoading(false);
  }
});


newTripButton.addEventListener("click", () => {
  threadId = null;
  form.reset();
  errorBox.hidden = true;
  result.hidden = true;
  setSteps("");
  queryBox.focus();
});
