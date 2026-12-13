const form = document.getElementById("chat-form");
const messageBox = document.getElementById("message");
const sendButton = document.getElementById("send");
const newTripButton = document.getElementById("new-trip");
const welcome = document.getElementById("welcome");
const messages = document.getElementById("messages");

// The backend creates this ID. Sending it back continues the same chat.
let threadId = null;

// The results from the previous answer, so each answer shows only what changed
let lastPlan = null;

// True while the agents are working
let isBusy = false;

// The side results the backend sends, and their titles
const PANELS = [
  ["budget_results", "Budget"],
  ["flight_results", "Flight report"],
  ["hotel_results", "Hotels found"],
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

    // Called when the answer arrives, or when something fails
    stop() {
      clearInterval(timer);

      // A step still running here did not finish
      list.querySelectorAll(".running").forEach((step) => (step.className = "failed"));

      const count = list.children.length;
      if (count === 0) {
        box.remove();
        return;
      }
      summary.textContent = `Used ${count} step${count === 1 ? "" : "s"} in ${seconds()}s`;
      box.open = list.querySelector(".failed") !== null;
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
    const text = plan[key].trim();
    const isUnchanged = lastPlan && lastPlan[key] === plan[key];
    if (!text || isUnchanged) continue;

    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = title;

    let body;
    if (key === "weather_results") {
      body = makeWeather(text);
    } else {
      body = document.createElement("div");
      body.className = "panel-text";
      body.textContent = text;
    }

    details.append(summary, body);
    panels.append(details);
  }
  return panels;
}


// Shown under a plan that waits for the user's approval
function makeApproval() {
  const box = document.createElement("div");
  box.className = "approval";

  const text = document.createElement("p");
  text.textContent = "Happy with this plan? Approve it to get your final plan, or type what to change below.";

  const button = document.createElement("button");
  button.className = "approve";
  button.type = "button";
  button.textContent = "Approve plan";
  button.addEventListener("click", approvePlan);

  box.append(text, button);
  return box;
}


// The bot's answer: the text, the changed results and, if needed, the Approve button.
// It goes into the message that already holds the list of steps.
function addAnswer(plan, message) {
  if (plan.is_blocked) message.classList.add("blocked");

  // The answer is markdown: marked turns it into HTML, DOMPurify removes unsafe code
  const answer = document.createElement("div");
  answer.className = "answer";
  answer.innerHTML = DOMPurify.sanitize(marked.parse(plan.answer));
  message.append(answer);

  if (!plan.is_blocked) {
    message.append(makePanels(plan));
    lastPlan = plan;
  }

  if (plan.waiting_for_approval) {
    message.append(makeApproval());
  }
}


// ---------- The conversation ----------

function setBusy(busy) {
  isBusy = busy;
  sendButton.disabled = busy;
  newTripButton.disabled = busy;
}


function scrollToBottom() {
  window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
}


// Used for every turn: a new message, or approving a plan
async function talk(url, data, userText, waitingText) {
  if (isBusy) return;
  setBusy(true);
  welcome.hidden = true;
  messageBox.placeholder = "Ask or change anything";

  addUserMessage(userText);

  // Old Approve buttons stop working once the chat moves on
  document.querySelectorAll(".approve").forEach((button) => (button.disabled = true));

  // The bot's message starts with the list of steps, the answer comes below it
  const message = addMessage("bot");
  const steps = makeSteps(waitingText);
  message.append(steps.box);
  scrollToBottom();

  let gotAnswer = false;

  try {
    await streamRequest(url, data, (event) => {
      if (event.type === "step_start") steps.start(event.agent, event.label);
      if (event.type === "step_done") steps.finish(event.agent);
      if (event.type === "error") throw new Error(event.message);

      if (event.type === "answer") {
        gotAnswer = true;
        threadId = event.thread_id;
        steps.stop();
        addAnswer(event, message);
      }
    });

    if (!gotAnswer) throw new Error("The connection was lost. Please try again.");
  } catch (error) {
    steps.stop();
    addError(error.message, message);

    // If approving failed, let the user click Approve again
    if (data.approved) {
      const buttons = document.querySelectorAll(".approve");
      buttons[buttons.length - 1].disabled = false;
    }
  } finally {
    setBusy(false);
    scrollToBottom();
  }
}


function sendMessage(text) {
  talk(
    "/api/plan",
    { query: text, thread_id: threadId },
    text,
    "Working on it..."
  );
}


function approvePlan() {
  talk(
    "/api/approve",
    { thread_id: threadId, approved: true },
    "Approve plan",
    "Writing your final plan..."
  );
}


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


newTripButton.addEventListener("click", () => {
  threadId = null;
  lastPlan = null;
  messages.replaceChildren();
  welcome.hidden = false;
  messageBox.placeholder = "Where do you want to go?";
  messageBox.focus();
});
