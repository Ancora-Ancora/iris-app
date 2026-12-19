// The page of IRIS: it draws the state the server sends, and sends what the person asks.
// Every text is set as text, never as markup; the words of the page itself are in index.html.

const PAUSE = 1000; // ms between the end of an update and the next one
const PATIENCE = 5000; // ms after which the server is taken as not answering
const SILENT = "silent"; // the refusal of a server that does not answer

const byId = (id) => document.getElementById(id);
const thread = byId("thread");
const exchanges = byId("exchanges");
const draft = byId("draft");
const keep = byId("keep");
const news = byId("news");
const needServer = document.querySelectorAll("#send, .examples button");
const refusals = document.querySelectorAll("[data-refusal]");
const placeholder = draft.placeholder;

let shown = null; // the last state drawn, as the text it came in
let conversation = null; // its id
let drawn = []; // the text of each of its exchanges
let working = false; // a Run is in progress
let online = false; // the last answer of the server came
let sending = false; // an action is waiting for its answer
let sent = 0; // the number of the last request to the server
let latest = 0; // the number of the last one whose outcome was used
let atEnd = true; // the person is looking at the end of the thread
let updateNow = () => {};

// Drawing

const copy = (id) => byId(id).content.firstElementChild.cloneNode(true);

/** Put `text` in the element of that class inside `parent`, hidden when there is no text. */
function put(parent, name, text) {
  const element = parent.querySelector(`.${name}`);
  element.textContent = text ?? "";
  element.hidden = text === null;
}

function drawStep({ status, text, detail }) {
  const step = copy("step");
  for (const mark of step.querySelectorAll(".mark")) {
    if (!mark.classList.contains(status)) mark.remove();
  }
  put(step, "text", text);
  put(step, "detail", detail);
  return step;
}

function drawUnsent({ name, channel, address, text }) {
  const box = copy("unsent");
  put(box, "name", name);
  put(box, "place", `${channel}, ${address}`);
  box.querySelector("blockquote").textContent = text;
  return box;
}

/** Bring one exchange up to date in place, so that what the person unfolded stays so. */
function fill(element, exchange) {
  const find = (name) => element.querySelector(`.${name}`);
  put(element, "notice", exchange.notice);
  put(element, "request", exchange.request);
  find("kept").hidden = !exchange.kept;
  find("unsent").replaceChildren(...exchange.unsent.map(drawUnsent));
  put(element, "stopped", exchange.stopped);
  put(element, "answer", exchange.answer);
  put(element, "details", exchange.details);
  find("why").hidden = exchange.details === null;
  put(element, "steps-title", exchange.steps_title);

  const steps = find("steps");
  const folded = find("folded");
  steps.replaceChildren(...exchange.steps.map(drawStep));
  steps.hidden = folded.hidden = exchange.steps.length === 0;
  if (exchange.ended) {
    folded.append(steps);
  } else {
    folded.hidden = true;
    folded.after(steps);
  }
  find("working").hidden = exchange.ended;
}

/** Tell a screen reader the last piece of news, and only that. */
function announce(text) {
  if (news.textContent !== text) news.textContent = text;
}

function announceRun(exchange) {
  if (exchange.ended) {
    announce([exchange.stopped, exchange.answer].filter(Boolean).join(". "));
  } else {
    announce(exchanges.lastElementChild.querySelector(".working").textContent);
  }
}

function scrollToEnd() {
  thread.scrollTop = thread.scrollHeight;
  atEnd = true;
}

/** Draw a state, that came as `text`, touching only the exchanges that changed. */
function show(state, text) {
  if (text === shown) return;
  const first = shown === null;
  if (state.id !== conversation) {
    conversation = state.id;
    drawn = [];
    exchanges.replaceChildren();
    announce("");
  }
  state.exchanges.forEach((exchange, i) => {
    const now = JSON.stringify(exchange);
    if (now === drawn[i]) return;
    if (i === drawn.length) exchanges.append(copy("exchange"));
    fill(exchanges.children[i], exchange);
    drawn[i] = now;
    if (!first && i === state.exchanges.length - 1) announceRun(exchange);
  });
  byId("empty").hidden = state.exchanges.length > 0;
  working = state.working;
  shown = text;
  if (atEnd) scrollToEnd();
}

function drawControls() {
  const ready = online && !working && !sending;
  for (const button of needServer) button.disabled = !ready;
  draft.placeholder = working ? draft.dataset.working : placeholder;
}

function drawOnline(answers) {
  const notice = byId("offline");
  online = answers;
  if (!online && notice.hidden) announce(notice.textContent);
  if (online && news.textContent === notice.textContent) announce("");
  notice.hidden = online;
}

/** Show the notice for the refusal `code`, or none. */
function drawRefusal(code) {
  const known = [...refusals].some((notice) => notice.dataset.refusal === code);
  for (const notice of refusals) {
    notice.hidden = code === null || notice.dataset.refusal !== (known ? code : "other");
    if (!notice.hidden) announce(notice.textContent);
  }
}

// The server

/** Send a request and draw the state it answers with. Return the refusal, or null.
 *
 * The outcome of a request older than the last one used is not drawn: it would bring back a past
 * state.
 */
async function call(path, body) {
  const number = ++sent;
  const options = { signal: AbortSignal.timeout(PATIENCE) };
  if (body) {
    options.method = "POST";
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(body);
  }
  let text, answer;
  let refusal = null;
  try {
    const response = await fetch(path, options);
    text = await response.text();
    answer = JSON.parse(text);
    if (!response.ok) refusal = answer.error ?? SILENT;
  } catch {
    refusal = SILENT; // also when something else answers in place of the server of the page
  }
  if (number > latest) {
    latest = number;
    drawOnline(refusal !== SILENT);
    if (refusal === null) show(answer, text);
    drawControls();
  }
  return refusal;
}

async function send(text) {
  if (!online || working || sending || !text.trim()) return;
  sending = true;
  drawControls();
  drawRefusal(null);
  const refusal = await call("/api/requests", { conversation, text, keep: keep.checked });
  sending = false;
  if (refusal === null) {
    if (draft.value === text) draft.value = ""; // not what was written beside an example
    keep.checked = false;
    scrollToEnd();
    // The button just used is disabled or gone: the keyboard goes on from the thread.
    if (document.activeElement.matches("body, :disabled")) thread.focus({ preventScroll: true });
  } else {
    drawRefusal(refusal);
    updateNow();
  }
  drawControls();
}

/** Keep the page up to date, one request at a time and none beside an action. */
async function follow() {
  for (;;) {
    if (!sending) await call("/api/conversation");
    await new Promise((resolve) => {
      updateNow = resolve;
      setTimeout(resolve, PAUSE);
    });
  }
}

// The person

byId("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  send(draft.value);
});

draft.addEventListener("keydown", (event) => {
  // Some browsers end the composition before this event: then only the code 229 tells.
  const composing = event.isComposing || event.keyCode === 229;
  if (event.key !== "Enter" || event.shiftKey || composing) return;
  event.preventDefault();
  send(draft.value);
});

draft.addEventListener("input", () => drawRefusal(null));

document.querySelector(".examples").addEventListener("click", (event) => {
  const example = event.target.closest("button");
  if (example) send(example.textContent);
});

const look = () => {
  atEnd = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 24;
};
thread.addEventListener("scroll", look);
thread.addEventListener("toggle", look, true); // it does not bubble

const stayAtEnd = () => {
  if (atEnd) scrollToEnd();
};
new ResizeObserver(stayAtEnd).observe(thread); // a longer draft or a notice leaves it less room
document.fonts.addEventListener("loadingdone", stayAtEnd);

follow();
