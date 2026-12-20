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
const news = byId("news"); // what a screen reader is told of the Runs and of the server
const refusal = byId("refusal"); // and of a refused action: neither text takes the other's place
const desk = byId("desk");
const bar = byId("bar");
const dialog = byId("restart");
const restartButton = byId("new");
const confirmButton = byId("confirm");
const cancelButton = byId("cancel");
const needServer = document.querySelectorAll("#send, .examples button");
const refusals = document.querySelectorAll("[data-refusal]");
const placeholder = draft.placeholder;
const things = new WeakMap(); // the entry each item of the column was drawn from, as text

let shown = null; // the last state drawn, as the text it came in
let conversation = null; // its id
let drawn = []; // the text of each of its exchanges
let working = false; // a Run is in progress
let online = false; // the last answer of the server came
let sending = false; // an action is waiting for its answer
let sent = 0; // the number of the last request to the server
let latest = 0; // the number of the last one whose outcome was used
let atEnd = true; // the person is looking at the end of the thread
let outdated = false; // the state is wanted again at once
let leaving = null; // the id of the Conversation the open dialog is about
let endPause = () => {};

// The keyboard

/** Whether the keyboard can go on from the element. */
const holds = (element) =>
  element.isConnected && !element.matches(":disabled") && element.checkVisibility({ visibilityProperty: true });

/** Make a change of the page; what it removes, hides or disables gives the focus to its neighbour. */
function keepingFocus(change) {
  const focused = document.activeElement;
  const beside = [dialog, desk].find((part) => part.contains(focused));
  change();
  if (holds(focused)) return;
  if (beside === dialog && dialog.open) {
    cancelButton.focus();
  } else if (beside === desk) {
    bar.focus(); // it takes the focus on a narrow screen only
    if (document.activeElement !== bar) desk.focus({ preventScroll: true });
  } else {
    thread.focus({ preventScroll: true });
  }
}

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

/** Bring one list of the column up to date; the items that stay are not touched, nor is the focus. */
function drawPile(name, entries) {
  const pile = byId(name);
  const list = pile.querySelector("ul");
  const texts = entries.map((entry) => JSON.stringify(entry));
  for (const item of [...list.children]) {
    if (!texts.includes(things.get(item))) item.remove();
  }
  entries.forEach(({ title, text, exchange }, i) => {
    const there = list.children[i];
    if (there && things.get(there) === texts[i]) return;
    const item = copy("thing");
    put(item, "title", title);
    put(item, "more", text);
    item.firstElementChild.dataset.exchange = exchange;
    things.set(item, texts[i]);
    list.insertBefore(item, there ?? null);
  });
  while (list.children.length > entries.length) list.lastElementChild.remove();
  pile.hidden = entries.length === 0;
}

function drawColumn({ summary, ...piles }) {
  for (const name of ["messages", "reminders", "notes", "missed"]) drawPile(name, piles[name]);
  byId("nothing").hidden = desk.querySelector(".thing") !== null;
  byId("summary").textContent = summary;
  bar.hidden = false;
}

/** Open or close the column where it is a sheet; on a wide screen nothing changes. */
function setSheet(open) {
  document.querySelector("main").classList.toggle("sheet", open);
  bar.setAttribute("aria-expanded", open);
}

/** Mark the request an item of the column came from, and bring the person there. */
function goTo(position) {
  setSheet(false);
  exchanges.querySelector(".lit")?.classList.remove("lit");
  const exchange = exchanges.children[position].querySelector(".exchange");
  exchange.classList.add("lit");
  exchange.scrollIntoView({ block: "start" });
  look(); // at once: the thread has just changed height, and may go back to its end
  exchange.querySelector(".request").focus({ preventScroll: true });
}

/** Tell a screen reader the last piece of news, and only that. */
function announce(text, region = news) {
  if (region.textContent !== text) region.textContent = text;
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
function draw(state, text) {
  if (text === shown) return;
  const now = state.exchanges.map((exchange) => JSON.stringify(exchange)); // before any change
  const first = shown === null;
  if (state.id !== conversation) {
    conversation = state.id;
    drawn = [];
    exchanges.replaceChildren();
    setSheet(false);
    atEnd = true;
    announce("");
  }
  state.exchanges.forEach((exchange, i) => {
    if (now[i] === drawn[i]) return;
    if (i === drawn.length) exchanges.append(copy("exchange"));
    fill(exchanges.children[i], exchange);
    drawn[i] = now[i];
    if (!first && i === state.exchanges.length - 1) announceRun(exchange);
  });
  drawColumn(state.column);
  byId("empty").hidden = state.exchanges.length > 0;
  working = state.working;
  shown = text;
  if (atEnd) scrollToEnd();
}

/** Draw a state and tell whether it could be drawn; if not, the next one is drawn from nothing. */
function show(state, text) {
  try {
    keepingFocus(() => draw(state, text));
    return true;
  } catch (error) {
    console.error(error);
    shown = conversation = null;
    drawn = [];
    return false;
  }
}

function drawControls() {
  const ready = online && !working && !sending;
  keepingFocus(() => {
    for (const button of needServer) button.disabled = !ready;
    restartButton.disabled = !online;
    confirmButton.disabled = !online || sending;
  });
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
  let told = "";
  const known = [...refusals].some((notice) => notice.dataset.refusal === code);
  for (const notice of refusals) {
    notice.hidden = code === null || notice.dataset.refusal !== (known ? code : "other");
    if (!notice.hidden) told = notice.textContent;
  }
  announce(told, refusal); // emptied with the notice, so that the same one is told again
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
  let code = null;
  try {
    const response = await fetch(path, options);
    text = await response.text();
    answer = JSON.parse(text);
    if (!response.ok) code = answer.error ?? SILENT;
  } catch {
    code = SILENT; // also when something else answers in place of the server of the page
  }
  if (number > latest) {
    latest = number;
    if (code === null && !show(answer, text)) code = SILENT;
    drawOnline(code !== SILENT);
    drawControls();
  }
  return code;
}

function updateNow() {
  outdated = true; // for an update in progress, which may bring the state of before
  endPause();
}

/** Do one action of the person, with no update beside it. Return the refusal, or null. */
async function act(path, body) {
  const focused = document.activeElement; // the button just used is disabled meanwhile
  sending = true;
  drawControls();
  drawRefusal(null);
  try {
    return await call(path, body);
  } finally {
    sending = false;
    drawControls();
    if (document.activeElement === thread && holds(focused)) focused.focus({ preventScroll: true });
  }
}

/** Send a request: the text in the box, or an example, which leaves the box alone. */
async function send(text, { fromBox }) {
  if (!online || working || sending || !text.trim()) return;
  const code = await act("/api/requests", { conversation, text, keep: keep.checked });
  if (code === null) {
    if (fromBox && draft.value.startsWith(text)) {
      draft.setRangeText("", 0, text.length, "preserve"); // what was added meanwhile stays
    }
    keep.checked = false;
    scrollToEnd();
  } else {
    drawRefusal(code);
    updateNow();
  }
}

/** End the Conversation `id` and start a new one; the text being written stays. */
async function restart(id) {
  if (!online || sending) return;
  const code = await act("/api/conversation", { conversation: id });
  if (code === null) {
    announce(byId("empty").querySelector("h2").textContent);
  } else {
    drawRefusal(code === "closed" ? "restart-closed" : "restart-silent");
    updateNow();
  }
}

/** Keep the page up to date, one request at a time and none beside an action. */
async function follow() {
  for (;;) {
    if (!sending) {
      outdated = false;
      await call("/api/conversation");
    }
    if (outdated && !sending) continue;
    await new Promise((resolve) => {
      endPause = resolve;
      setTimeout(resolve, PAUSE);
    });
  }
}

// The person

byId("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  send(draft.value, { fromBox: true });
});

draft.addEventListener("keydown", (event) => {
  // Some browsers end the composition before this event: then only the code 229 tells.
  const composing = event.isComposing || event.keyCode === 229;
  if (event.key !== "Enter" || event.shiftKey || composing) return;
  event.preventDefault();
  send(draft.value, { fromBox: true });
});

draft.addEventListener("input", () => drawRefusal(null));

document.querySelector(".examples").addEventListener("click", (event) => {
  const example = event.target.closest("button");
  if (example) send(example.textContent, { fromBox: false });
});

bar.addEventListener("click", () => setSheet(bar.getAttribute("aria-expanded") === "false"));

desk.addEventListener("click", (event) => {
  const thing = event.target.closest(".thing");
  if (thing) goTo(Number(thing.dataset.exchange));
});

document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || bar.getAttribute("aria-expanded") === "false") return;
  setSheet(false);
  bar.focus();
});

restartButton.addEventListener("click", () => {
  leaving = conversation; // if another page starts a new one meanwhile, that one is not lost
  dialog.showModal();
});
// The browser gives the focus back to the button that opened the dialog, unless it is disabled.
dialog.addEventListener("close", () => {
  const focused = document.activeElement;
  if (focused === document.body || !holds(focused)) thread.focus({ preventScroll: true });
});
cancelButton.addEventListener("click", () => dialog.close());
confirmButton.addEventListener("click", () => {
  dialog.close();
  restart(leaving);
});

const look = () => {
  atEnd = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 24;
};
thread.addEventListener("scroll", look);
/** Something unfolded at the end stays in view, as much of it as fits from its summary down. */
function unfolded(event) {
  if (!atEnd) return look(); // no scroll comes when the thread only grows
  scrollToEnd();
  const above = thread.getBoundingClientRect().top - event.target.querySelector("summary").getBoundingClientRect().top;
  if (above > 0) {
    thread.scrollTop -= above;
    look();
  }
}
thread.addEventListener("toggle", unfolded, true); // it does not bubble

const stayAtEnd = () => {
  if (atEnd) scrollToEnd();
};
new ResizeObserver(stayAtEnd).observe(thread); // a longer draft or a notice leaves it less room
document.fonts.addEventListener("loadingdone", stayAtEnd);

follow();
