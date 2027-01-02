// The page of IRIS: it draws the state the server sends, and sends what the person asks.
// Every text is set as text, never as markup; the words of the page itself are in index.html.
// The menu, the address of each view and the theme are of shell.js.

import { currentView, markMenu, nameView, openShell, showView } from "./shell.js";

const PAUSE = 1000; // ms between the end of an update and the next one
const PATIENCE = 5000; // ms after which the server is taken as not answering
const PATIENCE_WITH_FILES = 60000; // while it receives a file, or prepares those of a request
const MOST_FILES = 4; // of a request, as the server says
const LARGEST_FILE = 20_000_000; // bytes
const READABLE = /\.(png|jpe?g|webp|pdf)$/i; // a first look at the name: the server looks inside
const NOTICING = 1000; // ms before a question just shown or uncovered can be answered: longer than the slowest double click
const SILENT = "silent"; // the refusal of a server that does not answer

const byId = (id) => document.getElementById(id);
const thread = byId("thread");
const exchanges = byId("exchanges");
const draft = byId("draft");
const keep = byId("keep");
const news = byId("news"); // what a screen reader is told of the Runs and of the server
const refusal = byId("refusal"); // and of a refused action: neither text takes the other's place
const menu = byId("menu");
const views = document.querySelectorAll("[data-view]");
const newTitle = byId("title").textContent; // of the Conversation, until it has a request
const dialog = byId("restart");
const restartButton = byId("new");
const confirmButton = byId("confirm");
const cancelButton = byId("cancel");
const needServer = document.querySelectorAll("#send, #attach, .examples button");
const refusals = document.querySelectorAll("[data-refusal]");
const hold = byId("hold");
const leavingLine = dialog.querySelector(".leaving");
const savedList = byId("saved");
const attach = byId("attach");
const picker = byId("files");
const chosenList = byId("chosen");
const modeList = byId("modes").querySelector("ul");
const placeholder = draft.placeholder;
const pageTitle = document.title;
const things = new WeakMap(); // the entry each item of a view or box was drawn from, as text

let shown = null; // the last state drawn, as the text it came in
let conversation = null; // its id
let drawn = []; // the text of each of its exchanges
let working = false; // a Run is in progress
let unsaved = false; // what it says would be lost
let kept = false; // it is in the menu
let pending = null; // what waits for the person, as the state gives it
let told = null; // the last one held and told to a screen reader: its Conversation and number
let noticing = null; // the timer of NOTICING: while it runs, nothing can be answered
let online = false; // the last answer of the server came
let sending = false; // an action is waiting for its answer
let sent = 0; // the number of the last request to the server
let latest = 0; // the number of the last one whose outcome was used
let atEnd = true; // the person is looking at the end of the thread
let place = 0; // where the thread was scrolled to: hidden by another view, it forgets
let outdated = false; // the state is wanted again at once
let leaving = null; // the id of the Conversation the open dialog is about
let wanted = null; // the id of the saved one to open in its place, null for a new one
let chosen = []; // the files for the next request, still only in the browser
let endPause = () => {};

// The keyboard

/** Whether the keyboard can go on from the element. */
const holds = (element) =>
  element.isConnected && !element.matches(":disabled") && element.checkVisibility({ visibilityProperty: true });

/** Make a change of the page; what it removes, hides or disables gives the focus to its neighbour. */
function keepingFocus(change) {
  const focused = document.activeElement;
  const beside = [dialog, menu, ...views].find((part) => part.contains(focused));
  change();
  if (holds(focused)) return;
  if (beside === dialog && dialog.open) {
    cancelButton.focus();
  } else if (beside === menu) {
    menu.querySelector("a").focus();
  } else {
    (sameQuestion(focused) ?? region()).focus({ preventScroll: true });
  }
}

/** What the keyboard scrolls in the view shown. */
const region = () => document.querySelector("[data-view]:not([hidden]) .scroll");

/** The box now drawn for the question that `element` was in, or for one of its buttons: its outcome. */
function sameQuestion(element) {
  const number = element.closest?.(".message")?.dataset.number;
  const box = number && thread.querySelector(`.message[data-number="${number}"]`);
  return box && holds(box) ? box : null;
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

const PLAN_MARKS = { done: "✓", in_progress: "…", pending: "" };

function drawPlanStep({ text, status, said }) {
  const step = copy("plan-step");
  const mark = step.querySelector(".mark");
  mark.classList.add(status);
  mark.textContent = PLAN_MARKS[status];
  put(step, "text", text);
  put(step, "said", said);
  return step;
}

/** The Plan under its request: open while IRIS works, folded once the request ends. In between and
 * after, it stays as the person leaves it.
 */
function drawPlan(plan, written, ended) {
  plan.hidden = written === null;
  if (written === null) return;
  plan.querySelector("summary").textContent = written.title;
  plan.querySelector("ol").replaceChildren(...written.steps.map(drawPlanStep));
  const first = plan.dataset.ended === undefined;
  if (first || (ended && plan.dataset.ended === "no")) plan.open = !ended;
  plan.dataset.ended = ended ? "yes" : "no";
}

/** Where the browser saves a file of the Workspace from. */
const addressOf = (path) => `/api/files/${path.split("/").map(encodeURIComponent).join("/")}`;

/** A call put to the person: asked with its two answers when it is the one waiting, else its outcome. */
function drawQuestion({ number, outcome, question, title, why, facts, file, lost, text, text_label, details }, asks) {
  const box = copy("message");
  box.dataset.number = number;
  box.classList.toggle("waiting", outcome === "waiting");
  put(box, "question", question);
  put(box, "title", title);
  put(box, "reason", why);
  box.querySelector(".to").replaceChildren(
    ...facts.flatMap(({ label, value }) => [
      Object.assign(document.createElement("dt"), { textContent: label }),
      Object.assign(document.createElement("dd"), { textContent: value }),
    ]),
  );
  const link = box.querySelector(".download");
  if (file === null) {
    link.remove();
  } else {
    link.href = addressOf(file.path);
    link.querySelector(".which").textContent = file.name;
  }
  put(box, "lost", lost);
  put(box, "text-label", text_label);
  put(box, "cause", details);
  const quoted = box.querySelector("blockquote");
  quoted.textContent = text ?? "";
  quoted.hidden = text === null;
  quoted.classList.toggle("new", text_label !== null);
  box.querySelector(".failure").hidden = details === null;
  const decide = box.querySelector(".decide");
  decide.hidden = !asks;
  if (asks) {
    box.classList.add("asks");
    box.querySelector(".yes").textContent = pending.yes;
    box.querySelector(".no").textContent = pending.no;
    for (const button of decide.children) {
      button.dataset.number = number;
      button.disabled = !canDecide(); // drawControls, after each draw, has the last word
    }
  }
  return box;
}

/** Bring the questions of one exchange up to date; a box that stays is not touched, nor what is unfolded. */
function drawQuestions(list, questions) {
  const entries = questions.map((entry) => [entry, entry.number === pending?.number]);
  // A file that goes or comes back takes or gives its link, and the box stays as it is.
  const texts = entries.map(([entry, asks]) =>
    JSON.stringify([{ ...entry, file: entry.file?.path ?? null }, asks]),
  );
  [...list.children].forEach((box, i) => {
    if (things.get(box) !== texts[i]) box.remove();
  });
  entries.forEach(([entry, asks], i) => {
    let box = list.children[i];
    if (!box || things.get(box) !== texts[i]) {
      box = drawQuestion(entry, asks);
      things.set(box, texts[i]);
      list.insertBefore(box, list.children[i] ?? null);
    }
    if (entry.file !== null) box.querySelector(".download").hidden = !entry.file.there;
  });
}

/** A Citation of an answer: where it comes from, or that it does not hold, the words quoted and their columns. */
function drawSource({ title, quoted, holds, columns }) {
  const item = copy("source");
  put(item, "title", title);
  item.querySelector("q").textContent = quoted;
  put(item, "columns", columns);
  item.classList.toggle("unverified", !holds);
  return item;
}

/** A page of the web, as a link that opens apart; the server lets only addresses of the web through. */
function drawPage({ title, site, url }) {
  const item = copy("web-page");
  const link = item.querySelector("a");
  link.textContent = title;
  link.href = url;
  put(item, "site", site);
  return item;
}

/** Where an answer comes from. Drawn again only when it changes: a link in use keeps its focus. */
function drawSources(section, sources, pages) {
  const drawn = JSON.stringify([sources, pages]);
  section.hidden = sources.length + pages.length === 0;
  if (section.dataset.drawn === drawn) return;
  section.dataset.drawn = drawn;
  section.querySelector("ul").replaceChildren(...sources.map(drawSource), ...pages.map(drawPage));
}

/**
 * Bring a list of files of the Workspace up to date, each known by its path. Those that stay are not
 * drawn again: a link in use keeps its focus. `fill` draws what a list says of a file beside its name.
 */
function drawFiles(list, template, files, fill) {
  const focused = document.activeElement;
  const there = new Map([...list.children].map((item) => [item.dataset.path, item]));
  const named = new Set(files.map(({ path }) => path));
  for (const [path, item] of there) if (!named.has(path)) item.remove();
  files.forEach((file, i) => {
    const { name, path } = file;
    const item = there.get(path) ?? copy(template);
    if (!there.has(path)) {
      item.dataset.path = path;
      item.querySelector(".title").textContent = item.querySelector(".which").textContent = name;
      item.querySelector("a").href = addressOf(path);
    }
    fill(item, file);
    if (list.children[i] !== item) list.insertBefore(item, list.children[i] ?? null);
  });
  if (focused !== document.activeElement && holds(focused)) focused.focus({ preventScroll: true }); // its item moved
}

/** The files a request created or changed, under its answer; one deleted since can only be named. */
function drawDocuments(list, documents) {
  drawFiles(list, "document", documents, (item, { there }) => {
    item.querySelector("a").hidden = !there;
    item.querySelector(".gone").hidden = there;
  });
  list.hidden = documents.length === 0;
}

/** Bring one exchange up to date in place, so that what the person unfolded stays so. */
function fill(element, exchange) {
  const find = (name) => element.querySelector(`.${name}`);
  put(element, "notice", exchange.notice);
  find("mode-line").hidden = exchange.mode_changed === null;
  find("mode-line").querySelector(".name").textContent = exchange.mode_changed ?? "";
  put(element, "request", exchange.request);
  find("files").replaceChildren(
    ...exchange.attachments.map((name) => Object.assign(document.createElement("li"), { textContent: name })),
  );
  find("files").hidden = exchange.attachments.length === 0;
  find("kept").hidden = !exchange.kept;
  drawPlan(find("plan"), exchange.plan, exchange.ended);
  drawQuestions(find("asked"), exchange.asked);
  put(element, "stopped", exchange.stopped);
  put(element, "answer", exchange.answer);
  put(element, "details", exchange.details);
  find("why").hidden = exchange.details === null;
  drawDocuments(find("documents"), exchange.documents);
  drawSources(find("sources"), exchange.sources, exchange.pages);
  put(element, "steps-title", exchange.steps_title);

  const steps = find("steps");
  const folded = find("folded");
  steps.replaceChildren(...exchange.steps.map(drawStep));
  steps.hidden = folded.hidden = exchange.steps.length === 0;
  if (exchange.ended) {
    folded.append(steps);
  } else {
    folded.hidden = true;
    find("asked").before(steps); // what the Turn did so far, above the question it waits on
  }
  find("working").hidden = exchange.ended;
}

/** Bring one list of a view up to date; the items that stay are not touched, nor is the focus. */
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
    const item = copy(exchange === null ? "still" : "thing");
    put(item, "title", title);
    put(item, "more", text);
    if (exchange !== null) item.firstElementChild.dataset.exchange = exchange;
    things.set(item, texts[i]);
    list.insertBefore(item, there ?? null);
  });
  while (list.children.length > entries.length) list.lastElementChild.remove();
  pile.hidden = entries.length === 0;
}

/** The files of the Workspace, with the folder they are in. */
function drawWorkspace({ folder, list, more, problem }) {
  byId("where-files").hidden = folder === null;
  byId("folder").textContent = folder ?? "";
  drawFiles(byId("my-files").querySelector("ul"), "file", list, (item, { text }) => put(item, "more", text));
  byId("my-files").hidden = list.length === 0;
  byId("more-files").hidden = !more;
  byId("files-unreadable").hidden = problem === null;
  byId("files-unreadable").textContent = problem ?? "";
}

/** The numbers of the last days and the latest Runs. */
function drawRuns({ readable, week, list }) {
  byId("runs-unreadable").hidden = readable;
  if (!readable) return; // those shown before are still true
  byId("week").querySelector("p").textContent = week ?? "";
  byId("week").hidden = week === null;
  drawFolded("runs", "run", list, (item, run) => {
    item.querySelector(".turns").replaceChildren(...run.turns.map(drawTurn));
    put(item, "stop", run.stop);
  });
}

/**
 * Bring up to date a list whose items unfold. What an open one shows never changes: it stays as it
 * is, also when it is too old for the list. `fill` draws what the server tells of an item.
 */
function drawFolded(name, template, list, fill) {
  const shownItems = byId(name).querySelector("ul");
  const there = new Map([...shownItems.children].map((item) => [item.dataset.id, item]));
  const listed = new Set(list.map(({ id }) => id));
  for (const [id, item] of there) if (!listed.has(id) && !item.querySelector("details").open) item.remove();
  list.forEach(({ id, title, when, more }, i) => {
    if (shownItems.children[i]?.dataset.id === id) return;
    const item = there.get(id) ?? copy(template);
    item.dataset.id = id;
    put(item, "title", title);
    put(item, "when", when);
    put(item, "more", more);
    if (!there.has(id)) {
      const path = `/api/${name}/${encodeURIComponent(id)}`;
      item.querySelector("details").addEventListener("toggle", () => unfold(item, path, fill));
    }
    shownItems.insertBefore(item, shownItems.children[i] ?? null);
  });
  byId(name).hidden = list.length === 0;
}

/** Read what an item holds the first time it is opened, and again after a failure. */
async function unfold(item, path, fill) {
  const failed = item.querySelector(".alert");
  if (!item.querySelector("details").open || item.querySelector(".turns").children.length > 0 || item.dataset.reading) return;
  item.dataset.reading = "yes";
  failed.hidden = true;
  try {
    const answer = await fetch(path, { signal: AbortSignal.timeout(PATIENCE) });
    if (!answer.ok) throw new Error(answer.status);
    fill(item, await answer.json());
  } catch {
    failed.hidden = false;
  } finally {
    delete item.dataset.reading;
  }
}

function drawReports(list) {
  drawFolded("reports", "report", list, (item, report) => {
    item.querySelector(".turns").replaceChildren(
      ...report.cases.map(({ title, outcome, notes }) => {
        const one = copy("case");
        put(one, "title", title);
        put(one, "status", outcome);
        one.querySelector(".notes").replaceChildren(
          ...notes.map((text) => Object.assign(document.createElement("li"), { textContent: text })),
        );
        return one;
      }),
    );
  });
}

function drawTurn({ title, message, calls }) {
  const turn = copy("turn");
  put(turn, "title", title);
  put(turn, "said", message);
  const list = turn.querySelector(".calls");
  list.replaceChildren(
    ...calls.map((call) => {
      const item = copy("call");
      for (const name of ["name", "arguments", "status", "outcome"]) put(item, name, call[name]);
      return item;
    }),
  );
  return turn;
}

/** Draw the views beside the Conversation, and what the menu says of them. */
function drawViews({ waiting, records, outbox, memory, knowledge, files, runs, reports }) {
  drawWorkspace(files);
  drawRuns(runs);
  drawReports(reports);
  drawPile("waiting", waiting);
  drawPile("reminders", records.reminders);
  drawPile("notes", records.notes);
  drawPile("not-saved", records.missed);
  drawPile("sent", outbox.sent);
  drawPile("not-sent", outbox.missed);
  drawPile("earlier-records", records.earlier);
  drawPile("earlier-sent", outbox.earlier);
  for (const name of ["preferences", "people", "facts", "memories"]) drawPile(name, memory[name]);
  byId("unreadable").hidden = memory.readable;
  drawPile("documents", knowledge.documents);
  byId("not-searched").hidden = knowledge.problem === null;
  byId("not-searched").textContent = knowledge.problem ?? "";
  for (const nothing of document.querySelectorAll(".nothing")) {
    nothing.hidden = nothing.closest("[data-view]").querySelector(".thing, .alert:not([hidden])") !== null;
  }
  const count = byId("count");
  count.textContent = waiting.length;
  count.hidden = waiting.length === 0;
  markMenu(waiting.length > 0);
}

function drawMode({ key, name, in_use: used, manner, skills, problem }) {
  const card = copy("mode-card");
  card.dataset.mode = key;
  card.classList.toggle("used", used);
  card.querySelector("h3 .name").textContent = name;
  card.querySelector(".in-use").hidden = !used;
  put(card, "manner", manner);
  put(card, "problem", problem);
  card.querySelector("ul").replaceChildren(
    ...skills.map(({ name, text }) => {
      const item = copy("skill");
      put(item, "title", name);
      put(item, "more", text);
      return item;
    }),
  );
  card.querySelector(".skills").hidden = skills.length === 0;
  const button = card.querySelector("button");
  if (used || problem !== null) {
    button.remove();
  } else {
    button.dataset.mode = key;
    button.querySelector(".name").textContent = name;
    button.disabled = true; // drawControls, after each draw, has the last word
  }
  return card;
}

/** The Modes, and what holds for them; `settings` is null when the server knows no Mode to choose. */
function drawSettings(settings) {
  byId("settings-on").hidden = settings === null;
  byId("settings-off").hidden = settings !== null;
  byId("mode-chip").hidden = settings === null;
  for (const name of ["modes", "tables"]) byId(name).hidden = settings === null;
  if (settings === null) return;
  const { mode, cards, lasting, tables } = settings;
  byId("mode-chip").querySelector(".name").textContent = mode;
  byId("lasting").textContent = lasting;
  put(byId("tables"), "title", tables.title);
  put(byId("tables"), "more", tables.text);
  const drawnCards = JSON.stringify(cards);
  if (things.get(modeList) === drawnCards) return; // not rebuilt: the focus would be lost
  const focused = document.activeElement.closest?.(".mode")?.dataset.mode;
  things.set(modeList, drawnCards);
  modeList.replaceChildren(...cards.map(drawMode));
  if (focused !== undefined) modeCard(focused)?.focus({ preventScroll: true });
}

const modeCard = (key) => [...modeList.children].find((card) => card.dataset.mode === key);

/** The Conversation is called by its first request, at the top and in the menu. */
function drawName(first) {
  nameView("", first?.request ?? newTitle);
  byId("open-title").textContent = first?.request ?? "";
  byId("open-one").hidden = !first;
}

/** The other saved Conversations; null, when they cannot be read, leaves those shown before. */
function drawSaved(saved, first) {
  if (saved !== null && things.get(savedList) !== JSON.stringify(saved)) {
    const focused = document.activeElement.dataset.saved;
    things.set(savedList, JSON.stringify(saved));
    savedList.replaceChildren(
      ...saved.map(({ id, title, date }) => {
        const item = copy("saved-one");
        const button = item.querySelector("button");
        button.dataset.saved = id;
        button.title = date;
        button.querySelector("span").textContent = title;
        return item;
      }),
    );
    if (focused !== undefined) savedButtons().find((button) => button.dataset.saved === focused)?.focus();
  }
  savedList.hidden = savedList.children.length === 0;
  byId("no-saved").hidden = !savedList.hidden || Boolean(first) || saved === null;
}

const savedButtons = () => [...savedList.querySelectorAll("button")];

/** Mark the request an item came from, and bring the person there. */
function goTo(position) {
  showView("");
  exchanges.querySelector(".lit")?.classList.remove("lit");
  const exchange = exchanges.children[position].querySelector(".exchange");
  exchange.classList.add("lit");
  exchange.scrollIntoView({ block: "start" });
  exchange.querySelector(".asks")?.scrollIntoView({ block: "nearest" }); // the question waiting first
  look(); // at once: the thread has just been shown, and may go back to its end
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
  pending = state.pending;
  // An exchange is drawn again also when what it asks stops or starts waiting for the person.
  const asks = (exchange) => exchange.asked.some((entry) => entry.number === pending?.number);
  const now = state.exchanges.map((exchange) => JSON.stringify([exchange, asks(exchange)])); // before any change
  const first = shown === null;
  if (state.id !== conversation) {
    conversation = state.id;
    drawn = [];
    exchanges.replaceChildren();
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
  drawViews(state);
  drawSettings(state.settings);
  drawName(state.exchanges[0]);
  drawSaved(state.saved, state.exchanges[0]);
  unsaved = state.unsaved;
  kept = state.kept;
  byId("unsaved").hidden = !unsaved;
  byId("empty").hidden = state.exchanges.length > 0;
  working = state.working;
  byId("mode-wait").hidden = !working || state.settings === null;
  byId("lasting").hidden = working || state.settings === null;
  drawPending();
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

/** Tell that IRIS waits for the person: in the title, and once for each question to a screen reader.
 *
 * A question just shown is also held: it cannot be answered at once. What the page says of it is the
 * state's: a message and a file have words of their own.
 */
function drawPending() {
  document.title = pending ? document.body.dataset.waitingTitle : pageTitle;
  const key = pending && `${conversation} ${pending.number}`; // each server numbers from 1 again
  if (key && key !== told) {
    told = key;
    holdAnswers();
    announce(pending.said);
  }
  if (pending) byId("waiting").querySelector("h2").textContent = pending.heading;
  hold.textContent = pending?.hold ?? "";
  drawLeaving();
}

/** Hold the answers for a while: a question that appears, or that the menu, another view or the confirmation stops
 * covering, can be under the pointer of a double click made on something else.
 */
function holdAnswers() {
  clearTimeout(noticing);
  noticing = setTimeout(() => {
    noticing = null;
    drawControls();
  }, NOTICING);
  drawControls();
}

/** The confirmation says what is lost with the Conversation it ends, also when that changes while it is open. */
function drawLeaving() {
  const open = conversation === leaving;
  dialog.querySelector(".busy").hidden = !open || !working;
  dialog.querySelector(".lost").hidden = !open || !unsaved;
  dialog.querySelector(".safe").hidden = !open || working || unsaved || !kept;
  leavingLine.hidden = !pending || conversation !== leaving;
  leavingLine.textContent = pending?.leaving ?? "";
}

const canDecide = () => online && !sending && noticing === null;

function drawControls() {
  const ready = online && !working && !sending;
  keepingFocus(() => {
    for (const button of needServer) button.disabled = !ready;
    for (const button of modeList.querySelectorAll("button")) button.disabled = !ready;
    restartButton.disabled = !online && drawn.length > 0; // an empty one is only shown
    confirmButton.disabled = !online || sending;
    for (const button of savedButtons()) button.disabled = !online || sending;
    for (const button of thread.querySelectorAll(".decide button")) button.disabled = !canDecide();
    for (const button of chosenList.querySelectorAll("button")) button.disabled = sending;
  });
  draft.placeholder = pending ? pending.hold : working ? draft.dataset.working : placeholder;
  drawHold();
}

/** While something waits, say why a text written in the box is not sent. */
function drawHold() {
  hold.hidden = !pending || draft.value === "";
}

function drawOnline(answers) {
  const notice = byId("offline");
  online = answers;
  if (!online && notice.hidden) announce(notice.textContent);
  if (online && news.textContent === notice.textContent) announce("");
  notice.hidden = online;
}

/** The files that go with the next request, each with the button that removes it. */
function drawChosen() {
  chosenList.replaceChildren(
    ...chosen.map((file) => {
      const item = copy("chosen-one");
      item.querySelector(".name").textContent = item.querySelector(".which").textContent = item.title = file.name;
      item.querySelector("button").addEventListener("click", () => remove(file));
      return item;
    }),
  );
  chosenList.hidden = chosen.length === 0;
}

function remove(file) {
  if (sending) return;
  const place = chosen.indexOf(file);
  chosen = chosen.filter((other) => other !== file);
  drawRefusal(null);
  drawChosen();
  const beside = chosenList.querySelectorAll("button")[Math.min(place, chosen.length - 1)];
  (beside ?? (attach.disabled ? draft : attach)).focus();
}

/** Add to those chosen the files that can be read; the first refusal is told. */
function choose(files) {
  let code = null;
  for (const file of files) {
    const same = (other) => ["name", "size", "lastModified"].every((key) => other[key] === file[key]);
    if (chosen.some(same)) continue;
    const refused = !READABLE.test(file.name)
      ? "attachment_type"
      : file.size > LARGEST_FILE
        ? "attachment_size"
        : chosen.length === MOST_FILES
          ? "attachment_count"
          : null;
    if (refused === null) chosen.push(file);
    code ??= refused;
  }
  drawRefusal(code);
  drawChosen();
}

/** Show the notice for the refusal `code`, or none; `name` is the file it is about. */
function drawRefusal(code, name = "") {
  let told = "";
  const known = [...refusals].some((notice) => notice.dataset.refusal === code);
  for (const notice of refusals) {
    notice.hidden = code === null || notice.dataset.refusal !== (known ? code : "other");
    if (notice.hidden) continue;
    for (const about of notice.querySelectorAll(".name")) about.textContent = name;
    told = notice.textContent;
  }
  announce(told, refusal); // emptied with the notice, so that the same one is told again
}

// The server

/** Send a request and draw the state it answers with. Return the refusal, or null.
 *
 * The outcome of a request older than the last one used is not drawn: it would bring back a past
 * state.
 */
async function call(path, body, patience = PATIENCE) {
  const number = ++sent;
  const options = { signal: AbortSignal.timeout(patience) };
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

/** Give a file to the server: its name there, or the refusal. */
async function upload(file) {
  try {
    const response = await fetch(`/api/attachments?name=${encodeURIComponent(file.name)}`, {
      method: "POST",
      body: file,
      headers: { "Content-Type": "application/octet-stream" },
      signal: AbortSignal.timeout(PATIENCE_WITH_FILES),
    });
    const { name, error } = await response.json();
    if (response.ok) return { name };
    return { code: error === "attachment_type" ? "attachment_damaged" : error };
  } catch {
    return { code: "attachment_failed" }; // the server is silent, or the file is no longer on the disk
  }
}

/** Do one action of the person. Return the refusal, or null. */
const act = (path, body) => during(() => call(path, body));

/** Wait for an action with no update beside it, and no other action; what it returns. */
async function during(action) {
  const focused = document.activeElement; // the button just used is disabled meanwhile
  sending = true;
  drawControls();
  drawRefusal(null);
  try {
    return await action();
  } finally {
    sending = false;
    drawControls();
    // Given back from the thread, or from the message box the button is in, when the button stays.
    const now = document.activeElement;
    if ((now === thread || now.contains(focused)) && holds(focused)) focused.focus({ preventScroll: true });
  }
}

/** Send a request: the text and the files of the box, or an example, which leaves the box alone.
 *
 * The files go to the server only now, one after the other, and the request names them.
 */
async function send(text, { fromBox }) {
  if (!online || working || sending) return;
  if (!text.trim()) {
    if (fromBox && chosen.length > 0) drawRefusal("attachment_alone");
    return;
  }
  const files = fromBox ? [...chosen] : []; // those of now: a dialog still open may add others
  const request = { conversation, text, keep: keep.checked, attachments: [] };
  let refused = "";
  const code = await during(async () => {
    for (const file of files) {
      const { name, code } = await upload(file);
      if (code) {
        refused = file.name;
        return code;
      }
      request.attachments.push(name);
    }
    return call("/api/requests", request, files.length > 0 ? PATIENCE_WITH_FILES : PATIENCE);
  });
  if (code === null) {
    if (files.length > 0) {
      chosen = chosen.filter((file) => !files.includes(file));
      keepingFocus(drawChosen);
    }
    if (fromBox && draft.value.startsWith(text)) {
      draft.setRangeText("", 0, text.length, "preserve"); // what was added meanwhile stays
    }
    keep.checked = false;
    scrollToEnd();
  } else {
    drawRefusal(code, refused);
    updateNow();
  }
}

/** Answer the question `number`; when the answer is refused, the outcome of the state tells what came of it.
 *
 * The state of another Conversation does not hold the question: then a notice tells it.
 */
async function decide(number, approve) {
  if (!canDecide()) return;
  const code = await act("/api/decisions", { conversation, number, approve });
  if (code === null) return;
  if (code === "closed") drawRefusal("decide-closed");
  updateNow();
}

/** Leave the Conversation `id` for the saved one, or for a new one; the text being written stays. */
async function restart(id, saved) {
  if (!online || sending) return;
  const code = await act("/api/conversation", { conversation: id, saved });
  if (code === null) {
    announce(saved === null ? byId("empty").querySelector("p").textContent : byId("title").textContent);
  } else {
    const own = { closed: "restart-closed", [SILENT]: "restart-silent" };
    drawRefusal(own[code] ?? code);
    updateNow();
  }
}

/** Go on in the Mode `key`: told to a screen reader, and the focus goes to the card now in use. */
async function changeMode(key) {
  if (!online || working || sending) return;
  const code = await act("/api/mode", { conversation, mode: key });
  if (code === null) {
    announce(`${byId("settings").dataset.changed} ${byId("mode-chip").querySelector(".name").textContent}`);
    if (currentView() === "impostazioni") modeCard(key)?.focus();
  } else {
    const own = ["busy", "closed", "unsaved", "mode", "memory", SILENT];
    drawRefusal(`mode-${own.includes(code) ? code : "other"}`);
    // It is at the top of the view, and the button pressed may be far below.
    byId("settings").querySelector("[data-refusal]:not([hidden])")?.scrollIntoView({ block: "nearest" });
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

draft.addEventListener("input", () => {
  drawRefusal(null);
  drawHold();
});

attach.addEventListener("click", () => picker.click());
picker.addEventListener("change", () => {
  choose([...picker.files]);
  picker.value = ""; // so that a file removed can be chosen again
});

thread.addEventListener("click", (event) => {
  const button = event.target.closest(".decide button");
  if (button) decide(Number(button.dataset.number), button.dataset.approve === "true");
});

document.querySelector(".examples").addEventListener("click", (event) => {
  const example = event.target.closest("button");
  if (example) send(example.textContent, { fromBox: false });
});

modeList.addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (button) changeMode(button.dataset.mode);
});

for (const view of views) {
  view.addEventListener("click", (event) => {
    const thing = event.target.closest("button.thing");
    if (thing) goTo(Number(thing.dataset.exchange));
  });
}

/** Leave the open Conversation, asking first when an answer, or the work for one, would be lost. */
function leave(saved) {
  leaving = conversation; // if another page starts a new one meanwhile, that one is not lost
  wanted = saved;
  if (working || unsaved) {
    drawLeaving();
    dialog.showModal();
  } else {
    showView("");
    restart(leaving, wanted);
  }
}

restartButton.addEventListener("click", () => {
  if (drawn.length === 0) return showView(""); // it is new already
  leave(null);
});
savedList.addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (button) leave(button.dataset.saved);
});
// The browser gives the focus back to the button that opened the dialog, unless it is disabled.
dialog.addEventListener("close", () => {
  holdAnswers();
  const focused = document.activeElement;
  if (focused === document.body || !holds(focused)) region().focus({ preventScroll: true });
});
cancelButton.addEventListener("click", () => dialog.close());
confirmButton.addEventListener("click", () => {
  dialog.close();
  showView("");
  restart(leaving, wanted);
});

const look = () => {
  if (currentView() !== "") return; // hidden, it has no height
  place = thread.scrollTop;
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

openShell({
  onShow(name) {
    if (name !== "") return;
    if (atEnd) scrollToEnd();
    else thread.scrollTop = place;
  },
  onUncover: holdAnswers,
});

follow();
