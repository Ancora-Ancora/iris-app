// What stands around the views of the page: the menu, the address of each view, the title and the theme.
// It knows nothing of Conversations. The markup declares the views, `<section data-view="name" data-title="...">`,
// and the entries that lead to them, `<a href="#name" data-entry="name">`: a new one needs nothing here.

const narrow = matchMedia("(max-width:760px)"); // the width of style.css where the menu is a drawer
const root = document.documentElement;
const byId = (id) => document.getElementById(id);
const menu = byId("menu");
const page = byId("page");
const openButton = byId("open-menu");
const closeButton = byId("close-menu");
const plainLabel = openButton.getAttribute("aria-label");
const views = [...document.querySelectorAll("[data-view]")];
const entries = [...document.querySelectorAll("[data-entry]")];

let current = null; // the name of the view shown; the Conversation is ""
let onShow = () => {};
let onUncover = () => {};

const viewOf = (name) => views.find((view) => view.dataset.view === name);

/** Show the view the address names, or the Conversation. */
function show() {
  const wanted = location.hash.slice(1);
  const name = viewOf(wanted) ? wanted : "";
  if (name === current) return;
  const first = current === null;
  const focusLeaves = !first && viewOf(current).contains(document.activeElement);
  current = name;
  for (const view of views) view.hidden = view.dataset.view !== name;
  for (const entry of entries) {
    if (entry.dataset.entry === name) entry.setAttribute("aria-current", "page");
    else entry.removeAttribute("aria-current");
  }
  drawTitle();
  if (focusLeaves) viewOf(name).querySelector("[tabindex]").focus({ preventScroll: true });
  onShow(name);
  if (name === "") onUncover();
}

function drawTitle() {
  byId("title").textContent = viewOf(current).dataset.title;
}

const isOpen = () => (narrow.matches ? root.classList.contains("drawer") : !root.classList.contains("menu-closed"));

/** Open or close the menu: a drawer over the page on a narrow screen, a column kept as it was on a wide one. */
function setMenu(open) {
  const closing = isOpen() && !open;
  const focused = document.activeElement;
  const focusLeaves = menu.contains(focused) || focused === document.body; // past the last entry it is nowhere
  if (narrow.matches) {
    root.classList.toggle("drawer", open);
    page.inert = open;
  } else {
    root.classList.toggle("menu-closed", !open);
    globalThis.look.keepMenu(open);
  }
  openButton.setAttribute("aria-expanded", open);
  if (open) closeButton.focus();
  else if (focusLeaves) openButton.focus();
  if (closing) onUncover();
}

/** The drawer does not outlive the width it is made for: a rotated phone would keep the page out of reach. */
function crossWidth() {
  const drawer = root.classList.contains("drawer");
  root.classList.remove("drawer");
  page.inert = false;
  openButton.setAttribute("aria-expanded", isOpen());
  if (drawer) onUncover();
}

function drawTheme() {
  const name = byId("theme-name");
  name.textContent = name.dataset[globalThis.look.theme()];
}

/** Start the shell, once. `onShow(name)` is called after a view is shown, the first one included; `onUncover()`
 * after something that covered the Conversation has gone: the drawer, or another view.
 */
export function openShell(calls) {
  ({ onShow, onUncover } = calls);
  addEventListener("popstate", show);
  addEventListener("hashchange", show);
  openButton.addEventListener("click", () => setMenu(true));
  closeButton.addEventListener("click", () => setMenu(false));
  byId("shade").addEventListener("click", () => setMenu(false));
  narrow.addEventListener("change", crossWidth);
  menu.addEventListener("click", (event) => {
    const leads = event.target.closest("a, [data-closes]");
    if (leads && narrow.matches) setMenu(false);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && narrow.matches && isOpen()) setMenu(false);
  });
  byId("theme").addEventListener("click", () => {
    globalThis.look.nextTheme();
    drawTheme();
  });
  openButton.setAttribute("aria-expanded", isOpen());
  drawTheme();
  show();
}

/** The name of the view shown; the Conversation is "". */
export const currentView = () => current;

/** Show a view at once, with an entry of its own in the browser's history. */
export function showView(name) {
  if (name === current) return;
  history.pushState(null, "", name === "" ? location.pathname : `#${name}`);
  show();
}

/** Change the title of a view. */
export function nameView(name, title) {
  viewOf(name).dataset.title = title;
  if (name === current) drawTitle();
}

/** Mark the button of the menu, for something in there that waits. */
export function markMenu(marked) {
  openButton.classList.toggle("marked", marked);
  openButton.setAttribute("aria-label", marked ? openButton.dataset.markedLabel : plainLabel);
}
