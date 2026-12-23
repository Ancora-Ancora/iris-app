// Runs before the body is drawn, so that the page never shows the wrong theme or a menu that then goes away.
// What the browser keeps for the page is read and written here only, and none of it is of a Conversation.
(() => {
  const root = document.documentElement;
  const system = matchMedia("(prefers-color-scheme: dark)");
  const themes = ["system", "light", "dark"]; // in the order `Tema` goes through them

  /** What was kept under the name, or null: also when the browser keeps nothing. */
  const kept = (name) => {
    try {
      return localStorage.getItem(`iris-${name}`);
    } catch {
      return null;
    }
  };
  const keep = (name, value) => {
    try {
      localStorage.setItem(`iris-${name}`, value);
    } catch {
      // the choice lasts as long as the page
    }
  };

  let theme = themes.includes(kept("theme")) ? kept("theme") : themes[0];
  const paint = () => {
    root.dataset.theme = theme === "system" ? (system.matches ? "dark" : "light") : theme;
  };
  system.addEventListener("change", paint);
  paint();
  root.classList.toggle("menu-closed", kept("menu") === "closed"); // for a wide screen

  globalThis.look = {
    theme: () => theme,
    nextTheme() {
      theme = themes[(themes.indexOf(theme) + 1) % themes.length];
      keep("theme", theme);
      paint();
    },
    keepMenu(open) {
      keep("menu", open ? "open" : "closed");
    },
  };
})();
