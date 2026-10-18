/* Theme choice, applied before the first paint.

   Loaded in <head> so a page never flashes the wrong colours, and kept separate
   from app.js because the login and kiosk pages need it too. */
const THEME_KEY = "aums-theme";

function storedTheme() {
  try { return localStorage.getItem(THEME_KEY); } catch { return null; }
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
}

function toggleTheme() {
  const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
  try { localStorage.setItem(THEME_KEY, next); } catch { /* private mode: the toggle still works for this visit */ }
  applyTheme(next);
  document.dispatchEvent(new CustomEvent("theme-change", { detail: next }));
}

applyTheme(storedTheme() || (window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark"));
