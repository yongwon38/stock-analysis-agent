// Light or dark. Without a choice the device decides; a choice is kept in this browser only.
export const THEME_KEY = "theme";

export const nextTheme = (now) => (now === "dark" ? "light" : "dark");

/** Runs in <head> before the first paint, so a dark screen never flashes white. Plain text because it is put into the page as is. */
export const THEME_SCRIPT = `(function () {
  var q = window.matchMedia("(prefers-color-scheme: dark)");
  function saved() { try { return localStorage.getItem("${THEME_KEY}"); } catch (e) { return null; } }
  function apply() {
    var s = saved();
    document.documentElement.dataset.theme = s === "dark" || s === "light" ? s : q.matches ? "dark" : "light";
  }
  apply();
  q.addEventListener("change", apply);
})();`;
