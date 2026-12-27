"use client";

import { useEffect, useState } from "react";
import { nextTheme, THEME_KEY } from "./theme";
import ui from "./ui.module.css";

export default function ThemeButton() {
  const [theme, setTheme] = useState(null);
  useEffect(() => {
    const root = document.documentElement;
    const read = () => setTheme(root.dataset.theme || "light");
    read();
    const watch = new MutationObserver(read); // the device can change it too
    watch.observe(root, { attributes: true, attributeFilter: ["data-theme"] });
    return () => watch.disconnect();
  }, []);
  function change() {
    const next = nextTheme(theme);
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem(THEME_KEY, next); } catch { /* the choice lasts until the page is closed */ }
  }
  return <button type="button" className={ui.textButton} onClick={change} disabled={!theme}>{theme === "dark" ? "밝은 화면" : "어두운 화면"}</button>;
}
