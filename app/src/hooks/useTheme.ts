// Light/dark mode with three-way preference: "system" honours the OS,
// "light" / "dark" force the choice. Persisted to localStorage so the
// app boots in the same mode the user last picked.
//
// Applies the `dark` class to <html> so token CSS picks it up via
// `:root.dark`.

import { useCallback, useEffect, useState } from "react";

export type ThemePreference = "system" | "light" | "dark";

const STORAGE_KEY = "voixtin.theme";

function readPreference(): ThemePreference {
  const raw = localStorage.getItem(STORAGE_KEY);
  if (raw === "light" || raw === "dark" || raw === "system") return raw;
  return "system";
}

function systemPrefersDark(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-color-scheme: dark)").matches
  );
}

function effectiveDark(pref: ThemePreference): boolean {
  if (pref === "dark") return true;
  if (pref === "light") return false;
  return systemPrefersDark();
}

function applyDarkClass(dark: boolean) {
  document.documentElement.classList.toggle("dark", dark);
}

export function useTheme() {
  const [preference, setPreference] = useState<ThemePreference>(readPreference);
  const [isDark, setIsDark] = useState<boolean>(() => effectiveDark(preference));

  // Apply on mount + on preference change.
  useEffect(() => {
    const dark = effectiveDark(preference);
    setIsDark(dark);
    applyDarkClass(dark);
    localStorage.setItem(STORAGE_KEY, preference);
  }, [preference]);

  // Listen for OS changes when the user is on "system".
  useEffect(() => {
    if (preference !== "system") return;
    const mql = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => {
      const dark = mql.matches;
      setIsDark(dark);
      applyDarkClass(dark);
    };
    mql.addEventListener("change", onChange);
    return () => mql.removeEventListener("change", onChange);
  }, [preference]);

  const toggle = useCallback(() => {
    // Cycle: system → dark → light → system. Two-click toggle for the
    // common "I just want the opposite of right now" case.
    setPreference((prev) =>
      prev === "system" ? (isDark ? "light" : "dark") : prev === "dark" ? "light" : "dark",
    );
  }, [isDark]);

  return { preference, setPreference, isDark, toggle };
}
