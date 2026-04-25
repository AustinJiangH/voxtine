// Sidebar collapsed/expanded state. Adaptive: auto-collapses below
// `breakpoint` so the conversation log doesn't get squeezed on a
// narrow window, but the user can override either way.
//
// Persisted to localStorage so the user's manual choice survives
// across sessions.

import { useCallback, useEffect, useState } from "react";

const STORAGE_KEY = "voixtin.sidebar";
const DEFAULT_BREAKPOINT = 820;

type Mode = "expanded" | "collapsed" | "auto";

function readMode(): Mode {
  const raw = localStorage.getItem(STORAGE_KEY);
  if (raw === "expanded" || raw === "collapsed" || raw === "auto") return raw;
  return "auto";
}

export function useSidebar(breakpoint = DEFAULT_BREAKPOINT) {
  const [mode, setMode] = useState<Mode>(readMode);
  const [windowWidth, setWindowWidth] = useState(() =>
    typeof window === "undefined" ? 1080 : window.innerWidth,
  );

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, mode);
  }, [mode]);

  useEffect(() => {
    const onResize = () => setWindowWidth(window.innerWidth);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const collapsed =
    mode === "collapsed" ||
    (mode === "auto" && windowWidth < breakpoint);

  const toggle = useCallback(() => {
    // User-initiated toggle leaves "auto" behind — they made a choice.
    setMode((current) => {
      const currentlyCollapsed =
        current === "collapsed" ||
        (current === "auto" && windowWidth < breakpoint);
      return currentlyCollapsed ? "expanded" : "collapsed";
    });
  }, [windowWidth, breakpoint]);

  return { collapsed, mode, setMode, toggle };
}
