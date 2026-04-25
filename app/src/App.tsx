// Top-level layout. macOS 26-style: no separate title bar — the
// sidebar is a self-contained floating panel that owns the window
// controls. Main content area sits beside it without its own chrome
// (page components provide their own surfaces).
//
// Auto-loads models on mount: the engine kicks off `initialize` as
// soon as the app opens so the user never has to tap a "load" button.
// The Talk page's mic button is purely start/end.

import { useEffect, useRef, useState } from "react";
import { Sidebar, type ViewKey } from "./components/chrome/Sidebar";
import { HistoryPage } from "./components/history/HistoryPage";
import { SettingsPage } from "./components/settings/SettingsPage";
import { TalkPage } from "./components/talk/TalkPage";
import { useEngine } from "./hooks/useEngine";
import { useConversation } from "./hooks/useEvents";
import { useSidebar } from "./hooks/useSidebar";
import { useTheme } from "./hooks/useTheme";

export default function App() {
  const { isDark, toggle: toggleTheme } = useTheme();
  const { collapsed, toggle: toggleSidebar } = useSidebar();
  const [view, setView] = useState<ViewKey>("talk");

  // Auto-initialize on first mount. We watch the live status from the
  // event broadcast (not just the boot snapshot) so a hot-reload
  // during dev that finds an already-initialized engine doesn't
  // re-trigger the load.
  const { initialize } = useEngine();
  const { status } = useConversation();
  const initFired = useRef(false);
  useEffect(() => {
    if (initFired.current) return;
    if (status.kind !== "uninitialized") return;
    initFired.current = true;
    initialize({
      greeting: "Hi, how can I help you today?",
      fillerEnabled: true,
    }).catch((e) => {
      // Surface failure via the status stream — the Tauri command
      // already pushes EngineStatus::Error on failure, but the
      // promise rejection is also worth logging here.
      console.error("auto-initialize failed", e);
    });
  }, [status.kind, initialize]);

  return (
    <>
      <div className="window-bg" />
      <div
        className="fixed top-0 left-0 right-0 h-2 z-[100]"
        data-tauri-drag-region
      />
      <div className="flex h-screen w-screen p-3.5 gap-3.5 bg-transparent overflow-hidden">
        <Sidebar
          collapsed={collapsed}
          onToggle={toggleSidebar}
          view={view}
          onChangeView={setView}
          isDark={isDark}
          onToggleTheme={toggleTheme}
        />
        <main className="flex-1 min-w-0 flex flex-col overflow-hidden">
          {view === "talk" && <TalkPage />}
          {view === "history" && <HistoryPage />}
          {view === "settings" && <SettingsPage />}
        </main>
      </div>
    </>
  );
}
