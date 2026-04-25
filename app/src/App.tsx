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
import { isMac, WinControls } from "./components/chrome/WindowControls";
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
    // Empty config — backend merges with persisted settings.toml so
    // user-saved greeting / system prompt / filler toggle take
    // effect on app launch.
    initialize({}).catch((e) => {
      // Surface failure via the status stream — the Tauri command
      // already pushes EngineStatus::Error on failure, but the
      // promise rejection is also worth logging here.
      console.error("auto-initialize failed", e);
    });
  }, [status.kind, initialize]);

  return (
    <>
      <div className="window-bg" />

      {/* Top-of-window region. Mac: thin invisible drag strip
       * (controls live in the sidebar header). Win/Linux: a full
       * title strip with the window controls in the top-right
       * corner, per platform convention. The whole strip is a drag
       * region except the buttons themselves. */}
      {isMac ? (
        <div
          className="fixed top-0 left-0 right-0 h-2 z-[100]"
          data-tauri-drag-region
        />
      ) : (
        <div
          className="fixed top-0 left-0 right-0 h-9 z-[100] flex justify-end items-start"
          data-tauri-drag-region
        >
          <WinControls />
        </div>
      )}

      <div
        className={`flex h-screen w-screen gap-2 bg-transparent overflow-hidden ${
          isMac ? "p-2" : "p-2 pt-9"
        }`}
      >
        <Sidebar
          collapsed={collapsed}
          onToggle={toggleSidebar}
          view={view}
          onChangeView={setView}
          isDark={isDark}
          onToggleTheme={toggleTheme}
        />
        {/* Main panel matches the sidebar's floating-glass treatment
         * so the two read as siblings, not as "panel + bare canvas".
         * Page components render directly inside this panel. */}
        <main className="glass-1 flex-1 min-w-0 flex flex-col overflow-hidden rounded-[18px] relative">
          {view === "talk" && <TalkPage />}
          {view === "history" && <HistoryPage />}
          {view === "settings" && <SettingsPage />}
        </main>
      </div>
    </>
  );
}
