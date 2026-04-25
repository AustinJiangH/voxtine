// Top-level layout. macOS 26-style: no separate title bar — the
// sidebar is a self-contained floating panel that owns the window
// controls. Main content area sits beside it without its own chrome
// (page components provide their own surfaces).

import { useState } from "react";
import { Sidebar, type ViewKey } from "./components/chrome/Sidebar";
import { HistoryPage } from "./components/history/HistoryPage";
import { SettingsPage } from "./components/settings/SettingsPage";
import { TalkPage } from "./components/talk/TalkPage";
import { useSidebar } from "./hooks/useSidebar";
import { useTheme } from "./hooks/useTheme";

export default function App() {
  const { isDark, toggle: toggleTheme } = useTheme();
  const { collapsed, toggle: toggleSidebar } = useSidebar();
  const [view, setView] = useState<ViewKey>("talk");

  return (
    <>
      <div className="window-bg" />
      {/* Invisible drag strip across the very top — gives users a
       * full-width grab area for moving the window beyond the
       * sidebar header. */}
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
