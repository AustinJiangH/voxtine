// Top-level layout. Window background, title bar, sidebar, page area.
//
//   ┌─────────────────────────── window ────────────────────────────┐
//   │  TitleBar                                                     │
//   ├─────┬────────────────────────────────────────────────────────┤
//   │ S   │                                                         │
//   │ I   │                                                         │
//   │ D   │                  active page                            │
//   │ E   │                                                         │
//   │     │                                                         │
//   └─────┴────────────────────────────────────────────────────────┘

import { useState } from "react";
import { Sidebar, type ViewKey } from "./components/chrome/Sidebar";
import { TitleBar } from "./components/chrome/TitleBar";
import { HistoryPage } from "./components/history/HistoryPage";
import { SettingsPage } from "./components/settings/SettingsPage";
import { TalkPage } from "./components/talk/TalkPage";
import { useSidebar } from "./hooks/useSidebar";
import { useTheme } from "./hooks/useTheme";
import "./App.css";

export default function App() {
  const { isDark, toggle: toggleTheme } = useTheme();
  const { collapsed, toggle: toggleSidebar } = useSidebar();
  const [view, setView] = useState<ViewKey>("talk");

  return (
    <>
      <div className="window-bg" />
      <div className="app">
        <TitleBar />
        <div className="app__body">
          <Sidebar
            collapsed={collapsed}
            onToggle={toggleSidebar}
            view={view}
            onChangeView={setView}
            isDark={isDark}
            onToggleTheme={toggleTheme}
          />
          <main className="app__main">
            {view === "talk" && <TalkPage />}
            {view === "history" && <HistoryPage />}
            {view === "settings" && <SettingsPage />}
          </main>
        </div>
      </div>
    </>
  );
}
