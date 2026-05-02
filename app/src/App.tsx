// Top-level layout. macOS 26-style: no separate title bar — the
// sidebar is a self-contained floating panel that owns the window
// controls. Main content area sits beside it without its own chrome
// (page components provide their own surfaces).
//
// Auto-loads models on mount: the engine kicks off `initialize` as
// soon as the app opens so the user never has to tap a "load" button.
// The Talk page's mic button is purely start/end.
//
// `<EngineProvider>` wraps everything so the engine + conversation
// state lives once for the whole app — sidebar (model status pill),
// TalkPage (mic + transcript), Settings (engine status hint) all
// read from the same listener instance.

import { useEffect, useRef, useState } from "react";
import { Sidebar, type ViewKey } from "./components/chrome/Sidebar";
import { isMac, WinControls } from "./components/chrome/WindowControls";
import { HistoryPage } from "./components/history/HistoryPage";
import { ModelDownloadPage } from "./components/models/ModelDownloadPage";
import { SettingsPage } from "./components/settings/SettingsPage";
import { TalkPage } from "./components/talk/TalkPage";
import { VoicesPage } from "./components/voices/VoicesPage";
import { AutoInit } from "./hooks/AutoInit";
import { EngineProvider, useEngineCtx } from "./hooks/EngineProvider";
import { useSidebar } from "./hooks/useSidebar";
import { useTheme } from "./hooks/useTheme";

export default function App() {
  return (
    <EngineProvider>
      <AutoInit />
      <Shell />
    </EngineProvider>
  );
}

function Shell() {
  const { isDark, toggle: toggleTheme } = useTheme();
  const { collapsed, toggle: toggleSidebar } = useSidebar();
  const { modelGate } = useEngineCtx();
  const [view, setView] = useState<ViewKey>("talk");

  // First-load redirect: the canonical view is Talk, but if required
  // models aren't on disk yet there's nothing to talk to. Drop the
  // user on the Models page so they can download what's missing.
  // One-shot — fires once after the gate's first probe lands.
  // Subsequent navigation is user-driven (sidebar). If they manually
  // navigate back to Talk while models are still missing, the
  // dialog inside TalkPage handles that case.
  const redirectedRef = useRef(false);
  useEffect(() => {
    if (redirectedRef.current) return;
    if (!modelGate.ready) return;
    redirectedRef.current = true;
    if (!modelGate.requiredAllPresent) {
      setView("models");
    }
  }, [modelGate.ready, modelGate.requiredAllPresent]);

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
        <main className="glass-1 flex-1 min-w-0 flex flex-col overflow-hidden rounded-[12px] relative">
          {view === "talk" && <TalkPage onGoToModels={() => setView("models")} />}
          {view === "history" && <HistoryPage />}
          {view === "voices" && <VoicesPage />}
          {view === "models" && <ModelDownloadPage />}
          {view === "settings" && <SettingsPage />}
        </main>
      </div>
    </>
  );
}
