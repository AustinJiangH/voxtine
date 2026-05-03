// Top-level layout — Codex Desktop style, with native macOS chrome.
//
// Window chrome strategy:
//   - macOS: native traffic lights, supplied by Cocoa once the
//     setup hook in app/src-tauri/src/main.rs adds `Titled +
//     FullSizeContentView + Closable + Miniaturizable + Resizable`
//     to the styleMask and hides the title bar text. We don't draw
//     anything for window controls — Cocoa puts them at the
//     OS-default position (top-left, ~16px in). The sidebar header
//     reserves 78px on its left so the brand text doesn't collide.
//   - Win/Linux: custom WinControls in the top-right corner. Tauri
//     2's cross-platform chrome story is uneven, so we draw our own.
//
// Surface strategy:
//   - The `.app-surface` wrapper carries a translucent fill (~40%
//     light / ~55% dark, see index.css `--color-surface-base`). The
//     OS vibrancy material renders BEHIND that fill — visible at
//     ~50% strength. Without the fill, text contrast against an
//     arbitrary desktop blur is unreliable; with too much fill, the
//     vibrancy doesn't show. This is the balance.
//   - The `.window-bg` div is a fallback gradient — only used when
//     `prefers-reduced-transparency` is on (vibrancy disabled).
//
// Rounding: Cocoa's NSWindow auto-rounding (from the Titled mask)
// rounds the OS-level window. The contentView's CALayer is also
// rounded so the webview pixels clip to the same shape.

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

  // First-load redirect: canonical view is Talk, but if required
  // models aren't on disk yet there's nothing to talk to. Drop the
  // user on the Models page so they can download what's missing.
  // One-shot — fires once after the gate's first probe lands.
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

      {/* Win/Linux only: custom caption buttons in the top-right.
       * macOS uses the native traffic lights placed by Cocoa. */}
      {!isMac && (
        <div className="fixed top-0 right-0 z-[100] [-webkit-app-region:no-drag]">
          <WinControls />
        </div>
      )}

      {/* Sidebar + main, contiguous, sharing the translucent
       * `app-surface` fill so vibrancy is visible at ~50% strength
       * but text has consistent contrast. */}
      <div className="app-surface flex h-screen w-screen overflow-hidden">
        <Sidebar
          collapsed={collapsed}
          onToggle={toggleSidebar}
          view={view}
          onChangeView={setView}
          isDark={isDark}
          onToggleTheme={toggleTheme}
        />
        <div className="w-px bg-[var(--color-border)] flex-shrink-0" />
        <main className="flex-1 min-w-0 flex flex-col overflow-hidden relative">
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
