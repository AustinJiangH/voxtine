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
import { useAutoInit } from "./hooks/useAutoInit";
import { EngineProvider, useEngineCtx } from "./hooks/EngineProvider";
import { useTheme } from "./hooks/useTheme";

export default function App() {
  return (
    <EngineProvider>
      <Shell />
    </EngineProvider>
  );
}

function Shell() {
  useAutoInit();
  const { isDark, toggle: toggleTheme } = useTheme();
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

      {/* Window-wide drag strip across the full top edge. Sidebar
       * header has its own data-tauri-drag-region too; this strip
       * extends the affordance over the main pane so the user can
       * grab the window from anywhere along the top. Sits at z-50
       * — behind the WinControls (z-100) and behind native macOS
       * traffic lights (which Cocoa renders above the webview).
       * Pages reserve at least 36 px of top padding (Sheet/PageShell
       * use p-10 = 40 px); TalkPage's conversation log scrolls
       * underneath, with the top 36 px effectively reserved as
       * non-interactive drag space. */}
      <div
        className="fixed top-0 left-0 right-0 h-9 z-[50]"
        data-tauri-drag-region
      />

      {/* Win/Linux only: custom caption buttons in the top-right.
       * macOS uses the native traffic lights placed by Cocoa. */}
      {!isMac && (
        <div className="fixed top-0 right-0 z-[100] [-webkit-app-region:no-drag]">
          <WinControls />
        </div>
      )}

      {/* Sidebar + main, contiguous. Sidebar carries a heavily
       * translucent fill so the OS vibrancy material dominates that
       * column; main pane is fully opaque for readable content. The
       * 1px hairline divider between them is the only visible seam. */}
      <div className="flex h-screen w-screen overflow-hidden">
        <Sidebar
          view={view}
          onChangeView={setView}
          isDark={isDark}
          onToggleTheme={toggleTheme}
        />
        <div className="w-px bg-[var(--color-border)] flex-shrink-0" />
        <main className="flex-1 min-w-0 flex flex-col overflow-hidden relative bg-[var(--color-background)]">
          {view === "talk" && <TalkPage onGoToModels={() => setView("models")} />}
          {view === "history" && <HistoryPage />}
          {view === "voices" && <VoicesPage onGoToModels={() => setView("models")} />}
          {view === "models" && <ModelDownloadPage />}
          {view === "settings" && <SettingsPage />}
        </main>
      </div>
    </>
  );
}
