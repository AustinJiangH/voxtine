// Two flavours of window controls. Both rendered into the 36px
// draggable strip at the top of the window in App.tsx — Codex
// Desktop's pattern. We don't use Tauri's native chrome
// (`decorations: true`) because the per-platform handling there is
// inconsistent and we want a unified custom strip across OSes.
//
//   - MacTrafficLights — the colored capsules (close/min/max) you
//     get in any macOS app. Positioned at the top-left of the
//     window strip with 16px-from-edge inset (matches Codex's
//     `trafficLightPosition: {x:16, y:16}`).
//   - WinControls      — Windows / Linux convention: three flat,
//     36px-tall monochrome buttons in the top-right with red-on-
//     hover for close. Mirrors Codex's `titleBarOverlay` height.
//
// `isMac` is exported so layout files can choose which to render.
// We detect via the renderer's UA — Tauri webviews on macOS get
// the system WKWebView, which has "Macintosh" in its UA. On Windows
// it's WebView2 (Edge UA). Detection happens once at module load.

import { getCurrentWindow } from "@tauri-apps/api/window";
import { CloseIcon, MaximizeIcon, MinimizeIcon } from "./icons";

export const isMac =
  typeof navigator !== "undefined" &&
  /macintosh|mac os x/i.test(navigator.userAgent);

/** macOS-style traffic lights — colored capsules. */
export function MacTrafficLights() {
  const win = getCurrentWindow();
  return (
    <div className="tlight-group flex items-center gap-1.5 [-webkit-app-region:no-drag]">
      <button
        className="tlight bg-[var(--color-tlight-close)]"
        onClick={() => win.close()}
        title="Close"
      >
        <CloseIcon />
      </button>
      <button
        className="tlight bg-[var(--color-tlight-min)]"
        onClick={() => win.minimize()}
        title="Minimize"
      >
        <MinimizeIcon />
      </button>
      <button
        className="tlight bg-[var(--color-tlight-max)]"
        onClick={() => win.toggleMaximize()}
        title="Maximize"
      >
        <MaximizeIcon />
      </button>
    </div>
  );
}

/** Windows / Linux convention — flat buttons, red close on hover.
 *  46x36 button cells match Windows 11's titleBarOverlay caption
 *  button proportions. Hover background is a faint surface tint
 *  (not accent-blue) — Codex / Win11 default. The close button
 *  rounds its top-right corner to follow the window's outer
 *  radius. */
export function WinControls() {
  const win = getCurrentWindow();
  const baseBtn =
    "w-[46px] h-9 flex items-center justify-center text-[var(--color-fg-secondary)] [-webkit-app-region:no-drag] transition-colors duration-100";
  const hoverBtn =
    "hover:bg-[var(--color-surface-hover)] hover:text-[var(--color-fg)]";
  const closeHover =
    "hover:bg-[var(--color-danger)] hover:text-white";

  return (
    <div className="flex items-center [-webkit-app-region:no-drag]">
      <button
        className={`${baseBtn} ${hoverBtn}`}
        onClick={() => win.minimize()}
        title="Minimize"
      >
        <MinimizeIcon width={10} height={10} />
      </button>
      <button
        className={`${baseBtn} ${hoverBtn}`}
        onClick={() => win.toggleMaximize()}
        title="Maximize"
      >
        <MaximizeIcon width={10} height={10} />
      </button>
      <button
        className={`${baseBtn} ${closeHover} rounded-tr-[var(--radius-window)]`}
        onClick={() => win.close()}
        title="Close"
      >
        <CloseIcon width={10} height={10} />
      </button>
    </div>
  );
}
