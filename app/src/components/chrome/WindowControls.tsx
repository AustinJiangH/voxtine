// Custom window controls for non-macOS platforms. macOS uses the
// real Cocoa traffic lights placed by the runtime setup hook in
// app/src-tauri/src/main.rs (Titled styleMask + transparent
// titlebar), so no JSX is needed there.
//
// `isMac` is exported so layout files can choose which to render
// (or skip rendering entirely on macOS).
// We detect via the renderer's UA — Tauri webviews on macOS get
// the system WKWebView, which has "Macintosh" in its UA. On
// Windows it's WebView2 (Edge UA). Detection happens once at
// module load.

import { getCurrentWindow } from "@tauri-apps/api/window";
import { CloseIcon, MaximizeIcon, MinimizeIcon } from "../ui/icons";

export const isMac =
  typeof navigator !== "undefined" &&
  /macintosh|mac os x/i.test(navigator.userAgent);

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
