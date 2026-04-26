// Two flavours of window controls.
//
//   - MacTrafficLights — the colored capsules (close/min/max) you
//     get in any macOS app. Lives in the sidebar header on macOS.
//   - WinControls      — Windows / Linux convention: three flat,
//     monochrome buttons in the top-right corner of the window with
//     red-on-hover for close.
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

/** Windows / Linux convention — flat buttons, red close on hover. */
export function WinControls() {
  const win = getCurrentWindow();
  // Wider-than-tall buttons matching Windows 11 caption-button proportions.
  // Order: minimize, maximize, close — left to right.
  const baseBtn =
    "w-11 h-9 flex items-center justify-center text-[var(--color-text-secondary)] [-webkit-app-region:no-drag] transition-colors duration-100";
  const hoverBtn =
    "hover:bg-[var(--color-accent-soft)] hover:text-[var(--color-text-primary)]";
  const closeHover =
    "hover:bg-[var(--color-danger)] hover:text-white";

  return (
    <div className="flex items-center [-webkit-app-region:no-drag]">
      <button
        className={`${baseBtn} ${hoverBtn}`}
        onClick={() => win.minimize()}
        title="Minimize"
      >
        <MinimizeIcon width={12} height={12} />
      </button>
      <button
        className={`${baseBtn} ${hoverBtn}`}
        onClick={() => win.toggleMaximize()}
        title="Maximize"
      >
        <MaximizeIcon width={12} height={12} />
      </button>
      <button
        className={`${baseBtn} ${closeHover} rounded-tr-[12px]`}
        onClick={() => win.close()}
        title="Close"
      >
        <CloseIcon width={12} height={12} />
      </button>
    </div>
  );
}
