// Custom title bar: drag region + window controls. The OS chrome is
// off (`decorations: false` in tauri.conf.json) so the visual stays
// uniform across platforms.
//
// Window controls use Tauri v2's window API. They're styled to match
// macOS traffic lights *visually* but live on the right on Windows
// (and on the left on Mac via the platform-detect hint below).

import { getCurrentWindow } from "@tauri-apps/api/window";
import { CloseIcon, MaximizeIcon, MinimizeIcon } from "./icons";
import "./TitleBar.css";

const isMac =
  typeof navigator !== "undefined" &&
  /macintosh|mac os x/i.test(navigator.userAgent);

export function TitleBar() {
  const win = getCurrentWindow();

  const buttons = (
    <div className="title-bar__controls" data-mac={isMac || undefined}>
      <button
        className="title-bar__btn close"
        onClick={() => win.close()}
        title="Close"
      >
        <CloseIcon />
      </button>
      <button
        className="title-bar__btn min"
        onClick={() => win.minimize()}
        title="Minimize"
      >
        <MinimizeIcon />
      </button>
      <button
        className="title-bar__btn max"
        onClick={() => win.toggleMaximize()}
        title="Maximize"
      >
        <MaximizeIcon />
      </button>
    </div>
  );

  return (
    <header className="title-bar glass-1">
      {/* On macOS, traffic-lights are on the left. */}
      {isMac && buttons}
      <div className="title-bar__drag" data-tauri-drag-region>
        <span className="title-bar__title" data-tauri-drag-region>
          Voixtin
        </span>
      </div>
      {!isMac && buttons}
    </header>
  );
}
