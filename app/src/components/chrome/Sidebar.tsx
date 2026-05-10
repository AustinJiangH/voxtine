// Codex-Desktop-style sidebar.
//
// Always-expanded layout — there's no collapse affordance. The
// sidebar sits at a fixed `--width-sidebar` (260px) for the life of
// the window. Reasoning: the user's only used the app expanded,
// the collapsed icon-only mode added ~30 lines of conditional
// rendering for ~zero use, and dropping it kept the file readable.
// If we ever ship a resize handle (Codex-style 240–520px clamp),
// add it back as a width-only state without the icon-only branch.
//
// Layout characteristics:
//   - Contiguous with the main pane (no rounded corners, no gap).
//     The hairline border-right is the only separator — drawn by
//     App.tsx, so this component has no border of its own.
//   - Header strip is 36px tall, drag-enabled so the user can move
//     the window from inside the sidebar. macOS native traffic
//     lights overlap the left ~78px of this strip; the brand mark
//     starts past that on macOS via `pl-[var(--inset-traffic-lights)]`.
//   - Tight VS-Code-style typography: 12px item labels, 32px row
//     height, 8px horizontal padding.
//   - Selection state: a subtle `--color-surface-active` fill plus
//     foreground-primary text. No accent-tint background — Codex
//     uses neutral selection (matching VS Code), reserving accent
//     blue for focus rings + links.

import voxtineIcon from "../../assets/voxtine.svg";
import { useEngineCtx } from "../../hooks/EngineProvider";
import { ENGINE_STATUS_KIND, type EngineStatus } from "../../lib/tauri";
import {
  MicIcon,
  ModelsIcon,
  MoonIcon,
  SettingsIcon,
  SunIcon,
  VoicesIcon,
} from "../ui/icons";
import { isMac } from "./WindowControls";

// History tab is intentionally NOT in this list — the page exists
// as a placeholder but doesn't do anything yet, so we hide the nav
// item until transcript persistence + listing ships. The `history`
// ViewKey is kept so the type is forward-compatible.
export type ViewKey = "talk" | "history" | "voices" | "models" | "settings";

interface Props {
  view: ViewKey;
  onChangeView: (v: ViewKey) => void;
  isDark: boolean;
  onToggleTheme: () => void;
}

const NAV: Array<{ key: ViewKey; label: string; Icon: typeof MicIcon }> = [
  { key: "talk", label: "Talk", Icon: MicIcon },
  { key: "voices", label: "Voices", Icon: VoicesIcon },
  { key: "models", label: "Models", Icon: ModelsIcon },
  { key: "settings", label: "Settings", Icon: SettingsIcon },
];

export function Sidebar({ view, onChangeView, isDark, onToggleTheme }: Props) {
  // Live status from the conversation reducer rather than the
  // one-shot bootStatus — the model picker pill reflects loading
  // progress in real time.
  const { conversation } = useEngineCtx();

  return (
    <aside
      className="flex flex-col flex-shrink-0 h-full overflow-hidden bg-[var(--color-sidebar-surface)]"
      style={{ width: "var(--width-sidebar)" }}
    >
      {/* Brand strip + drag region. 36px tall, drag-enabled so the
       * window can be moved by clicking anywhere in this row. */}
      <header
        className={`flex items-center h-9 flex-shrink-0 ${
          isMac ? "pl-[var(--inset-traffic-lights)] pr-3" : "px-3"
        }`}
        data-tauri-drag-region
      >
        <div
          className="flex items-center gap-2 pointer-events-none"
          data-tauri-drag-region
        >
          <img
            src={voxtineIcon}
            alt=""
            aria-hidden
            className="w-4 h-4 rounded-[3px]"
            draggable={false}
          />
          <span className="text-[12px] font-semibold tracking-[0.02em] text-[var(--color-fg-secondary)]">
            Voxtine
          </span>
        </div>
      </header>

      {/* Nav rows. 8px horizontal padding, 32px row height. */}
      <nav className="flex flex-col gap-0.5 px-2 pt-2 flex-1 overflow-y-auto">
        {NAV.map(({ key, label, Icon }) => {
          const active = view === key;
          return (
            <button
              key={key}
              onClick={() => onChangeView(key)}
              className={`flex items-center rounded-[6px] text-[12px] font-medium text-left whitespace-nowrap overflow-hidden transition-colors duration-150 h-8 gap-3 px-2.5 ${
                active
                  ? "bg-[var(--color-surface-active)] text-[var(--color-fg)]"
                  : "text-[var(--color-fg-secondary)] hover:bg-[var(--color-surface-hover)] hover:text-[var(--color-fg)]"
              }`}
            >
              <Icon />
              <span>{label}</span>
            </button>
          );
        })}
      </nav>

      {/* Footer: engine status + theme toggle. Top hairline keeps
       * the footer feeling distinct from the scrollable nav. ARIA:
       * dot encodes critical state by colour; we also surface the
       * textual status inline so screen readers + colour-blind
       * users get the same signal. role="status" = polite live
       * region. */}
      <div className="border-t border-[var(--color-border)] p-2 flex flex-col gap-1">
        <div
          className="px-2 py-1.5 flex items-center gap-2 text-[11px] text-[var(--color-fg-tertiary)]"
          role="status"
          aria-label={`Engine status: ${summarizeStatus(conversation.status)}`}
          title={`Engine status: ${summarizeStatus(conversation.status)}`}
        >
          <StatusDot status={conversation.status} />
          <span className="overflow-hidden text-ellipsis whitespace-nowrap">
            {summarizeStatus(conversation.status)}
          </span>
        </div>

        <button
          onClick={onToggleTheme}
          title={isDark ? "Light mode" : "Dark mode"}
          className="flex items-center gap-3 px-2.5 rounded-[6px] text-[11px] font-medium whitespace-nowrap overflow-hidden text-[var(--color-fg-tertiary)] hover:bg-[var(--color-surface-hover)] hover:text-[var(--color-fg-secondary)] transition-colors duration-150 h-7"
        >
          {isDark ? <SunIcon /> : <MoonIcon />}
          <span>{isDark ? "Light" : "Dark"}</span>
        </button>
      </div>
    </aside>
  );
}

function summarizeStatus(status: EngineStatus) {
  switch (status.kind) {
    case ENGINE_STATUS_KIND.Uninitialized:
      return "Not loaded";
    case ENGINE_STATUS_KIND.Loading:
      return `Loading… ${status.pct}%`;
    case ENGINE_STATUS_KIND.Ready:
      return "Ready";
    case ENGINE_STATUS_KIND.Active:
      return "In conversation";
    case ENGINE_STATUS_KIND.Error:
      return "Error";
  }
}

function StatusDot({ status }: { status: EngineStatus }) {
  const color = (() => {
    switch (status.kind) {
      case ENGINE_STATUS_KIND.Ready:
        return "var(--color-ok)";
      case ENGINE_STATUS_KIND.Active:
        return "var(--color-accent)";
      case ENGINE_STATUS_KIND.Loading:
        return "var(--color-warn)";
      case ENGINE_STATUS_KIND.Error:
        return "var(--color-danger)";
      default:
        return "var(--color-fg-tertiary)";
    }
  })();
  return (
    <span
      className="w-1.5 h-1.5 rounded-full flex-shrink-0"
      style={{ backgroundColor: color }}
    />
  );
}
