// Codex-Desktop-style sidebar.
//
// Differences vs. the prior macOS 26 floating-glass design:
//   - Contiguous with the main pane (no rounded corners, no gap).
//     The hairline border-right is the only separator — that's
//     drawn by App.tsx, so this component has no border of its own.
//   - 260px expanded / 56px collapsed. Codex defaults to ~300px
//     resizable; we don't ship resize so a static default works.
//   - Tight VS-Code-style typography: 12px (text-sm) item labels,
//     32px row height, 8px padding.
//   - Top header strip is 36px tall, drag-enabled so the user can
//     move the window from inside the sidebar (matches the top
//     window strip height; on macOS the traffic lights live in the
//     window-level strip in App.tsx, not here).
//   - Selection state: a subtle `--color-surface-active` fill plus
//     foreground-primary text. No accent-tint background — Codex
//     uses neutral selection (matching VS Code), reserving accent
//     blue for focus rings + links.

import { useEngineCtx } from "../../hooks/EngineProvider";
import type { EngineStatus } from "../../lib/tauri";
import {
  ChevronLeftIcon,
  ChevronRightIcon,
  MicIcon,
  ModelsIcon,
  MoonIcon,
  SettingsIcon,
  SunIcon,
  VoicesIcon,
} from "./icons";
import { isMac } from "./WindowControls";

// History tab is intentionally NOT in this list — the page exists
// as a placeholder but doesn't do anything yet, so we hide the nav
// item until transcript persistence + listing ships. The `history`
// ViewKey is kept so the type is forward-compatible.
export type ViewKey = "talk" | "history" | "voices" | "models" | "settings";

interface Props {
  collapsed: boolean;
  onToggle: () => void;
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

export function Sidebar({
  collapsed,
  onToggle,
  view,
  onChangeView,
  isDark,
  onToggleTheme,
}: Props) {
  // Live status from the conversation reducer rather than the
  // one-shot bootStatus — the model picker pill reflects loading
  // progress in real time.
  const { conversation } = useEngineCtx();

  // Width comes from CSS tokens so theme switches / future
  // resize-to-taste don't need a code change.
  const width = collapsed
    ? "var(--width-sidebar-collapsed)"
    : "var(--width-sidebar)";

  return (
    <aside
      className="flex flex-col flex-shrink-0 h-full overflow-hidden transition-[width] duration-[200ms] ease-[cubic-bezier(0.16,1,0.3,1)]"
      style={{ width }}
    >
      {/* Brand strip + drag region. 36px tall, drag-enabled so the
       * window can be moved by clicking anywhere in this row. On
       * macOS the floating traffic lights (rendered in App.tsx)
       * overlap the left ~78px of this strip, so the brand text
       * starts past that on macOS only. */}
      <header
        className={`flex items-center h-9 flex-shrink-0 ${
          collapsed
            ? "justify-center px-2"
            : isMac
            ? "pl-[78px] pr-3"
            : "px-3"
        }`}
        data-tauri-drag-region
      >
        {!collapsed ? (
          <span
            className="text-[12px] font-semibold tracking-[0.02em] text-[var(--color-fg-secondary)] pointer-events-none"
            data-tauri-drag-region
          >
            Voxtine
          </span>
        ) : !isMac ? (
          <span
            className="w-1.5 h-1.5 rounded-full bg-[var(--color-fg-tertiary)]"
            aria-hidden
          />
        ) : null}
      </header>

      {/* Section label — only visible when expanded. Codex uses
       * uppercase 11px tracking-wide for these. */}
      {!collapsed && (
        <div className="px-4 pt-2 pb-1 text-[11px] uppercase tracking-[0.06em] text-[var(--color-fg-tertiary)] font-medium">
          Workspace
        </div>
      )}

      {/* Nav rows. 8px horizontal padding, 32px row height. */}
      <nav className="flex flex-col gap-0.5 px-2 flex-1 overflow-y-auto">
        {NAV.map(({ key, label, Icon }) => {
          const active = view === key;
          return (
            <button
              key={key}
              onClick={() => onChangeView(key)}
              title={collapsed ? label : undefined}
              className={`flex items-center rounded-[6px] text-[12px] font-medium text-left whitespace-nowrap overflow-hidden transition-colors duration-150 h-8 ${
                collapsed ? "justify-center px-0" : "gap-3 px-2.5"
              } ${
                active
                  ? "bg-[var(--color-surface-active)] text-[var(--color-fg)]"
                  : "text-[var(--color-fg-secondary)] hover:bg-[var(--color-surface-hover)] hover:text-[var(--color-fg)]"
              }`}
            >
              <Icon />
              {!collapsed && <span>{label}</span>}
            </button>
          );
        })}
      </nav>

      {/* Footer: engine status + utility row. Top hairline keeps
       * the footer feeling distinct from the scrollable nav. ARIA:
       * dot encodes critical state by colour; we also surface the
       * textual status inline so screen readers + colour-blind
       * users get the same signal. role="status" = polite live
       * region. */}
      <div className="border-t border-[var(--color-border)] p-2 flex flex-col gap-1">
        {!collapsed && (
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
        )}

        <div className="flex flex-col gap-0.5">
          <SidebarUtilButton
            collapsed={collapsed}
            onClick={onToggleTheme}
            title={isDark ? "Light mode" : "Dark mode"}
            icon={isDark ? <SunIcon /> : <MoonIcon />}
            label={isDark ? "Light" : "Dark"}
          />
          <SidebarUtilButton
            collapsed={collapsed}
            onClick={onToggle}
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            icon={collapsed ? <ChevronRightIcon /> : <ChevronLeftIcon />}
            label="Collapse"
          />
        </div>
      </div>
    </aside>
  );
}

function SidebarUtilButton({
  collapsed,
  onClick,
  title,
  icon,
  label,
}: {
  collapsed: boolean;
  onClick: () => void;
  title: string;
  icon: React.ReactNode;
  label: string;
}) {
  return (
    <button
      onClick={onClick}
      title={title}
      className={`flex items-center rounded-[6px] text-[11px] font-medium whitespace-nowrap overflow-hidden text-[var(--color-fg-tertiary)] hover:bg-[var(--color-surface-hover)] hover:text-[var(--color-fg-secondary)] transition-colors duration-150 h-7 ${
        collapsed ? "justify-center px-0" : "gap-3 px-2.5"
      }`}
    >
      {icon}
      {!collapsed && <span>{label}</span>}
    </button>
  );
}

function summarizeStatus(status: EngineStatus) {
  switch (status.kind) {
    case "uninitialized":
      return "Not loaded";
    case "loading":
      return `Loading… ${status.pct}%`;
    case "ready":
      return "Ready";
    case "active":
      return "In conversation";
    case "error":
      return "Error";
  }
}

function StatusDot({ status }: { status: EngineStatus }) {
  const color = (() => {
    switch (status.kind) {
      case "ready":
        return "var(--color-ok)";
      case "active":
        return "var(--color-accent)";
      case "loading":
        return "var(--color-warn)";
      case "error":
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
