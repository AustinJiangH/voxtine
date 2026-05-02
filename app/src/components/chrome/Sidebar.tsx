// Floating sidebar panel — macOS 26 / Liquid Glass shape. Self-
// contained with its own traffic-light controls at the top, so the
// app has no separate title bar.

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
import { isMac, MacTrafficLights } from "./WindowControls";

// History tab is intentionally NOT in this list — the page exists
// as a placeholder but doesn't do anything yet, so we hide the nav
// item until `feat/tauri-history-page` ships actual transcript
// persistence + listing. The `history` ViewKey is kept so the type
// is forward-compatible.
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
  // Use the live status from the conversation reducer rather than
  // useEngine's one-shot bootStatus — that way the model picker
  // pill reflects loading progress in real time.
  const { conversation } = useEngineCtx();

  const widthClass = collapsed ? "w-[60px]" : "w-[220px]";

  // Mac convention: window controls (traffic lights) live in the
  // sidebar header. Win/Linux: controls live top-right of the
  // window itself (rendered by App.tsx), so the sidebar header just
  // shows the brand + drag region.
  return (
    <aside
      className={`glass-1 flex flex-col flex-shrink-0 h-full rounded-[12px] overflow-hidden transition-[width] duration-[240ms] ease-[cubic-bezier(0.16,1,0.3,1)] ${widthClass}`}
    >
      <header
        className={`flex items-center h-9 flex-shrink-0 border-b border-[var(--color-hairline)] ${
          collapsed ? "justify-center px-1.5" : "px-3"
        }`}
        data-tauri-drag-region
      >
        {isMac && <MacTrafficLights />}
        {!collapsed && (
          <span
            className={`flex-1 text-[12px] font-semibold uppercase tracking-[0.04em] text-[var(--color-text-tertiary)] pointer-events-none ${
              isMac ? "text-right" : "text-left pl-1"
            }`}
            data-tauri-drag-region
          >
            Voixtin
          </span>
        )}
      </header>

      {/* Nav */}
      <nav className="flex flex-col gap-1 p-2 flex-1 overflow-y-auto">
        {NAV.map(({ key, label, Icon }) => {
          const active = view === key;
          return (
            <button
              key={key}
              onClick={() => onChangeView(key)}
              title={collapsed ? label : undefined}
              className={`flex items-center gap-3 rounded-[10px] text-[13px] font-medium text-left whitespace-nowrap overflow-hidden transition-colors duration-150 ease-[cubic-bezier(0.16,1,0.3,1)] ${
                collapsed ? "justify-center p-2.5" : "px-3 py-2"
              } ${
                active
                  ? "bg-[var(--color-accent-soft)] text-[var(--color-accent)]"
                  : "text-[var(--color-text-tertiary)] hover:bg-[var(--color-accent-soft)] hover:text-[var(--color-text-secondary)]"
              }`}
            >
              <Icon />
              {!collapsed && <span>{label}</span>}
            </button>
          );
        })}
      </nav>

      {/* Footer: engine status indicator + utils. Passive label —
       * no border / fill / pointer affordance, since it's not
       * interactive. ARIA: dot encodes critical state (red =
       * error) by colour, but we also surface the textual status
       * inline so screen readers + colour-blind users get the
       * same signal. `role="status"` = polite live region. */}
      <div className="border-t border-[var(--color-hairline)] p-2 flex flex-col gap-2">
        {!collapsed && (
          <div
            className="px-3 py-2 flex items-center gap-2 text-[11px] text-[var(--color-text-secondary)]"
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
      className={`flex items-center gap-3 rounded-[10px] text-[12px] font-medium whitespace-nowrap overflow-hidden text-[var(--color-text-tertiary)] hover:bg-[var(--color-accent-soft)] hover:text-[var(--color-text-secondary)] transition-colors duration-150 ${
        collapsed ? "justify-center p-2.5" : "px-3 py-2"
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
        return "var(--color-text-tertiary)";
    }
  })();
  return (
    <span
      className="w-1.5 h-1.5 rounded-full flex-shrink-0"
      style={{ backgroundColor: color }}
    />
  );
}
