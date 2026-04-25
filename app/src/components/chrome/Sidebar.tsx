// Floating sidebar panel — macOS 26 / Liquid Glass shape. Self-
// contained with its own traffic-light controls at the top, so the
// app has no separate title bar.

import { getCurrentWindow } from "@tauri-apps/api/window";
import { useEngine } from "../../hooks/useEngine";
import {
  ChevronLeftIcon,
  ChevronRightIcon,
  ChevronUpDownIcon,
  CloseIcon,
  HistoryIcon,
  MaximizeIcon,
  MicIcon,
  MinimizeIcon,
  MoonIcon,
  SettingsIcon,
  SunIcon,
  WrenchIcon,
} from "./icons";

export type ViewKey = "talk" | "history" | "settings";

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
  { key: "history", label: "History", Icon: HistoryIcon },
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
  const { bootStatus } = useEngine();
  const win = getCurrentWindow();

  const widthClass = collapsed ? "w-[60px]" : "w-[220px]";

  return (
    <aside
      className={`glass-1 flex flex-col flex-shrink-0 h-full rounded-[28px] overflow-hidden transition-[width] duration-[240ms] ease-[cubic-bezier(0.16,1,0.3,1)] ${widthClass}`}
    >
      {/* Header: traffic lights + drag region + brand. Doubles as the
       * window-drag handle since there's no separate title bar. */}
      <header
        className={`flex items-center h-9 flex-shrink-0 border-b border-[var(--color-hairline)] ${
          collapsed ? "justify-center px-1.5" : "px-3"
        }`}
        data-tauri-drag-region
      >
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
        {!collapsed && (
          <span
            className="flex-1 text-right text-[12px] font-semibold uppercase tracking-[0.04em] text-[var(--color-text-tertiary)] pointer-events-none"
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
              className={`flex items-center gap-3 rounded-[14px] text-[13px] font-medium text-left whitespace-nowrap overflow-hidden transition-colors duration-150 ease-[cubic-bezier(0.16,1,0.3,1)] ${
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

      {/* Footer: model picker shortcut + utils */}
      <div className="border-t border-[var(--color-hairline)] p-2 flex flex-col gap-2">
        {!collapsed && (
          <div className="px-1 py-1.5">
            <div className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--color-text-tertiary)] mb-1.5 px-1">
              <WrenchIcon />
              <span>Model</span>
            </div>
            <button
              onClick={() => onChangeView("settings")}
              title="Configure models"
              className="flex items-center justify-between w-full px-2.5 py-2 rounded-[10px] border border-[var(--color-hairline)] bg-[var(--color-surface-0)] text-[var(--color-text-primary)] text-[12px] transition-colors duration-150 hover:border-[var(--color-accent)] hover:bg-[var(--color-accent-soft)]"
            >
              <span className="overflow-hidden text-ellipsis whitespace-nowrap flex-1 text-left">
                {summarizeStatus(bootStatus)}
              </span>
              <ChevronUpDownIcon />
            </button>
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
      className={`flex items-center gap-3 rounded-[14px] text-[12px] font-medium whitespace-nowrap overflow-hidden text-[var(--color-text-tertiary)] hover:bg-[var(--color-accent-soft)] hover:text-[var(--color-text-secondary)] transition-colors duration-150 ${
        collapsed ? "justify-center p-2.5" : "px-3 py-2"
      }`}
    >
      {icon}
      {!collapsed && <span>{label}</span>}
    </button>
  );
}

function summarizeStatus(status: ReturnType<typeof useEngine>["bootStatus"]) {
  switch (status.kind) {
    case "uninitialized":
      return "Not loaded";
    case "loading":
      return `Loading… ${status.pct}%`;
    case "ready":
      return "Ready (default)";
    case "active":
      return "In conversation";
    case "error":
      return "Error";
  }
}
