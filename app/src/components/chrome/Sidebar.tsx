// Sidebar: collapsible left rail. Top: page navigation. Bottom:
// quick model config + theme toggle.
//
// Two widths:
//   - expanded: 220px, shows labels + the model picker widget
//   - collapsed: 60px, icon-only
//
// Adaptive default: collapsed below 820px window width (per
// `useSidebar`). User can override via the chevron toggle at the
// bottom of the rail.

import { useEngine } from "../../hooks/useEngine";
import {
  ChevronLeftIcon,
  ChevronRightIcon,
  ChevronUpDownIcon,
  HistoryIcon,
  MicIcon,
  MoonIcon,
  SettingsIcon,
  SunIcon,
  WrenchIcon,
} from "./icons";
import "./Sidebar.css";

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

  return (
    <aside
      className={`sidebar glass-1 ${collapsed ? "collapsed" : "expanded"}`}
      data-collapsed={collapsed || undefined}
    >
      <nav className="sidebar__nav">
        {NAV.map(({ key, label, Icon }) => {
          const active = view === key;
          return (
            <button
              key={key}
              className={`sidebar__navitem ${active ? "active" : ""}`}
              onClick={() => onChangeView(key)}
              title={collapsed ? label : undefined}
            >
              <Icon />
              {!collapsed && <span className="sidebar__label">{label}</span>}
            </button>
          );
        })}
      </nav>

      <div className="sidebar__footer">
        {!collapsed && (
          <div className="sidebar__model">
            <div className="sidebar__model-label">
              <WrenchIcon />
              <span>Model</span>
            </div>
            <button
              className="sidebar__model-pick"
              onClick={() => onChangeView("settings")}
              title="Configure models"
            >
              <span className="sidebar__model-name">
                {summarizeStatus(bootStatus)}
              </span>
              <ChevronUpDownIcon />
            </button>
          </div>
        )}

        <div className="sidebar__utils">
          <button
            className="sidebar__util"
            onClick={onToggleTheme}
            title={isDark ? "Light mode" : "Dark mode"}
          >
            {isDark ? <SunIcon /> : <MoonIcon />}
            {!collapsed && <span>{isDark ? "Light" : "Dark"}</span>}
          </button>
          <button
            className="sidebar__util"
            onClick={onToggle}
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          >
            {collapsed ? <ChevronRightIcon /> : <ChevronLeftIcon />}
            {!collapsed && <span>Collapse</span>}
          </button>
        </div>
      </div>
    </aside>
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
