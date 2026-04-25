// Settings page — placeholder until `feat/voixtin-app-settings`
// (model picker, voice selection, MCP servers, system prompt). The
// shape from the visual-design doc lands there. For now: just a few
// section headings so the navigation feels real.

import "./Placeholder.css";

export function SettingsPage() {
  return (
    <div className="placeholder">
      <div className="placeholder__sheet glass">
        <h2>Settings</h2>
        <p className="placeholder__sub">
          Coming soon — model picker, voice selection, MCP servers,
          system prompt editing, and accessibility toggles.
        </p>
        <ul className="placeholder__list">
          <li>Model</li>
          <li>Voice</li>
          <li>System prompt</li>
          <li>MCP servers</li>
          <li>Appearance</li>
        </ul>
      </div>
    </div>
  );
}
