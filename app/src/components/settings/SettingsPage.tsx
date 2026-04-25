// Settings page — placeholder until `feat/voixtin-app-settings`.

export function SettingsPage() {
  return (
    <div className="flex-1 flex items-start justify-center p-10 overflow-y-auto">
      <div className="glass max-w-[560px] w-full p-9 rounded-[28px]">
        <h2 className="m-0 mb-2 text-[22px] font-semibold">Settings</h2>
        <p className="text-[var(--color-text-secondary)] text-sm m-0 mb-5">
          Coming soon — model picker, voice selection, MCP servers,
          system prompt editing, and accessibility toggles.
        </p>
        <ul className="m-0 p-0 list-none flex flex-col gap-2">
          {["Model", "Voice", "System prompt", "MCP servers", "Appearance"].map(
            (item) => (
              <li
                key={item}
                className="px-3.5 py-2.5 rounded-[14px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[13px] text-[var(--color-text-secondary)]"
              >
                {item}
              </li>
            ),
          )}
        </ul>
      </div>
    </div>
  );
}
