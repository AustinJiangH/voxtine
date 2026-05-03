// Switch-style toggle. Used by the SettingsPage form rows and the
// McpServersEditor. Button-styled so the click target spans the
// label too.

export function Toggle({
  checked,
  onChange,
  label,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label?: string;
}) {
  return (
    <button
      onClick={() => onChange(!checked)}
      type="button"
      className="flex items-center gap-3"
    >
      <span
        className={`w-9 h-5 rounded-full relative transition-colors duration-200 ${
          checked
            ? "bg-[var(--color-accent)]"
            : "bg-[var(--color-text-tertiary)]"
        }`}
      >
        <span
          className={`absolute top-[2px] left-[2px] w-4 h-4 rounded-full bg-white shadow-[0_1px_2px_rgba(0,0,0,0.2)] transition-transform duration-200 ${
            checked ? "translate-x-4" : "translate-x-0"
          }`}
        />
      </span>
      {label && (
        <span className="text-[13px] text-[var(--color-text-secondary)]">
          {label}
        </span>
      )}
    </button>
  );
}
