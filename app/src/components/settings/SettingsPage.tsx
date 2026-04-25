// Settings page. Reads + writes the persisted settings file via the
// Tauri commands `get_settings` / `update_settings`.
//
// Saved values take effect on the next `engine_initialize` (i.e.
// app restart). We surface that explicitly via a "Restart engine to
// apply" notice once the user has unsaved changes.

import { useEffect, useState } from "react";
import { AppSettings, getSettings, updateSettings } from "../../lib/tauri";

type LoadState =
  | { kind: "loading" }
  | { kind: "loaded"; saved: AppSettings; draft: AppSettings }
  | { kind: "error"; message: string };

export function SettingsPage() {
  const [state, setState] = useState<LoadState>({ kind: "loading" });
  const [saving, setSaving] = useState(false);
  const [savedAt, setSavedAt] = useState<number | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);

  // Initial load.
  useEffect(() => {
    let alive = true;
    getSettings()
      .then((s) => {
        if (!alive) return;
        setState({ kind: "loaded", saved: s, draft: s });
      })
      .catch((e: unknown) => {
        if (!alive) return;
        setState({ kind: "error", message: String(e) });
      });
    return () => {
      alive = false;
    };
  }, []);

  if (state.kind === "loading") {
    return (
      <ScrollSheet>
        <h2 className="m-0 mb-1 text-[22px] font-semibold">Settings</h2>
        <p className="m-0 text-[var(--color-text-secondary)] text-sm">
          Loading…
        </p>
      </ScrollSheet>
    );
  }

  if (state.kind === "error") {
    return (
      <ScrollSheet>
        <h2 className="m-0 mb-1 text-[22px] font-semibold">Settings</h2>
        <p className="m-0 text-[var(--color-danger)] text-sm">
          Failed to load settings: {state.message}
        </p>
      </ScrollSheet>
    );
  }

  const dirty =
    state.draft.greeting !== state.saved.greeting ||
    state.draft.system_prompt !== state.saved.system_prompt ||
    state.draft.filler_enabled !== state.saved.filler_enabled;

  const update = (patch: Partial<AppSettings>) => {
    setState((prev) =>
      prev.kind === "loaded"
        ? { ...prev, draft: { ...prev.draft, ...patch } }
        : prev,
    );
  };

  const save = async () => {
    if (!dirty || saving) return;
    setSaving(true);
    setSaveError(null);
    try {
      await updateSettings(state.draft);
      setState({ kind: "loaded", saved: state.draft, draft: state.draft });
      setSavedAt(Date.now());
    } catch (e) {
      console.error("save settings failed", e);
      setSaveError(String(e));
    } finally {
      setSaving(false);
    }
  };

  const reset = () => {
    if (state.kind !== "loaded") return;
    setState({ kind: "loaded", saved: state.saved, draft: state.saved });
  };

  return (
    <ScrollSheet>
      <header className="flex items-baseline justify-between mb-5">
        <div>
          <h2 className="m-0 mb-0.5 text-[22px] font-semibold">Settings</h2>
          <p className="m-0 text-[var(--color-text-secondary)] text-[13px]">
            Changes apply on the next app launch.
          </p>
        </div>
        {savedAt && !dirty && (
          <span className="text-[11px] text-[var(--color-ok)] font-medium">
            Saved
          </span>
        )}
      </header>

      <Section
        label="Greeting"
        hint="Spoken when a conversation starts. Leave empty to disable."
      >
        <TextInput
          value={state.draft.greeting}
          onChange={(v) => update({ greeting: v })}
          placeholder="Hi, how can I help you today?"
        />
      </Section>

      <Section
        label="System prompt"
        hint="Sent to the LLM at the start of every turn. Sets the persona."
      >
        <TextArea
          value={state.draft.system_prompt}
          onChange={(v) => update({ system_prompt: v })}
          rows={5}
        />
      </Section>

      <Section
        label="Filler audio"
        hint="Plays a short 'thinking' sound during slow turns so the agent doesn't feel stuck."
      >
        <Toggle
          checked={state.draft.filler_enabled}
          onChange={(v) => update({ filler_enabled: v })}
          label={state.draft.filler_enabled ? "Enabled" : "Disabled"}
        />
      </Section>

      <Section
        label="Models"
        hint="Model picker UI ships in a follow-up. For now, configure paths via VOIXTIN_* env vars before launching the app — see README."
      >
        <div className="text-[12px] text-[var(--color-text-tertiary)] font-mono">
          coming soon
        </div>
      </Section>

      <Section
        label="MCP servers"
        hint="External tool servers. Configuration UI ships in a follow-up; for now, set VOIXTIN_MCP_FILESYSTEM_ROOT to wire the filesystem server."
      >
        <div className="text-[12px] text-[var(--color-text-tertiary)] font-mono">
          coming soon
        </div>
      </Section>

      {/* Action bar pinned to the bottom of the sheet. Visible
       * when there are unsaved changes OR when the most recent
       * save failed (so the error stays on screen until next
       * action). */}
      {(dirty || saveError) && (
        <div className="sticky bottom-[-12px] -mx-9 mt-6 px-9 py-3 flex items-center justify-end gap-2 bg-[var(--color-surface-1)] border-t border-[var(--color-hairline)] backdrop-blur-[20px]">
          {saveError && (
            <span className="mr-auto text-[12px] text-[var(--color-danger)]">
              Save failed: {saveError}
            </span>
          )}
          <button
            onClick={reset}
            disabled={saving}
            className="px-3.5 py-1.5 rounded-[10px] text-[12px] font-medium text-[var(--color-text-secondary)] hover:bg-[var(--color-accent-soft)] disabled:opacity-50"
          >
            Discard
          </button>
          <button
            onClick={save}
            disabled={saving || !dirty}
            className="px-4 py-1.5 rounded-[10px] text-[12px] font-medium bg-[var(--color-accent)] text-white hover:bg-[var(--color-accent-hover)] disabled:opacity-50"
          >
            {saving ? "Saving…" : "Save"}
          </button>
        </div>
      )}
    </ScrollSheet>
  );
}

function ScrollSheet({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex-1 flex justify-center overflow-y-auto p-10">
      <div className="w-full max-w-[640px] flex flex-col gap-1 pb-10">
        {children}
      </div>
    </div>
  );
}

function Section({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <section className="mb-5">
      <div className="flex items-baseline gap-3 mb-2">
        <label className="text-[12px] uppercase tracking-[0.06em] font-semibold text-[var(--color-text-tertiary)]">
          {label}
        </label>
      </div>
      {hint && (
        <p className="m-0 mb-2.5 text-[12px] text-[var(--color-text-tertiary)] leading-snug">
          {hint}
        </p>
      )}
      {children}
    </section>
  );
}

function TextInput({
  value,
  onChange,
  placeholder,
}: {
  value: string;
  onChange: (v: string) => void;
  placeholder?: string;
}) {
  return (
    <input
      type="text"
      value={value}
      onChange={(e) => onChange(e.target.value)}
      placeholder={placeholder}
      className="w-full px-3 py-2 rounded-[8px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[13px] text-[var(--color-text-primary)] focus:border-[var(--color-accent)] focus:outline-none focus:ring-2 focus:ring-[var(--color-accent-soft)] transition-[border-color,box-shadow] duration-150"
    />
  );
}

function TextArea({
  value,
  onChange,
  rows = 4,
}: {
  value: string;
  onChange: (v: string) => void;
  rows?: number;
}) {
  return (
    <textarea
      value={value}
      onChange={(e) => onChange(e.target.value)}
      rows={rows}
      className="w-full px-3 py-2 rounded-[8px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[13px] text-[var(--color-text-primary)] focus:border-[var(--color-accent)] focus:outline-none focus:ring-2 focus:ring-[var(--color-accent-soft)] transition-[border-color,box-shadow] duration-150 resize-y leading-snug font-[inherit]"
    />
  );
}

function Toggle({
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
