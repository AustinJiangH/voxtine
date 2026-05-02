// Settings page. Reads + writes the persisted settings file via
// the Tauri commands `get_settings` / `update_settings`. Saved
// values take effect on the next `engine_initialize` (i.e. app
// restart). The header surfaces this explicitly.
//
// Sections:
//   * Engine — greeting, system prompt, filler audio
//   * Models — per-backend model paths (LLM / STT / TTS / VAD).
//              Picker lists files found in the platform cache dir;
//              "Default" entry falls back to env-var / built-in.
//   * MCP servers — list of stdio MCP server entries (add / remove
//                   / enable / edit command + args).

import { useEffect, useState } from "react";
import {
  AppSettings,
  CachedModel,
  ModelKind,
  ModelSettings,
  getSettings,
  listCachedModels,
  updateSettings,
} from "../../lib/tauri";

type LoadState =
  | { kind: "loading" }
  | { kind: "loaded"; saved: AppSettings; draft: AppSettings }
  | { kind: "error"; message: string };

export function SettingsPage() {
  const [state, setState] = useState<LoadState>({ kind: "loading" });
  const [saving, setSaving] = useState(false);
  const [savedAt, setSavedAt] = useState<number | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [cachedModels, setCachedModels] = useState<CachedModel[]>([]);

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
    listCachedModels()
      .then((ms) => alive && setCachedModels(ms))
      .catch(() => {
        /* missing model dir is non-fatal — picker just shows
         * "Default" only. */
      });
    return () => {
      alive = false;
    };
  }, []);

  if (state.kind === "loading") {
    return (
      <Sheet>
        <h2 className="m-0 mb-1 text-[22px] font-semibold">Settings</h2>
        <p className="m-0 text-[var(--color-text-secondary)] text-sm">
          Loading…
        </p>
      </Sheet>
    );
  }

  if (state.kind === "error") {
    return (
      <Sheet>
        <h2 className="m-0 mb-1 text-[22px] font-semibold">Settings</h2>
        <p className="m-0 text-[var(--color-danger)] text-sm">
          Failed to load settings: {state.message}
        </p>
      </Sheet>
    );
  }

  const dirty = JSON.stringify(state.draft) !== JSON.stringify(state.saved);

  const update = (patch: Partial<AppSettings>) => {
    setState((prev) =>
      prev.kind === "loaded"
        ? { ...prev, draft: { ...prev.draft, ...patch } }
        : prev,
    );
  };
  const updateEngine = (patch: Partial<AppSettings["engine"]>) =>
    update({ engine: { ...state.draft.engine, ...patch } });
  const updateModels = (patch: Partial<AppSettings["models"]>) =>
    update({ models: { ...state.draft.models, ...patch } });
  const updateMcp = (patch: Partial<AppSettings["mcp"]>) =>
    update({ mcp: { ...state.draft.mcp, ...patch } });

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
    <Sheet>
      <header className="flex items-baseline justify-between mb-5">
        <div>
          <h2 className="m-0 mb-0.5 text-[22px] font-semibold">Settings</h2>
          <p className="m-0 text-[var(--color-text-secondary)] text-[13px]">
            Changes apply on the next app launch.
          </p>
        </div>
        {savedAt && !dirty && !saveError && (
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
          value={state.draft.engine.greeting}
          onChange={(v) => updateEngine({ greeting: v })}
          placeholder="Hi, how can I help you today?"
        />
      </Section>

      <Section
        label="System prompt"
        hint="Sent to the LLM at the start of every turn. Sets the persona."
      >
        <TextArea
          value={state.draft.engine.system_prompt}
          onChange={(v) => updateEngine({ system_prompt: v })}
          rows={5}
        />
      </Section>

      <Section
        label="Filler audio"
        hint="Plays a short 'thinking' sound during slow turns."
      >
        <Toggle
          checked={state.draft.engine.filler_enabled}
          onChange={(v) => updateEngine({ filler_enabled: v })}
          label={state.draft.engine.filler_enabled ? "Enabled" : "Disabled"}
        />
      </Section>

      <Section
        label="Thinking mode"
        hint="When enabled, reasoning-capable models (Qwen3, etc.) emit a private reasoning step before their reply. Adds latency; reasoning is rendered in a separate bubble and never spoken."
      >
        <Toggle
          checked={state.draft.engine.thinking_enabled}
          onChange={(v) => updateEngine({ thinking_enabled: v })}
          label={state.draft.engine.thinking_enabled ? "Enabled" : "Disabled"}
        />
      </Section>

      <Section
        label="Models"
        hint="Empty = use the env var or built-in default. Picker lists files found in the platform cache dir (typically ~/.cache/voixtin/models)."
      >
        <ModelPickers
          models={state.draft.models}
          cached={cachedModels}
          onChange={(patch) => updateModels(patch)}
        />
      </Section>

      <Section
        label="MCP servers"
        hint="External tool servers launched via stdio. Engine connects on next launch."
      >
        <McpServersEditor
          servers={state.draft.mcp.servers}
          onChange={(servers) => updateMcp({ servers })}
        />
      </Section>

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
    </Sheet>
  );
}

// ---- Layout primitives -----------------------------------------

function Sheet({ children }: { children: React.ReactNode }) {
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

// ---- Model pickers ---------------------------------------------

function ModelPickers({
  models,
  cached,
  onChange,
}: {
  models: ModelSettings;
  cached: CachedModel[];
  onChange: (patch: Partial<ModelSettings>) => void;
}) {
  return (
    <div className="flex flex-col gap-2">
      <ModelPicker
        label="LLM"
        kind="llm"
        value={models.llm}
        cached={cached}
        onChange={(v) => onChange({ llm: v })}
      />
      <ModelPicker
        label="STT (Whisper)"
        kind="stt_whisper"
        value={models.stt}
        cached={cached}
        onChange={(v) => onChange({ stt: v })}
      />
      <ModelPicker
        label="TTS (Kokoro)"
        kind="tts_kokoro"
        value={models.tts_kokoro}
        cached={cached}
        onChange={(v) => onChange({ tts_kokoro: v })}
      />
      <ModelPicker
        label="TTS (Piper)"
        kind="tts_piper"
        value={models.tts_piper}
        cached={cached}
        onChange={(v) => onChange({ tts_piper: v })}
      />
      <ModelPicker
        label="VAD (Silero)"
        kind="vad"
        value={models.vad}
        cached={cached}
        onChange={(v) => onChange({ vad: v })}
      />
    </div>
  );
}

function ModelPicker({
  label,
  kind,
  value,
  cached,
  onChange,
}: {
  label: string;
  kind: ModelKind;
  value: string;
  cached: CachedModel[];
  onChange: (v: string) => void;
}) {
  const options = cached.filter((m) => m.kind === kind);
  return (
    <div className="grid grid-cols-[120px_1fr] gap-3 items-center">
      <span className="text-[12px] text-[var(--color-text-secondary)]">
        {label}
      </span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="w-full px-3 py-2 rounded-[8px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[13px] text-[var(--color-text-primary)] focus:border-[var(--color-accent)] focus:outline-none focus:ring-2 focus:ring-[var(--color-accent-soft)] transition-[border-color,box-shadow] duration-150"
      >
        <option value="">Default</option>
        {options.map((m) => (
          <option key={m.path} value={m.path}>
            {m.path} ({formatBytes(m.size_bytes)})
          </option>
        ))}
        {/* Allow keeping a custom value that isn't in the cached
         * list (e.g. user typed a path manually in the TOML or the
         * model was deleted from the cache after selection). */}
        {value &&
          !options.some((m) => m.path === value) && (
            <option value={value}>{value} (custom)</option>
          )}
      </select>
    </div>
  );
}

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 * 1024 * 1024) return `${(n / 1024 / 1024).toFixed(1)} MB`;
  return `${(n / 1024 / 1024 / 1024).toFixed(2)} GB`;
}

// ---- MCP servers editor ----------------------------------------

function McpServersEditor({
  servers,
  onChange,
}: {
  servers: AppSettings["mcp"]["servers"];
  onChange: (servers: AppSettings["mcp"]["servers"]) => void;
}) {
  const addServer = () => {
    onChange([
      ...servers,
      {
        name: `server-${servers.length + 1}`,
        command: "npx",
        args: [],
        env: {},
        working_dir: null,
        enabled: true,
      },
    ]);
  };
  const updateAt = (
    i: number,
    patch: Partial<AppSettings["mcp"]["servers"][number]>,
  ) => {
    onChange(servers.map((s, idx) => (idx === i ? { ...s, ...patch } : s)));
  };
  const removeAt = (i: number) => {
    onChange(servers.filter((_, idx) => idx !== i));
  };

  return (
    <div className="flex flex-col gap-3">
      {servers.length === 0 && (
        <div className="text-[12px] text-[var(--color-text-tertiary)] italic">
          No MCP servers configured.
        </div>
      )}
      {servers.map((s, i) => (
        <div
          key={i}
          className="p-3 rounded-[10px] border border-[var(--color-hairline)] bg-[var(--color-surface-0)] flex flex-col gap-2.5"
        >
          <div className="flex items-center gap-2">
            <input
              type="text"
              value={s.name}
              onChange={(e) => updateAt(i, { name: e.target.value })}
              placeholder="server name"
              className="flex-1 px-2 py-1 rounded-[6px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[13px] font-medium"
            />
            <Toggle
              checked={s.enabled}
              onChange={(v) => updateAt(i, { enabled: v })}
            />
            <button
              onClick={() => removeAt(i)}
              title="Remove server"
              className="px-2 py-1 rounded-[6px] text-[12px] text-[var(--color-text-tertiary)] hover:text-[var(--color-danger)] hover:bg-[rgba(255,59,48,0.1)]"
            >
              Remove
            </button>
          </div>
          <McpFieldRow label="Command">
            <input
              type="text"
              value={s.command}
              onChange={(e) => updateAt(i, { command: e.target.value })}
              placeholder="npx"
              className="w-full px-2 py-1.5 rounded-[6px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[12px] font-mono"
            />
          </McpFieldRow>
          <McpFieldRow
            label="Args"
            hint="One argument per line. Paths with spaces stay intact."
          >
            <textarea
              value={s.args.join("\n")}
              onChange={(e) =>
                updateAt(i, {
                  args: e.target.value
                    .split("\n")
                    .map((a) => a.trim())
                    .filter((a) => a.length > 0),
                })
              }
              placeholder={
                "-y\n@modelcontextprotocol/server-filesystem\n/some/path with spaces"
              }
              rows={Math.max(3, s.args.length + 1)}
              className="w-full px-2 py-1.5 rounded-[6px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[12px] font-mono leading-snug resize-y"
            />
          </McpFieldRow>
          <McpFieldRow
            label="Env"
            hint="One KEY=VALUE per line. Used for API keys (GITHUB_TOKEN, etc.)."
          >
            <textarea
              value={Object.entries(s.env || {})
                .map(([k, v]) => `${k}=${v}`)
                .join("\n")}
              onChange={(e) =>
                updateAt(i, { env: parseEnvLines(e.target.value) })
              }
              placeholder="GITHUB_TOKEN=ghp_…"
              rows={2}
              className="w-full px-2 py-1.5 rounded-[6px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[12px] font-mono leading-snug resize-y"
            />
          </McpFieldRow>
          <McpFieldRow label="Cwd" hint="Override working directory. Empty = inherit.">
            <input
              type="text"
              value={s.working_dir ?? ""}
              onChange={(e) =>
                updateAt(i, {
                  working_dir:
                    e.target.value.trim() === "" ? null : e.target.value,
                })
              }
              placeholder=""
              className="w-full px-2 py-1.5 rounded-[6px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[12px] font-mono"
            />
          </McpFieldRow>
        </div>
      ))}
      <button
        onClick={addServer}
        className="self-start px-3 py-1.5 rounded-[8px] text-[12px] font-medium border border-[var(--color-hairline)] hover:border-[var(--color-accent)] hover:bg-[var(--color-accent-soft)] hover:text-[var(--color-accent)]"
      >
        + Add server
      </button>
    </div>
  );
}

function McpFieldRow({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="grid grid-cols-[80px_1fr] gap-2 items-start">
      <div className="pt-1.5">
        <div className="text-[11px] text-[var(--color-text-tertiary)] uppercase tracking-wide font-medium">
          {label}
        </div>
        {hint && (
          <div className="text-[10px] text-[var(--color-text-tertiary)] mt-0.5 leading-tight">
            {hint}
          </div>
        )}
      </div>
      {children}
    </div>
  );
}

function parseEnvLines(s: string): Record<string, string> {
  // Each line is `KEY=VALUE`. Empty lines and lines without `=`
  // are skipped (so partial typing doesn't blow up the editor).
  const out: Record<string, string> = {};
  for (const line of s.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const eq = trimmed.indexOf("=");
    if (eq < 0) continue;
    const key = trimmed.slice(0, eq).trim();
    const value = trimmed.slice(eq + 1);
    if (key) out[key] = value;
  }
  return out;
}

// ---- Form primitives -------------------------------------------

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
