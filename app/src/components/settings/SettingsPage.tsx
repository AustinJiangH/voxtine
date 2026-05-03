// Settings page. Reads + writes the persisted settings file via
// the Tauri commands `get_settings` / `update_settings`. Saved
// values take effect on the next `engine_initialize` (i.e. app
// restart). The header surfaces this explicitly.
//
// Sections:
//   * Engine — greeting, system prompt, filler audio, thinking mode
//   * MCP servers — list of stdio MCP server entries (add / remove
//                   / enable / edit command + args).
//
// Model selection lives on its own page (`/models`); this page
// intentionally does NOT expose per-backend model paths to avoid two
// disagreeing sources of truth for "what model is active".

import { useEffect, useRef, useState } from "react";
import { AppSettings, getSettings, updateSettings } from "../../lib/tauri";
import { McpServersEditor } from "./McpServersEditor";
import { Toggle } from "./Toggle";

type LoadState =
  | { kind: "loading" }
  | { kind: "loaded"; saved: AppSettings; draft: AppSettings }
  | { kind: "error"; message: string };

type SaveStatus =
  | { kind: "idle" }
  | { kind: "pending" }
  | { kind: "saving" }
  | { kind: "saved"; at: number }
  | { kind: "error"; message: string };

// Debounce window before an edit becomes a write. Long enough that
// typing in the system_prompt textarea coalesces into one save per
// pause, short enough that toggles feel instant.
const AUTO_SAVE_DEBOUNCE_MS = 400;

export function SettingsPage() {
  const [state, setState] = useState<LoadState>({ kind: "loading" });
  const [saveStatus, setSaveStatus] = useState<SaveStatus>({ kind: "idle" });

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

  // Auto-save: every time `draft` diverges from `saved`, schedule a
  // debounced write. The latest draft always wins — if the user
  // types four characters in 100ms only the final value is sent.
  // Keep the timer in a ref so cleanup can cancel a pending save when
  // a fresh edit arrives or the component unmounts.
  const saveTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => {
    if (state.kind !== "loaded") return;
    if (deepEqual(state.draft, state.saved)) return;
    setSaveStatus({ kind: "pending" });
    if (saveTimer.current) clearTimeout(saveTimer.current);
    const draftSnapshot = state.draft;
    saveTimer.current = setTimeout(() => {
      saveTimer.current = null;
      setSaveStatus({ kind: "saving" });
      updateSettings(draftSnapshot)
        .then(() => {
          setState((prev) =>
            prev.kind === "loaded"
              ? { ...prev, saved: draftSnapshot }
              : prev,
          );
          setSaveStatus({ kind: "saved", at: Date.now() });
        })
        .catch((e: unknown) => {
          console.error("auto-save failed", e);
          setSaveStatus({ kind: "error", message: String(e) });
        });
    }, AUTO_SAVE_DEBOUNCE_MS);
    return () => {
      if (saveTimer.current) {
        clearTimeout(saveTimer.current);
        saveTimer.current = null;
      }
    };
  }, [state]);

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

  const update = (patch: Partial<AppSettings>) => {
    setState((prev) =>
      prev.kind === "loaded"
        ? { ...prev, draft: { ...prev.draft, ...patch } }
        : prev,
    );
  };
  const updateEngine = (patch: Partial<AppSettings["engine"]>) =>
    update({ engine: { ...state.draft.engine, ...patch } });
  const updateMcp = (patch: Partial<AppSettings["mcp"]>) =>
    update({ mcp: { ...state.draft.mcp, ...patch } });
  const updateAdvanced = (patch: Partial<AppSettings["advanced"]>) =>
    update({ advanced: { ...state.draft.advanced, ...patch } });

  return (
    <Sheet>
      <header className="flex items-baseline justify-between mb-5">
        <div>
          <h2 className="m-0 mb-0.5 text-[22px] font-semibold">Settings</h2>
          <p className="m-0 text-[var(--color-text-secondary)] text-[13px]">
            Changes save automatically and apply on the next app launch.
          </p>
        </div>
        <SaveIndicator status={saveStatus} />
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
          rows={12}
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
        label="MCP servers"
        hint="External tool servers launched via stdio. Engine connects on next launch."
      >
        <McpServersEditor
          servers={state.draft.mcp.servers}
          onChange={(servers) => updateMcp({ servers })}
        />
      </Section>

      <DeveloperSection
        advanced={state.draft.advanced}
        onChange={updateAdvanced}
      />
    </Sheet>
  );
}

function DeveloperSection({
  advanced,
  onChange,
}: {
  advanced: AppSettings["advanced"];
  onChange: (patch: Partial<AppSettings["advanced"]>) => void;
}) {
  // Collapsed by default — these toggles are escape hatches for
  // diagnosing audio / inference oddities, not consumer knobs.
  // Keeping them out of the main flow stops users wandering in and
  // disabling hardware acceleration without realising what they
  // gave up.
  const [open, setOpen] = useState(false);
  return (
    <section className="mb-5">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-baseline gap-2 mb-2 text-left"
      >
        <span className="text-[12px] uppercase tracking-[0.06em] font-semibold text-[var(--color-text-tertiary)]">
          Developer
        </span>
        <span className="text-[11px] text-[var(--color-text-tertiary)]">
          {open ? "▾ hide" : "▸ show"}
        </span>
      </button>
      {open && (
        <div className="flex flex-col gap-3">
          <p className="m-0 mb-1 text-[12px] text-[var(--color-text-tertiary)] leading-snug">
            Escape hatches for hardware acceleration. Leave off unless
            you're diagnosing a specific issue. Both flags only affect
            macOS; on other platforms they're no-ops.
          </p>
          <DeveloperToggleRow
            checked={advanced.disable_vpio}
            onChange={(v) => onChange({ disable_vpio: v })}
            label="Disable VPIO"
            description="Force the cpal audio backend instead of VPIO (hardware echo cancellation). Use if AVAudioEngine misbehaves on this machine."
          />
          <DeveloperToggleRow
            checked={advanced.disable_coreml}
            onChange={(v) => onChange({ disable_coreml: v })}
            label="Disable CoreML for Whisper-ONNX"
            description="Force the Whisper-ONNX encoder onto the CPU EP instead of CoreML / ANE. No effect on the GGML / whisper.cpp path."
          />
        </div>
      )}
    </section>
  );
}

function DeveloperToggleRow({
  checked,
  onChange,
  label,
  description,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
  description: string;
}) {
  // Stacked layout: toggle + label on top, description on its own
  // line below as muted subtext. Beats the prior side-by-side flex
  // row, which left the toggle's intrinsic width fighting the
  // wrapping description for horizontal space.
  return (
    <div className="rounded-[8px] border border-[var(--color-hairline)] bg-[var(--color-surface-0)] p-3 flex flex-col gap-1.5">
      <Toggle checked={checked} onChange={onChange} label={label} />
      <p className="m-0 ml-12 text-[12px] text-[var(--color-text-tertiary)] leading-snug">
        {description}
      </p>
    </div>
  );
}

function SaveIndicator({ status }: { status: SaveStatus }) {
  switch (status.kind) {
    case "idle":
      return null;
    case "pending":
    case "saving":
      return (
        <span className="text-[11px] font-medium text-[var(--color-text-tertiary)]">
          Saving…
        </span>
      );
    case "saved":
      return (
        <span className="text-[11px] font-medium text-[var(--color-ok)]">
          Saved
        </span>
      );
    case "error":
      return (
        <span
          title={status.message}
          className="text-[11px] font-medium text-[var(--color-danger)]"
        >
          Save failed
        </span>
      );
  }
}

// Structural deep-equal that's stable for our settings shape (toml-
// roundtrip-safe primitives + plain objects/arrays). `JSON.stringify`
// would also work but isn't reorder-stable; keys arrive in the same
// order from `getSettings`/`updateSettings` today, so this is just
// belt-and-braces.
function deepEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (typeof a !== typeof b) return false;
  if (a === null || b === null) return a === b;
  if (Array.isArray(a)) {
    if (!Array.isArray(b) || a.length !== b.length) return false;
    return a.every((v, i) => deepEqual(v, b[i]));
  }
  if (typeof a === "object") {
    const ao = a as Record<string, unknown>;
    const bo = b as Record<string, unknown>;
    const akeys = Object.keys(ao);
    const bkeys = Object.keys(bo);
    if (akeys.length !== bkeys.length) return false;
    return akeys.every((k) => deepEqual(ao[k], bo[k]));
  }
  return false;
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

