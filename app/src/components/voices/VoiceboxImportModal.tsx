// Modal: import existing voices from a local Voicebox install.
//
// On open, calls `import_from_voicebox` to discover whatever
// voicebox.sh has on disk. If the result is empty we assume voicebox
// isn't installed (the backend collapses "no install" to `Ok([])` —
// see core/inference/voice/voicebox.rs). The user picks which
// profiles to bring across, then confirms; backend copies WAVs +
// writes manifests, returns the new entries.
//
// Profiles whose `can_import == false` (preset / designed / unknown
// voice types, or no transcribed sample) render as disabled rows
// with a hint about why.

import { useEffect, useState } from "react";
import {
  importFromVoicebox,
  importVoiceboxProfiles,
  type VoiceEngineKind,
  type VoiceboxProfileSummary,
  type VoiceManifest,
} from "../../lib/tauri";
import { Field, ModalShell } from "../ui/Modal";

interface Props {
  onClose: () => void;
  onImported: (manifests: VoiceManifest[]) => void;
  /** Pre-select an engine so imported voices get tagged the way
   * the surrounding context expects. Mirrors `AddVoiceModal` —
   * see its doc for the rationale. */
  defaultEngine?: VoiceEngineKind;
}

type LoadState =
  | { kind: "loading" }
  | { kind: "loaded"; profiles: VoiceboxProfileSummary[] }
  | { kind: "error"; message: string };

export function VoiceboxImportModal({ onClose, onImported, defaultEngine }: Props) {
  const [state, setState] = useState<LoadState>({ kind: "loading" });
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [engine, setEngine] = useState<VoiceEngineKind>(defaultEngine ?? "chatterbox");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    importFromVoicebox()
      .then((profiles) => {
        if (!alive) return;
        setState({ kind: "loaded", profiles });
        // Default-check every importable profile so "Confirm"
        // immediately means "bring it all over."
        setSelected(
          new Set(profiles.filter((p) => p.can_import).map((p) => p.id)),
        );
      })
      .catch((e: unknown) => {
        if (!alive) return;
        setState({ kind: "error", message: String(e) });
      });
    return () => {
      alive = false;
    };
  }, []);

  const toggle = (id: string) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const onConfirm = async () => {
    setSubmitting(true);
    setError(null);
    try {
      const manifests = await importVoiceboxProfiles({
        profileIds: Array.from(selected),
        engine,
      });
      onImported(manifests);
    } catch (e) {
      console.error("voicebox import failed", e);
      setError(String(e));
    } finally {
      setSubmitting(false);
    }
  };

  const importableCount =
    state.kind === "loaded"
      ? state.profiles.filter((p) => p.can_import).length
      : 0;
  const noInstallDetected =
    state.kind === "loaded" && state.profiles.length === 0;

  return (
    <ModalShell title="Import from Voicebox" onClose={onClose}>
      {state.kind === "loading" && (
        <p className="m-0 text-[var(--color-text-secondary)] text-sm">
          Scanning Voicebox library…
        </p>
      )}

      {state.kind === "error" && (
        <p className="m-0 text-[var(--color-danger)] text-sm">
          Couldn't read Voicebox library: {state.message}
        </p>
      )}

      {state.kind === "loaded" && noInstallDetected && (
        <div className="text-[13px] text-[var(--color-text-secondary)] leading-relaxed">
          <p className="m-0 mb-2">
            Voicebox doesn't appear to be installed on this machine.
          </p>
          <p className="m-0">
            Install it from{" "}
            <a
              href="https://voicebox.sh"
              target="_blank"
              rel="noreferrer"
              className="text-[var(--color-accent)] hover:underline"
            >
              voicebox.sh
            </a>
            , create some voices there, then come back. Voxtine reads
            Voicebox's local SQLite store directly — no network round trip,
            no separate auth.
          </p>
        </div>
      )}

      {state.kind === "loaded" && !noInstallDetected && (
        <div className="flex flex-col gap-4">
          <Field
            label="Engine"
            hint="Applied to every imported voice. Chatterbox / Chatterbox-Multilingual / Qwen3-TTS clone from the imported reference WAV; Kokoro is preset-only (the imported WAV is stored but the engine uses one of its baked voices)."
          >
            <select
              value={engine}
              onChange={(e) => setEngine(e.target.value as VoiceEngineKind)}
              className="w-full px-3 py-2 rounded-[8px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[13px] focus:border-[var(--color-accent)] focus:outline-none focus:ring-2 focus:ring-[var(--color-accent-soft)]"
            >
              <option value="chatterbox">Chatterbox (English cloning)</option>
              <option value="chatterbox_multilingual">Chatterbox-Multilingual (23 lang cloning)</option>
              <option value="qwen3_tts">Qwen3-TTS (10 lang cloning)</option>
              <option value="kokoro">Kokoro (preset)</option>
            </select>
          </Field>

          <div className="flex flex-col gap-1.5">
            <span className="text-[12px] uppercase tracking-[0.06em] font-semibold text-[var(--color-text-tertiary)]">
              Profiles ({importableCount} importable of {state.profiles.length})
            </span>
            <div className="flex flex-col gap-1 max-h-[320px] overflow-y-auto pr-1 -mr-1">
              {state.profiles.map((p) => (
                <ProfileRow
                  key={p.id}
                  profile={p}
                  checked={selected.has(p.id)}
                  onToggle={() => toggle(p.id)}
                />
              ))}
            </div>
          </div>

          {error && (
            <p className="m-0 text-[12px] text-[var(--color-danger)]">
              {error}
            </p>
          )}

          <div className="flex items-center justify-end gap-2 mt-2">
            <button
              onClick={onClose}
              disabled={submitting}
              className="px-3.5 py-1.5 rounded-[10px] text-[12px] font-medium text-[var(--color-text-secondary)] hover:bg-[var(--color-accent-soft)] disabled:opacity-50"
            >
              Cancel
            </button>
            <button
              onClick={onConfirm}
              disabled={submitting || selected.size === 0}
              className="px-4 py-1.5 rounded-[10px] text-[12px] font-medium bg-[var(--color-accent)] text-white hover:bg-[var(--color-accent-hover)] disabled:opacity-50"
            >
              {submitting
                ? "Importing…"
                : selected.size === 0
                  ? "Select profiles to import"
                  : `Import ${selected.size} voice${selected.size === 1 ? "" : "s"}`}
            </button>
          </div>
        </div>
      )}
    </ModalShell>
  );
}

function ProfileRow({
  profile,
  checked,
  onToggle,
}: {
  profile: VoiceboxProfileSummary;
  checked: boolean;
  onToggle: () => void;
}) {
  const disabled = !profile.can_import;
  return (
    <label
      className={`flex items-center gap-3 px-3 py-2 rounded-[8px] border ${
        checked
          ? "border-[var(--color-accent)] bg-[var(--color-accent-soft)]"
          : "border-[var(--color-hairline)] bg-[var(--color-surface-0)]"
      } ${disabled ? "opacity-60 cursor-not-allowed" : "cursor-pointer hover:bg-[var(--color-accent-soft)]"}`}
    >
      <input
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={onToggle}
        className="w-4 h-4 accent-[var(--color-accent)]"
      />
      <div className="flex-1 min-w-0">
        <div className="text-[13px] font-medium text-[var(--color-text-primary)] truncate">
          {profile.name}
        </div>
        <div className="text-[11px] text-[var(--color-text-tertiary)] flex items-center gap-2 mt-0.5">
          <span>
            {profile.sample_count} sample
            {profile.sample_count === 1 ? "" : "s"}
          </span>
          {profile.language && (
            <>
              <span className="inline-block w-[3px] h-[3px] rounded-full bg-[var(--color-text-tertiary)]" />
              <span>{profile.language}</span>
            </>
          )}
          {disabled && (
            <>
              <span className="inline-block w-[3px] h-[3px] rounded-full bg-[var(--color-text-tertiary)]" />
              <span className="italic">
                preset / designed — can't import
              </span>
            </>
          )}
        </div>
      </div>
    </label>
  );
}
