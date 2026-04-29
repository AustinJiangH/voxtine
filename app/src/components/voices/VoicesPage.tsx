// Voice library — top-level page. Lists every voice the user has
// added (uploaded or imported from Voicebox), shows which one is
// active, and exposes the "Add voice" / "Import from Voicebox"
// affordances.
//
// Recording / Whisper auto-transcribe / system-audio capture / voice
// avatars are deliberately deferred (see PR5 design doc, "Scope —
// what's OUT for v1"). Avatars in the list are placeholder
// colour-coded initials.

import { useCallback, useEffect, useState } from "react";
import {
  deleteVoice as deleteVoiceCmd,
  getActiveVoice,
  listVoices,
  reinitializeEngine,
  setActiveVoice,
  type VoiceManifest,
} from "../../lib/tauri";
import {
  CheckIcon,
  ImportIcon,
  PlusIcon,
  TrashIcon,
} from "../chrome/icons";
import { AddVoiceModal } from "./AddVoiceModal";
import { VoiceboxImportModal } from "./VoiceboxImportModal";

type LoadState =
  | { kind: "loading" }
  | { kind: "loaded"; voices: VoiceManifest[]; activeId: string | null }
  | { kind: "error"; message: string };

export function VoicesPage() {
  const [state, setState] = useState<LoadState>({ kind: "loading" });
  const [showAdd, setShowAdd] = useState(false);
  const [showImport, setShowImport] = useState(false);
  const [busy, setBusy] = useState<string | null>(null); // id of voice being mutated
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    let alive = true;
    Promise.all([listVoices(), getActiveVoice()])
      .then(([voices, activeId]) => {
        if (!alive) return;
        setState({ kind: "loaded", voices, activeId });
      })
      .catch((e: unknown) => {
        if (!alive) return;
        setState({ kind: "error", message: String(e) });
      });
    return () => {
      alive = false;
    };
  }, [reloadKey]);

  const reload = useCallback(() => setReloadKey((n) => n + 1), []);

  const onUse = useCallback(
    async (id: string) => {
      setBusy(id);
      try {
        await setActiveVoice(id);
        // Await the reinit so the `busy` flag (which disables the
        // Use button) debounces rapid double-clicks — without the
        // await, the user could fire 2-3 reinit storms in quick
        // succession, each rebuilding the full engine. Reinit
        // failure is logged but doesn't undo the persistence; the
        // change still applies on the next manual restart.
        try {
          await reinitializeEngine();
        } catch (e) {
          console.warn("voice activate: reinit failed", e);
        }
        setState((prev) =>
          prev.kind === "loaded" ? { ...prev, activeId: id } : prev,
        );
      } catch (e) {
        console.error("set active voice failed", e);
        alert(`Couldn't set active voice: ${String(e)}`);
      } finally {
        setBusy(null);
      }
    },
    [],
  );

  const onClearActive = useCallback(async () => {
    setBusy("__clear__");
    try {
      await setActiveVoice(null);
      reinitializeEngine().catch((e) =>
        console.warn("voice clear: reinit failed", e),
      );
      setState((prev) =>
        prev.kind === "loaded" ? { ...prev, activeId: null } : prev,
      );
    } catch (e) {
      console.error("clear active voice failed", e);
    } finally {
      setBusy(null);
    }
  }, []);

  const onDelete = useCallback(
    async (v: VoiceManifest) => {
      if (
        !confirm(
          `Delete voice "${v.name}"? The reference audio will be removed from disk.`,
        )
      ) {
        return;
      }
      setBusy(v.id);
      try {
        await deleteVoiceCmd(v.id);
        // If we deleted the active voice, the backend already
        // cleared `active_voice_id`. Reload so the UI reflects
        // both the missing entry + the cleared active state.
        reload();
      } catch (e) {
        console.error("delete voice failed", e);
        alert(`Couldn't delete voice: ${String(e)}`);
      } finally {
        setBusy(null);
      }
    },
    [reload],
  );

  return (
    <div className="flex-1 flex justify-center overflow-y-auto p-10">
      <div className="w-full max-w-[760px] flex flex-col gap-1 pb-10">
        <header className="flex items-baseline justify-between mb-5">
          <div>
            <h2 className="m-0 mb-0.5 text-[22px] font-semibold">Voices</h2>
            <p className="m-0 text-[var(--color-text-secondary)] text-[13px]">
              Manage cloning references and presets. The active voice is used
              for new conversations.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={() => setShowImport(true)}
              className="px-3 py-1.5 rounded-[10px] text-[12px] font-medium border border-[var(--color-hairline)] hover:border-[var(--color-accent)] hover:bg-[var(--color-accent-soft)] hover:text-[var(--color-accent)] flex items-center gap-1.5"
            >
              <ImportIcon width={14} height={14} />
              Import from Voicebox
            </button>
            <button
              onClick={() => setShowAdd(true)}
              className="px-3 py-1.5 rounded-[10px] text-[12px] font-medium bg-[var(--color-accent)] text-white hover:bg-[var(--color-accent-hover)] flex items-center gap-1.5"
            >
              <PlusIcon width={14} height={14} />
              Add voice
            </button>
          </div>
        </header>

        {state.kind === "loading" && (
          <p className="m-0 text-[var(--color-text-secondary)] text-sm">
            Loading…
          </p>
        )}
        {state.kind === "error" && (
          <p className="m-0 text-[var(--color-danger)] text-sm">
            Failed to load voices: {state.message}
          </p>
        )}
        {state.kind === "loaded" && (
          <>
            {state.voices.length === 0 ? (
              <EmptyState
                onAdd={() => setShowAdd(true)}
                onImport={() => setShowImport(true)}
              />
            ) : (
              <div className="flex flex-col gap-2">
                {state.activeId !== null && (
                  <button
                    onClick={onClearActive}
                    disabled={busy !== null}
                    className="self-start text-[11px] text-[var(--color-text-tertiary)] hover:text-[var(--color-text-secondary)] underline-offset-2 hover:underline disabled:opacity-50"
                  >
                    Clear active voice (use engine default)
                  </button>
                )}
                {state.voices.map((v) => (
                  <VoiceRow
                    key={v.id}
                    voice={v}
                    active={state.activeId === v.id}
                    busy={busy === v.id}
                    onUse={() => onUse(v.id)}
                    onDelete={() => onDelete(v)}
                  />
                ))}
              </div>
            )}
          </>
        )}
      </div>

      {showAdd && (
        <AddVoiceModal
          onClose={() => setShowAdd(false)}
          onCreated={() => {
            setShowAdd(false);
            reload();
          }}
        />
      )}
      {showImport && (
        <VoiceboxImportModal
          onClose={() => setShowImport(false)}
          onImported={() => {
            setShowImport(false);
            reload();
          }}
        />
      )}
    </div>
  );
}

function EmptyState({
  onAdd,
  onImport,
}: {
  onAdd: () => void;
  onImport: () => void;
}) {
  return (
    <div className="mt-6 p-8 rounded-[14px] border border-[var(--color-hairline)] bg-[var(--color-surface-0)] flex flex-col items-center text-center gap-3">
      <p className="m-0 text-[14px] text-[var(--color-text-secondary)]">
        No voices yet. Upload a reference clip to clone a voice, or import an
        existing one from a local Voicebox install.
      </p>
      <div className="flex gap-2 mt-2">
        <button
          onClick={onImport}
          className="px-3 py-1.5 rounded-[10px] text-[12px] font-medium border border-[var(--color-hairline)] hover:border-[var(--color-accent)] hover:bg-[var(--color-accent-soft)] hover:text-[var(--color-accent)]"
        >
          Import from Voicebox
        </button>
        <button
          onClick={onAdd}
          className="px-3 py-1.5 rounded-[10px] text-[12px] font-medium bg-[var(--color-accent)] text-white hover:bg-[var(--color-accent-hover)]"
        >
          Add voice
        </button>
      </div>
    </div>
  );
}

function VoiceRow({
  voice,
  active,
  busy,
  onUse,
  onDelete,
}: {
  voice: VoiceManifest;
  active: boolean;
  busy: boolean;
  onUse: () => void;
  onDelete: () => void;
}) {
  const sourceLabel =
    voice.source.kind === "uploaded" ? "Uploaded" : "Voicebox";
  return (
    <div
      className={`p-3 rounded-[12px] border bg-[var(--color-surface-0)] flex items-center gap-3 ${
        active
          ? "border-[var(--color-accent)] shadow-[0_0_0_1px_var(--color-accent)]"
          : "border-[var(--color-hairline)]"
      }`}
    >
      <Avatar name={voice.name} active={active} />
      <div className="flex-1 min-w-0">
        <div className="flex items-baseline gap-2">
          <span className="text-[14px] font-semibold text-[var(--color-text-primary)] truncate">
            {voice.name}
          </span>
          {active && (
            <span className="text-[10px] uppercase tracking-[0.06em] font-semibold text-[var(--color-accent)]">
              Active
            </span>
          )}
        </div>
        <div className="text-[11px] text-[var(--color-text-tertiary)] flex flex-wrap items-center gap-x-2 gap-y-0.5 mt-0.5">
          <span>{engineLabel(voice.engine)}</span>
          <Dot />
          <span>{sourceLabel}</span>
          {voice.language && (
            <>
              <Dot />
              <span>{voice.language}</span>
            </>
          )}
        </div>
        {voice.transcript && (
          <p className="m-0 mt-1 text-[12px] text-[var(--color-text-secondary)] line-clamp-2 break-words">
            "{voice.transcript}"
          </p>
        )}
      </div>
      <div className="flex items-center gap-1">
        <button
          onClick={onUse}
          disabled={busy || active}
          title={active ? "This voice is active" : "Use this voice"}
          className={`px-3 py-1.5 rounded-[8px] text-[12px] font-medium flex items-center gap-1 disabled:opacity-50 ${
            active
              ? "text-[var(--color-accent)] bg-[var(--color-accent-soft)] cursor-default"
              : "text-[var(--color-text-secondary)] hover:bg-[var(--color-accent-soft)] hover:text-[var(--color-accent)]"
          }`}
        >
          {active ? (
            <>
              <CheckIcon width={13} height={13} />
              Active
            </>
          ) : (
            "Use"
          )}
        </button>
        <button
          onClick={onDelete}
          disabled={busy}
          title="Delete voice"
          className="px-2 py-1.5 rounded-[8px] text-[12px] text-[var(--color-text-tertiary)] hover:text-[var(--color-danger)] hover:bg-[rgba(255,59,48,0.1)] disabled:opacity-50"
        >
          <TrashIcon width={14} height={14} />
        </button>
      </div>
    </div>
  );
}

function Dot() {
  return (
    <span
      className="inline-block w-[3px] h-[3px] rounded-full bg-[var(--color-text-tertiary)]"
      aria-hidden
    />
  );
}

function engineLabel(e: VoiceManifest["engine"]): string {
  switch (e) {
    case "chatterbox":
      return "Chatterbox";
    case "chatterbox_multilingual":
      return "Chatterbox Multilingual";
    case "qwen3_tts":
      return "Qwen3-TTS";
    case "kokoro":
      return "Kokoro";
    case "sine":
      return "Sine (test)";
  }
}

/**
 * Placeholder avatar — coloured circle with the first letter of the
 * voice name. Per-voice avatars / icons are deferred (see PR5
 * "what's OUT"); a stable hash → hue keeps the colour consistent
 * across reloads even though we don't persist anything.
 */
function Avatar({ name, active }: { name: string; active: boolean }) {
  const initial = (name.trim()[0] ?? "?").toUpperCase();
  const hue = hashHue(name);
  return (
    <div
      className="w-9 h-9 rounded-full flex items-center justify-center text-[14px] font-semibold text-white flex-shrink-0"
      style={{
        backgroundColor: `hsl(${hue} 60% 50%)`,
        boxShadow: active
          ? `0 0 0 2px var(--color-accent), 0 0 0 4px var(--color-accent-soft)`
          : undefined,
      }}
      aria-hidden
    >
      {initial}
    </div>
  );
}

function hashHue(s: string): number {
  let h = 0;
  for (let i = 0; i < s.length; i++) {
    h = (h * 31 + s.charCodeAt(i)) | 0;
  }
  return Math.abs(h) % 360;
}
