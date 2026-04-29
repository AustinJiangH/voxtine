// Compact voice picker. Drops the active voice into a select; on
// change it persists the new active voice + triggers an engine
// reinit so the new voice is in effect for the next conversation.
//
// Default placement: top of the Talk page, alongside other turn-
// scoped controls. Cheap to render — fetches the list once on mount.
//
// We deliberately don't subscribe to a "voices changed" event:
// adding a voice happens on the Voices page, which is a sibling
// page, and the user navigates back to Talk after — so a remount of
// the picker reloads the list. The `key` prop on TalkPage handles
// this naturally if we ever want forced remount; today's UX
// (page-switch reload) is sufficient.

import { useCallback, useEffect, useState } from "react";
import {
  getActiveVoice,
  listVoices,
  reinitializeEngine,
  setActiveVoice,
  type VoiceManifest,
} from "../../lib/tauri";

type State =
  | { kind: "loading" }
  | { kind: "loaded"; voices: VoiceManifest[]; activeId: string | null }
  | { kind: "error" };

interface Props {
  /** Optional callback fired after a successful change (for parent
   *  state syncing). The picker also persists + reinitialises the
   *  engine on its own — the callback is purely informational. */
  onChange?: (id: string | null) => void;
  className?: string;
}

export function VoicePicker({ onChange, className }: Props) {
  const [state, setState] = useState<State>({ kind: "loading" });
  const [pending, setPending] = useState(false);

  useEffect(() => {
    let alive = true;
    Promise.all([listVoices(), getActiveVoice()])
      .then(([voices, activeId]) => {
        if (!alive) return;
        setState({ kind: "loaded", voices, activeId });
      })
      .catch(() => {
        if (!alive) return;
        setState({ kind: "error" });
      });
    return () => {
      alive = false;
    };
  }, []);

  const onPick = useCallback(
    async (raw: string) => {
      const id = raw === "" ? null : raw;
      setPending(true);
      try {
        await setActiveVoice(id);
        // Await the reinit so the `pending` flag (which disables the
        // control) debounces rapid double-clicks — without the await,
        // the user could fire 2-3 reinit storms in quick succession,
        // each rebuilding the full engine. Reinit failure is logged
        // but doesn't undo the persistence; the change still applies
        // on the next manual restart.
        try {
          await reinitializeEngine();
        } catch (e) {
          console.warn("VoicePicker: reinit failed", e);
        }
        setState((prev) =>
          prev.kind === "loaded" ? { ...prev, activeId: id } : prev,
        );
        onChange?.(id);
      } catch (e) {
        console.error("VoicePicker: setActiveVoice failed", e);
      } finally {
        setPending(false);
      }
    },
    [onChange],
  );

  if (state.kind === "loading" || state.kind === "error") {
    return null;
  }
  if (state.voices.length === 0) {
    // Empty library — nothing to pick. Hide the control entirely
    // rather than render a useless "No voices" placeholder; the
    // user will discover the Voices page on their own.
    return null;
  }

  return (
    <div className={`flex items-center gap-2 ${className ?? ""}`}>
      <span className="text-[11px] uppercase tracking-[0.06em] font-medium text-[var(--color-text-tertiary)]">
        Voice
      </span>
      <select
        value={state.activeId ?? ""}
        onChange={(e) => onPick(e.target.value)}
        disabled={pending}
        className="px-2 py-1 rounded-[6px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[12px] text-[var(--color-text-primary)] focus:border-[var(--color-accent)] focus:outline-none disabled:opacity-50"
      >
        <option value="">Engine default</option>
        {state.voices.map((v) => (
          <option key={v.id} value={v.id}>
            {v.name} ({engineShortLabel(v.engine)})
          </option>
        ))}
      </select>
    </div>
  );
}

function engineShortLabel(e: VoiceManifest["engine"]): string {
  switch (e) {
    case "chatterbox":
      return "Chatterbox";
    case "chatterbox_multilingual":
      return "Chatterbox-MTL";
    case "qwen3_tts":
      return "Qwen3-TTS";
    case "kokoro":
      return "Kokoro";
    case "sine":
      return "Sine";
  }
}
