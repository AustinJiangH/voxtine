// Voices page — pick which voice the active TTS engine speaks with.
//
// Engine selection (Kokoro / Piper / Chatterbox) lives on the Models
// page. This page is voice-only:
//
//   - If a non-cloning engine (Kokoro / Piper) is active, there's
//     nothing to pick here — those engines have one fixed voice.
//     We surface a friendly "go to Models" hint instead of an empty
//     list.
//   - If a cloning engine (Chatterbox) is active, we list every
//     reference voice in the library for that engine. Activating
//     one writes `active_voice_id` and reinitialises the engine.

import { useCallback, useEffect, useState } from "react";
import {
  AppSettings,
  activateVoice,
  deleteVoice as deleteVoiceCmd,
  getActiveVoice,
  getSettings,
  listVoices,
  reinitializeEngine,
  type TtsEngine,
  type VoiceManifest,
} from "../../lib/tauri";
import {
  CheckIcon,
  ImportIcon,
  PlusIcon,
  TrashIcon,
} from "../ui/icons";
import { AddVoiceModal } from "./AddVoiceModal";
import { VoiceboxImportModal } from "./VoiceboxImportModal";

/// Engines surfaced in the picker. Order = display order.
///
/// `bundleAssetIds` is the list of asset ids the engine needs to
/// be considered "downloaded" — drawn from `core/model_catalog.toml`
/// via the Models page. Empty array = "no bundle, must be installed
/// manually" (Sine is a synthetic test backend that needs no
/// downloads).
/// Engines surfaced in the Voices page picker. This is a smaller
/// set than the engines voxtine-core can run — it lists the ones
/// the user can actually pick + activate from this UI today.
type EngineKey =
  | "kokoro"
  | "piper"
  | "chatterbox"
  | "chatterbox_multilingual"
  | "qwen3_tts";

type EngineCard = {
  key: EngineKey;
  /// Stored in `settings.models.tts_engine`. Matches the value
  /// `engine_driver::build_tts_settings` switches on.
  ttsEngineValue: TtsEngine;
  /// Voice manifest's `engine` field for cloning engines. Used to
  /// filter the voice list. `null` for non-cloning engines.
  voiceEngineKind: VoiceManifest["engine"] | null;
  label: string;
  description: string;
  /// True for engines that require a reference recording. Drives
  /// whether the voice list and Add/Import buttons are exposed
  /// when this engine is current.
  cloning: boolean;
  /// Asset ids that must all be present for this engine to run.
  /// Empty = no bundle (Sine, or engines we ship without a default
  /// model bundle).
  bundleAssetIds: string[];
};

const ENGINES: EngineCard[] = [
  {
    key: "kokoro",
    ttsEngineValue: "kokoro",
    voiceEngineKind: null,
    label: "Kokoro 82M",
    description:
      "High-quality English TTS at moderate CPU cost. Default voice ships in the bundle.",
    cloning: false,
    bundleAssetIds: ["kokoro_model", "kokoro_voice_af_heart"],
  },
  {
    key: "piper",
    ttsEngineValue: "piper",
    voiceEngineKind: null,
    label: "Piper Ukrainian medium",
    description:
      "Fast legacy voice path. Lower quality than Kokoro, lighter on weak CPUs.",
    cloning: false,
    bundleAssetIds: ["piper_voice", "piper_voice_config"],
  },
  {
    key: "chatterbox",
    ttsEngineValue: "chatterbox",
    voiceEngineKind: "chatterbox",
    label: "Chatterbox Turbo (~3.1 GB)",
    description:
      "MIT-licensed English voice cloning. Pick or upload a reference recording below to activate.",
    cloning: true,
    bundleAssetIds: [
      "chatterbox_embed_tokens",
      "chatterbox_embed_tokens_data",
      "chatterbox_speech_encoder",
      "chatterbox_speech_encoder_data",
      "chatterbox_language_model",
      "chatterbox_language_model_data",
      "chatterbox_conditional_decoder",
      "chatterbox_conditional_decoder_data",
      "chatterbox_tokenizer",
    ],
  },
  {
    key: "chatterbox_multilingual",
    ttsEngineValue: "chatterbox_multilingual",
    voiceEngineKind: "chatterbox_multilingual",
    label: "Chatterbox Multilingual (~3.1 GB)",
    description:
      "MIT-licensed voice cloning across 23 languages. Pick or upload a reference recording below; set the language on the voice manifest.",
    cloning: true,
    bundleAssetIds: [
      "chatterbox_mtl_tokenizer",
      "chatterbox_mtl_embed_tokens",
      "chatterbox_mtl_embed_tokens_data",
      "chatterbox_mtl_speech_encoder",
      "chatterbox_mtl_speech_encoder_data",
      "chatterbox_mtl_language_model",
      "chatterbox_mtl_language_model_data",
      "chatterbox_mtl_conditional_decoder",
      "chatterbox_mtl_conditional_decoder_data",
    ],
  },
  {
    key: "qwen3_tts",
    ttsEngineValue: "qwen3_tts",
    voiceEngineKind: "qwen3_tts",
    label: "Qwen3-TTS Base (~5.8 GB)",
    description:
      "Apache-2.0 streaming voice cloning across 10 languages. Larger and slower than Chatterbox; uses greedy sampling in v1.",
    cloning: true,
    bundleAssetIds: [
      "qwen3_tts_speaker_encoder",
      "qwen3_tts_text_embed_proj",
      "qwen3_tts_codec_embed",
      "qwen3_tts_talker_prefill",
      "qwen3_tts_talker_step",
      "qwen3_tts_local_prefill",
      "qwen3_tts_local_step",
      "qwen3_tts_local_lm_head",
      "qwen3_tts_codec_decoder",
      "qwen3_tts_vocab",
      "qwen3_tts_merges",
    ],
  },
];

type LoadState =
  | { kind: "loading" }
  | {
      kind: "loaded";
      voices: VoiceManifest[];
      activeId: string | null;
      settings: AppSettings;
    }
  | { kind: "error"; message: string };

export function VoicesPage({
  onGoToModels,
}: {
  /** App-shell hook for the "Open Models" link in the no-cloning-
   * engine empty state. */
  onGoToModels?: () => void;
} = {}) {
  const [state, setState] = useState<LoadState>({ kind: "loading" });
  const [showAdd, setShowAdd] = useState(false);
  const [showImport, setShowImport] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    let alive = true;
    Promise.all([listVoices(), getActiveVoice(), getSettings()])
      .then(([voices, activeId, settings]) => {
        if (!alive) return;
        setState({ kind: "loaded", voices, activeId, settings });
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

  // Voice row activation. Single atomic command writes BOTH
  // `tts_engine` (matching the voice's engine kind) AND
  // `active_voice_id` so engine_driver sees a consistent pair on
  // reinit. No interleave window between the two writes.
  const onActivateVoice = useCallback(
    async (voice: VoiceManifest) => {
      setBusy(voice.id);
      try {
        const engine = ENGINES.find(
          (e) => e.voiceEngineKind === voice.engine,
        );
        const ttsEngineValue = engine?.ttsEngineValue ?? voice.engine;
        await activateVoice({
          ttsEngine: ttsEngineValue,
          voiceId: voice.id,
        });
        try {
          await reinitializeEngine();
        } catch (e) {
          console.warn("activateVoice: reinit failed", e);
        }
        reload();
      } catch (e) {
        console.error("activateVoice failed", e);
        alert(`Couldn't activate voice: ${String(e)}`);
      } finally {
        setBusy(null);
      }
    },
    [reload],
  );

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

  // Resolve the cloning engine that matches the persisted
  // tts_engine. Lifted out of CloningVoicesSection so the
  // Add / Import modals can default to the same engine kind
  // — without this, the modals always opened on Chatterbox
  // even when Qwen3-TTS was the active engine, and any voice
  // added there saved with engine=chatterbox and silently
  // disappeared from the qwen3_tts-filtered list.
  const activeCloningKind: VoiceManifest["engine"] | undefined =
    state.kind === "loaded"
      ? ENGINES.find(
          (e) =>
            e.cloning && e.ttsEngineValue === state.settings.models.tts_engine,
        )?.voiceEngineKind ?? undefined
      : undefined;

  return (
    <div className="flex-1 flex justify-center overflow-y-auto p-10">
      <div className="w-full max-w-[760px] flex flex-col gap-1 pb-10">
        <header className="mb-5">
          <h2 className="m-0 mb-0.5 text-[22px] font-semibold">Voices</h2>
          <p className="m-0 text-[var(--color-text-secondary)] text-[13px]">
            Pick the voice the active engine speaks with. To change the
            engine itself, head to the Models page.
          </p>
        </header>

        {state.kind === "loading" && (
          <p className="m-0 text-[var(--color-text-secondary)] text-sm">
            Loading…
          </p>
        )}
        {state.kind === "error" && (
          <p className="m-0 text-[var(--color-danger)] text-sm">
            Failed to load: {state.message}
          </p>
        )}
        {state.kind === "loaded" && (
          <CloningVoicesSection
            voices={state.voices}
            activeEngine={state.settings.models.tts_engine}
            activeVoiceId={state.activeId}
            busy={busy}
            onActivateVoice={onActivateVoice}
            onDelete={onDelete}
            onAdd={() => setShowAdd(true)}
            onImport={() => setShowImport(true)}
            onGoToModels={onGoToModels}
          />
        )}
      </div>

      {showAdd && (
        <AddVoiceModal
          onClose={() => setShowAdd(false)}
          onCreated={() => {
            setShowAdd(false);
            reload();
          }}
          defaultEngine={activeCloningKind}
        />
      )}
      {showImport && (
        <VoiceboxImportModal
          onClose={() => setShowImport(false)}
          onImported={() => {
            setShowImport(false);
            reload();
          }}
          defaultEngine={activeCloningKind}
        />
      )}
    </div>
  );
}

function CloningVoicesSection({
  voices,
  activeEngine,
  activeVoiceId,
  busy,
  onActivateVoice,
  onDelete,
  onAdd,
  onImport,
  onGoToModels,
}: {
  voices: VoiceManifest[];
  activeEngine: string;
  activeVoiceId: string | null;
  busy: string | null;
  onActivateVoice: (v: VoiceManifest) => void;
  onDelete: (v: VoiceManifest) => void;
  onAdd: () => void;
  onImport: () => void;
  onGoToModels?: () => void;
}) {
  // Find the cloning engine matching the persisted tts_engine. If
  // a non-cloning engine (Kokoro / Piper) is active, point the user
  // at the Models page instead of showing a voice list (those
  // engines have one fixed voice — there's nothing to switch).
  const currentEngine = ENGINES.find(
    (e) => e.cloning && e.ttsEngineValue === activeEngine,
  );
  if (!currentEngine || !currentEngine.voiceEngineKind) {
    const activeNonCloning = ENGINES.find(
      (e) => !e.cloning && e.ttsEngineValue === activeEngine,
    );
    return (
      <section className="rounded-[10px] border border-[var(--color-hairline)] bg-[var(--color-surface-0)] p-4 flex flex-col gap-2">
        <p className="m-0 text-[13px] text-[var(--color-text-primary)]">
          {activeNonCloning
            ? `${activeNonCloning.label} is active.`
            : "No cloning engine is active."}{" "}
          <span className="text-[var(--color-text-secondary)]">
            This engine has one fixed voice — there's nothing to pick
            here. To switch to a cloning engine like Chatterbox, head
            to the Models page.
          </span>
        </p>
        {onGoToModels && (
          <button
            onClick={onGoToModels}
            className="self-start mt-1 rounded-[6px] bg-[var(--color-accent)] px-3 py-1.5 text-[12px] font-semibold text-white hover:bg-[var(--color-accent-hover)]"
          >
            Open Models
          </button>
        )}
      </section>
    );
  }
  const filtered = voices.filter(
    (v) => v.engine === currentEngine.voiceEngineKind,
  );

  return (
    <section className="mt-2">
      <div className="mb-2 flex items-center justify-between">
        <div className="text-[12px] font-semibold uppercase tracking-[0.06em] text-[var(--color-text-tertiary)]">
          {currentEngine.label} voices
        </div>
        <div className="flex gap-1.5">
          <button
            onClick={onImport}
            className="px-3 py-1.5 rounded-[10px] text-[11px] font-medium border border-[var(--color-hairline)] hover:border-[var(--color-accent)] hover:bg-[var(--color-accent-soft)] hover:text-[var(--color-accent)] flex items-center gap-1.5"
          >
            <ImportIcon width={12} height={12} />
            Import from Voicebox
          </button>
          <button
            onClick={onAdd}
            className="px-3 py-1.5 rounded-[10px] text-[11px] font-medium bg-[var(--color-accent)] text-white hover:bg-[var(--color-accent-hover)] flex items-center gap-1.5"
          >
            <PlusIcon width={12} height={12} />
            Add voice
          </button>
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="p-4 rounded-[10px] border border-[var(--color-hairline)] bg-[var(--color-surface-0)] text-center">
          <p className="m-0 text-[13px] text-[var(--color-text-secondary)]">
            No voices yet for {currentEngine.label}. Add a reference
            clip or import one from Voicebox to start cloning.
          </p>
        </div>
      ) : (
        <div className="flex flex-col gap-2">
          {filtered.map((v) => (
            <VoiceRow
              key={v.id}
              voice={v}
              active={activeVoiceId === v.id}
              busy={busy === v.id}
              onUse={() => onActivateVoice(v)}
              onDelete={() => onDelete(v)}
            />
          ))}
        </div>
      )}
    </section>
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
    voice.source.kind === "uploaded"
      ? "Uploaded"
      : voice.source.kind === "imported_voicebox"
        ? "Voicebox"
        : "Bundled";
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
