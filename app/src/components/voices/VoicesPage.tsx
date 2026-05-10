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
  KOKORO_VOICES,
  activateVoice,
  deleteVoice as deleteVoiceCmd,
  getActiveVoice,
  getSettings,
  listVoices,
  reinitializeEngine,
  setVoiceHot,
  ttsSpeak,
  updateSettings,
  type TtsEngine,
  type VoiceManifest,
} from "../../lib/tauri";
import {
  CheckIcon,
  ImportIcon,
  PlayIcon,
  PlusIcon,
  TrashIcon,
} from "../ui/icons";
import { AddVoiceModal } from "./AddVoiceModal";
import { VoiceboxImportModal } from "./VoiceboxImportModal";

/** Fixed preview phrase. Short and pangrammatic-ish so the same
 *  utterance exercises a wide range of phonemes across every cloning
 *  engine. Surfaced as a const so a future "let users edit the
 *  preview phrase" feature has one obvious place to start. */
const PREVIEW_PHRASE =
  "Hi, this is how I sound. The quick brown fox jumps over the lazy dog.";

/** Cross-engine voice compatibility — mirrors the `is_cloning_kind`
 *  + transcript guard in `app/src-tauri/src/engine_driver.rs`. Two
 *  layers of enforcement (UI + driver) need to agree, otherwise the
 *  Voices page would either hide voices the engine accepts or list
 *  voices the engine will reject at reinit time.
 *
 *  Rule (matches the docstring at `core/src/inference/voice/mod.rs`):
 *    - Chatterbox Turbo: cross-attends on (audio, transcript) →
 *      accepts any cloning voice with a non-empty transcript.
 *    - Chatterbox MTL / Qwen3-TTS: condition on the audio-derived
 *      embedding alone → accept any cloning voice regardless of
 *      transcript.
 *    - Sine voices are excluded — that engine kind is a synthetic
 *      test backend with stub audio, not a real cloning reference.
 */
/** Short, human-friendly engine name for badges. Looks up the
 *  primary `EngineCard.label` and trims the size suffix so we don't
 *  show "Chatterbox Turbo (~3.1 GB)" inside a 6-character row tag.
 *  Falls back to the raw kind string for engines we haven't enumerated
 *  in `ENGINES`. */
function engineDisplayName(kind: VoiceManifest["engine"]): string {
  const card = ENGINES.find((e) => e.voiceEngineKind === kind);
  if (!card) return kind;
  return card.label.replace(/\s*\(.*\)\s*$/, "");
}

function isVoiceCompatibleWithEngine(
  voice: VoiceManifest,
  engineKey: EngineKey,
): boolean {
  const isCloningKind =
    voice.engine === "chatterbox" ||
    voice.engine === "chatterbox_multilingual" ||
    voice.engine === "qwen3_tts";
  if (!isCloningKind) return false;
  if (engineKey === "chatterbox") {
    return voice.transcript.trim().length > 0;
  }
  if (engineKey === "chatterbox_multilingual" || engineKey === "qwen3_tts") {
    return true;
  }
  return false;
}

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
      "MIT-licensed voice cloning across 23 languages. Larger language_model than Turbo (~2 GB) — runs at ~2-3× real-time on Apple Silicon CPU. Pick when multilingual range matters; Chatterbox-Turbo is the faster English default.",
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
    label: "Qwen3-TTS Base (~6.3 GB)",
    description:
      "Apache-2.0 multilingual voice cloning (10 languages). GPU-targeted upstream — runs at ~4× real-time on Apple Silicon CPU. Pick when multilingual range matters; Chatterbox-Turbo is the faster English default.",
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
      "qwen3_tts_codec_decoder_dynamic",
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

  // Voice row activation. Two paths:
  //
  //  1. **Hot-swap.** The voice's engine matches the engine that's
  //     already loaded. We can re-encode the speaker embedding on
  //     the running TTS provider in ~100-300 ms — no LLM/STT/VAD
  //     touch, no model reload. The `setVoiceHot` Tauri command
  //     also persists `active_voice_id` so the swap survives the
  //     next reinit.
  //
  //  2. **Engine swap.** The voice targets a different engine than
  //     the one currently loaded — we can't hot-swap. Fall back to
  //     the original `activateVoice` + `reinitializeEngine` flow
  //     (atomic settings write of `tts_engine` + `active_voice_id`,
  //     then full engine rebuild). Slower (~10–20 s on Apple
  //     Silicon) but unavoidable when the engine itself changes.
  //
  // The hot path is what makes "test TTS with different voices"
  // actually fast inside one engine; the cold path keeps cross-
  // engine switches working.
  const onActivateVoice = useCallback(
    async (voice: VoiceManifest, currentEngine: TtsEngine) => {
      setBusy(voice.id);
      try {
        const targetEngine = ENGINES.find(
          (e) => e.voiceEngineKind === voice.engine,
        );
        const targetEngineValue =
          targetEngine?.ttsEngineValue ?? (voice.engine as TtsEngine);

        if (targetEngineValue === currentEngine) {
          // Same engine — hot-swap. No reinit.
          try {
            await setVoiceHot(voice.id);
          } catch (e) {
            console.warn(
              "setVoiceHot rejected, falling back to engine reinit",
              e,
            );
            // Fall back: maybe engine is in an error state, or the
            // active provider doesn't actually support cloning even
            // though the voice manifest claims it does. Going
            // through activateVoice + reinit always works.
            await activateVoice({
              ttsEngine: targetEngineValue,
              voiceId: voice.id,
            });
            try {
              await reinitializeEngine();
            } catch (reinitErr) {
              console.warn("activateVoice: reinit failed", reinitErr);
            }
          }
        } else {
          // Different engine — settings update + full reinit.
          await activateVoice({
            ttsEngine: targetEngineValue,
            voiceId: voice.id,
          });
          try {
            await reinitializeEngine();
          } catch (e) {
            console.warn("activateVoice: reinit failed", e);
          }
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

  // Preview handler. `ttsSpeak` errors when the engine isn't built
  // yet — surface that as an alert so the user understands they need
  // to load a model first. Mid-preview re-clicks barge in (the engine
  // bumps generation on every speak_text) so spamming the button is
  // safe.
  const onPreview = useCallback(async (voice: VoiceManifest) => {
    setBusy(`preview:${voice.id}`);
    try {
      await ttsSpeak(PREVIEW_PHRASE);
    } catch (e) {
      console.warn("ttsSpeak failed", e);
      alert(`Couldn't preview voice: ${String(e)}`);
    } finally {
      setBusy(null);
    }
  }, []);

  // Voice-less preview — used by the Kokoro preset section, which
  // doesn't have a per-row VoiceManifest. Same semantics as
  // `onPreview` minus the row-busy marker.
  const previewWithoutVoice = useCallback(async () => {
    try {
      await ttsSpeak(PREVIEW_PHRASE);
    } catch (e) {
      console.warn("ttsSpeak failed", e);
      alert(`Couldn't preview voice: ${String(e)}`);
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
          <>
            {state.settings.models.tts_engine === "kokoro" && (
              <KokoroPresetSection
                settings={state.settings}
                onPreview={() => previewWithoutVoice()}
                onChanged={reload}
              />
            )}
            <CloningVoicesSection
              voices={state.voices}
              activeEngine={state.settings.models.tts_engine}
              activeVoiceId={state.activeId}
              busy={busy}
              onActivateVoice={(v) =>
                onActivateVoice(v, state.settings.models.tts_engine)
              }
              onPreview={onPreview}
              onDelete={onDelete}
              onAdd={() => setShowAdd(true)}
              onImport={() => setShowImport(true)}
              onGoToModels={onGoToModels}
            />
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

/// Built-in Kokoro voice picker. Surfaced when Kokoro is the active
/// engine. The picker writes `models.tts_kokoro_voice` and triggers
/// a full reinit — Kokoro doesn't support hot-swap (its
/// `TtsProvider::set_voice` impl falls through to the trait default
/// which errors), so a preset change costs ~2-3 s of reload. Fast
/// enough that A/B testing voices is still pleasant compared to the
/// Chatterbox/Qwen3 ~10-20 s reinit.
function KokoroPresetSection({
  settings,
  onPreview,
  onChanged,
}: {
  settings: AppSettings;
  onPreview: () => void;
  onChanged: () => void;
}) {
  const current = settings.models.tts_kokoro_voice || "af_heart";
  const [busy, setBusy] = useState(false);

  const onPick = useCallback(
    async (voiceId: string) => {
      if (voiceId === current) return;
      setBusy(true);
      try {
        await updateSettings({
          ...settings,
          models: { ...settings.models, tts_kokoro_voice: voiceId },
        });
        try {
          await reinitializeEngine();
        } catch (e) {
          console.warn("Kokoro voice change: reinit failed", e);
        }
        onChanged();
      } catch (e) {
        console.error("Kokoro voice change failed", e);
        alert(`Couldn't change Kokoro voice: ${String(e)}`);
      } finally {
        setBusy(false);
      }
    },
    [current, settings, onChanged],
  );

  return (
    <section className="mb-4">
      <div className="mb-2 text-[12px] font-semibold uppercase tracking-[0.06em] text-[var(--color-text-tertiary)]">
        Kokoro voice presets
      </div>
      <div className="flex flex-col gap-2">
        {KOKORO_VOICES.map((v) => {
          const active = v.id === current;
          return (
            <div
              key={v.id}
              className={`p-3 rounded-[12px] border bg-[var(--color-surface-0)] flex items-center gap-3 ${
                active
                  ? "border-[var(--color-accent)] shadow-[0_0_0_1px_var(--color-accent)]"
                  : "border-[var(--color-hairline)]"
              }`}
            >
              <Avatar name={v.id} active={active} />
              <div className="flex-1 min-w-0">
                <div className="flex items-baseline gap-2">
                  <span className="text-[14px] font-semibold text-[var(--color-text-primary)] truncate">
                    {v.label}
                  </span>
                  {active && (
                    <span className="text-[10px] uppercase tracking-[0.06em] font-semibold text-[var(--color-accent)]">
                      Active
                    </span>
                  )}
                </div>
              </div>
              <div className="flex items-center gap-1">
                {active && (
                  <button
                    onClick={onPreview}
                    title="Preview this voice through the running engine"
                    className="px-2 py-1.5 rounded-[8px] text-[12px] text-[var(--color-text-tertiary)] hover:bg-[var(--color-accent-soft)] hover:text-[var(--color-accent)] flex items-center"
                  >
                    <PlayIcon width={13} height={13} />
                  </button>
                )}
                <button
                  onClick={() => onPick(v.id)}
                  disabled={busy || active}
                  title={
                    active
                      ? "This voice is active"
                      : "Switch to this Kokoro voice (engine reload, ~2-3 s)"
                  }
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
              </div>
            </div>
          );
        })}
      </div>
      <p className="m-0 mt-2 text-[11px] text-[var(--color-text-tertiary)]">
        Voices not yet downloaded? Open the Models page — each preset
        has its own asset id (e.g. <code>kokoro_voice_am_adam</code>).
      </p>
    </section>
  );
}

function CloningVoicesSection({
  voices,
  activeEngine,
  activeVoiceId,
  busy,
  onActivateVoice,
  onPreview,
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
  onPreview: (v: VoiceManifest) => void;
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
  const filtered = voices.filter((v) =>
    isVoiceCompatibleWithEngine(v, currentEngine.key),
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
              busy={busy === v.id || busy === `preview:${v.id}`}
              previewing={busy === `preview:${v.id}`}
              borrowed={v.engine !== currentEngine.voiceEngineKind}
              onUse={() => onActivateVoice(v)}
              onPreview={() => onPreview(v)}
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
  previewing,
  borrowed,
  onUse,
  onPreview,
  onDelete,
}: {
  voice: VoiceManifest;
  active: boolean;
  busy: boolean;
  previewing: boolean;
  /** True when this voice's manifest engine differs from the active
   *  engine — the row is "borrowed" from another section. We show a
   *  small tag so users understand why their Turbo voice is showing
   *  up under MTL. */
  borrowed: boolean;
  onUse: () => void;
  onPreview: () => void;
  onDelete: () => void;
}) {
  const sourceLabel =
    voice.source.kind === "uploaded"
      ? "Uploaded"
      : voice.source.kind === "imported_voicebox"
        ? "Voicebox"
        : "Bundled";
  const fromEngineLabel = borrowed ? engineDisplayName(voice.engine) : null;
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
          {fromEngineLabel && (
            <>
              <Dot />
              <span
                className="text-[var(--color-text-tertiary)] italic"
                title="Originally added for this engine; reusable here because all three cloning engines accept the same audio reference."
              >
                from {fromEngineLabel}
              </span>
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
          onClick={onPreview}
          disabled={busy}
          title={
            previewing
              ? "Preview playing — click again to restart"
              : "Preview this voice through the active engine"
          }
          className="px-2 py-1.5 rounded-[8px] text-[12px] text-[var(--color-text-tertiary)] hover:bg-[var(--color-accent-soft)] hover:text-[var(--color-accent)] disabled:opacity-50 flex items-center"
        >
          <PlayIcon width={13} height={13} />
        </button>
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
        {/* Bundled voices are part of a fixed read-only catalog —
            hide the trash button so users don't try to delete an
            entry the seed function would just recreate on the next
            list call. User-imported and Voicebox voices keep the
            trash button as before. */}
        {voice.source.kind !== "bundled" && (
          <button
            onClick={onDelete}
            disabled={busy}
            title="Delete voice"
            className="px-2 py-1.5 rounded-[8px] text-[12px] text-[var(--color-text-tertiary)] hover:text-[var(--color-danger)] hover:bg-[rgba(255,59,48,0.1)] disabled:opacity-50"
          >
            <TrashIcon width={14} height={14} />
          </button>
        )}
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
