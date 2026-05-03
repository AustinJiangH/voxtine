// Voices page — single home for "what comes out of the speaker."
//
// Layout:
//
//   [ Engine ]
//     A row of cards, one per supported TTS engine. Picking a
//     non-cloning engine (Kokoro / Piper) activates it directly —
//     `tts_engine` updates, `active_voice_id` clears, engine
//     reinitialises. Picking a cloning engine (Chatterbox)
//     switches the engine and unlocks the voice list below.
//
//   [ Voices ]
//     Only meaningful when a cloning engine is selected. Lists
//     every uploaded / imported voice for that engine; activating
//     one sets `active_voice_id` (the engine is already correct
//     because we set it when the engine card was picked). Add /
//     Import buttons are gated on a cloning engine being current.
//
// This page used to be cloning-only; engine selection lived on the
// Models page, which produced a confusing two-step flow ("pick the
// engine over there, then pick the voice over here, and the
// engine doesn't actually swap until you also pick a voice"). The
// merge happened so picking "Chatterbox + my-voice" is one
// decision in one place.

import { useCallback, useEffect, useState } from "react";
import {
  AppSettings,
  ModelCacheStatus,
  activateEngine,
  activateVoice,
  deleteVoice as deleteVoiceCmd,
  getActiveVoice,
  getModelCacheStatus,
  getSettings,
  listVoices,
  reinitializeEngine,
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

/// Engines surfaced in the picker. Order = display order.
///
/// `bundleAssetIds` is the list of asset ids the engine needs to
/// be considered "downloaded" — drawn from `core/model_catalog.toml`
/// via the Models page. Empty array = "no bundle, must be installed
/// manually" (Sine is a synthetic test backend that needs no
/// downloads).
/// Engines surfaced in the Voices page picker. This is a smaller
/// set than the engines voixtin-core can run — it lists the ones
/// the user can actually pick + activate from this UI today.
/// `chatterbox_multilingual` and `qwen3_tts` are valid backends in
/// core but have no card here yet (no model bundle in the
/// catalog); add them back when the bundles ship.
type EngineKey = "kokoro" | "piper" | "chatterbox";

type EngineCard = {
  key: EngineKey;
  /// Stored in `settings.models.tts_engine`. Matches the value
  /// `engine_driver::build_tts_settings` switches on.
  ttsEngineValue: string;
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
];

type LoadState =
  | { kind: "loading" }
  | {
      kind: "loaded";
      voices: VoiceManifest[];
      activeId: string | null;
      settings: AppSettings;
      cache: ModelCacheStatus;
    }
  | { kind: "error"; message: string };

export function VoicesPage() {
  const [state, setState] = useState<LoadState>({ kind: "loading" });
  const [showAdd, setShowAdd] = useState(false);
  const [showImport, setShowImport] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    let alive = true;
    Promise.all([
      listVoices(),
      getActiveVoice(),
      getSettings(),
      getModelCacheStatus(),
    ])
      .then(([voices, activeId, settings, cache]) => {
        if (!alive) return;
        setState({
          kind: "loaded",
          voices,
          activeId,
          settings,
          cache,
        });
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

  // Engine card activation. Goes through the atomic
  // `activate_engine` Tauri command so a fast double-click on two
  // different engine cards can't interleave their writes (the
  // previous flow did getSettings → updateSettings → setActiveVoice
  // as three separate commands, each with its own load/save —
  // last-write-wins on the second `save` would clobber the first
  // call's `tts_engine` write).
  const onActivateEngine = useCallback(
    async (engine: EngineCard) => {
      setBusy(`engine:${engine.key}`);
      try {
        // Non-cloning engines (Kokoro / Piper) clear the active
        // voice — they ignore `active_voice_id` and a leftover
        // value would show a stale Active badge against an
        // irrelevant cloning voice. Cloning engines keep whatever
        // voice the user picked previously.
        await activateEngine({
          ttsEngine: engine.ttsEngineValue,
          clearVoice: !engine.cloning,
        });
        try {
          await reinitializeEngine();
        } catch (e) {
          console.warn("activateEngine: reinit failed", e);
        }
        reload();
      } catch (e) {
        console.error("activateEngine failed", e);
        alert(`Couldn't activate ${engine.label}: ${String(e)}`);
      } finally {
        setBusy(null);
      }
    },
    [reload],
  );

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

  return (
    <div className="flex-1 flex justify-center overflow-y-auto p-10">
      <div className="w-full max-w-[760px] flex flex-col gap-1 pb-10">
        <header className="mb-5">
          <h2 className="m-0 mb-0.5 text-[22px] font-semibold">Voices</h2>
          <p className="m-0 text-[var(--color-text-secondary)] text-[13px]">
            Pick the speech engine and the voice it reads with. Cloning
            engines need a reference recording.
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
            <EngineSection
              cache={state.cache}
              activeEngine={state.settings.models.tts_engine}
              busy={busy}
              onActivate={onActivateEngine}
            />
            <CloningVoicesSection
              voices={state.voices}
              activeEngine={state.settings.models.tts_engine}
              activeVoiceId={state.activeId}
              busy={busy}
              onActivateVoice={onActivateVoice}
              onDelete={onDelete}
              onAdd={() => setShowAdd(true)}
              onImport={() => setShowImport(true)}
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

function EngineSection({
  cache,
  activeEngine,
  busy,
  onActivate,
}: {
  cache: ModelCacheStatus;
  activeEngine: string;
  busy: string | null;
  onActivate: (engine: EngineCard) => void;
}) {
  const presentIds = new Set(
    cache.required.filter((a) => a.present).map((a) => a.id),
  );
  const downloadedEngines = ENGINES.filter((e) =>
    e.bundleAssetIds.every((id) => presentIds.has(id)),
  );
  // Selected = the dropdown's draft value. Defaults to whatever's
  // currently persisted (so "what the engine is running" is the
  // first thing the user sees) and falls back to the first
  // downloaded engine if the persisted setting refers to something
  // we don't have on disk anymore.
  const initialSelected =
    downloadedEngines.find((e) => e.ttsEngineValue === activeEngine) ??
    downloadedEngines[0] ??
    null;
  const [selectedKey, setSelectedKey] = useState<EngineKey | null>(
    initialSelected?.key ?? null,
  );
  // Keep the dropdown in sync if the persisted engine changes
  // out-of-band (e.g. the user activated a voice, which writes
  // tts_engine to match the voice's engine).
  useEffect(() => {
    const match = downloadedEngines.find(
      (e) => e.ttsEngineValue === activeEngine,
    );
    if (match) setSelectedKey(match.key);
  }, [activeEngine, downloadedEngines]);

  if (downloadedEngines.length === 0) {
    return (
      <section className="mb-6">
        <div className="mb-2 text-[12px] font-semibold uppercase tracking-[0.06em] text-[var(--color-text-tertiary)]">
          Engine
        </div>
        <div className="rounded-[8px] border border-[var(--color-hairline)] bg-[var(--color-surface-0)] px-3 py-3 text-[13px] text-[var(--color-text-secondary)]">
          No TTS engines downloaded yet. Install one on the{" "}
          <span className="font-semibold text-[var(--color-text-primary)]">
            Models
          </span>{" "}
          page to get started.
        </div>
      </section>
    );
  }

  const selected =
    downloadedEngines.find((e) => e.key === selectedKey) ??
    downloadedEngines[0];
  const isActive = selected.ttsEngineValue === activeEngine;
  const isBusy = busy === `engine:${selected.key}`;

  return (
    <section className="mb-6">
      <div className="mb-2 text-[12px] font-semibold uppercase tracking-[0.06em] text-[var(--color-text-tertiary)]">
        Engine
      </div>
      <div className="rounded-[8px] border border-[var(--color-hairline)] bg-[var(--color-surface-0)] p-3 flex flex-col gap-2.5">
        <div className="flex items-center gap-2">
          <select
            value={selected.key}
            onChange={(e) => setSelectedKey(e.target.value as EngineKey)}
            className="flex-1 px-3 py-2 rounded-[8px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[13px] text-[var(--color-text-primary)] focus:border-[var(--color-accent)] focus:outline-none focus:ring-2 focus:ring-[var(--color-accent-soft)] transition-[border-color,box-shadow] duration-150"
          >
            {downloadedEngines.map((engine) => (
              <option key={engine.key} value={engine.key}>
                {engine.label}
                {engine.cloning ? " — cloning" : ""}
                {engine.ttsEngineValue === activeEngine ? "  •  active" : ""}
              </option>
            ))}
          </select>
          {isActive ? (
            <span className="shrink-0 text-[11px] font-medium text-[var(--color-ok)] inline-flex items-center gap-1">
              <CheckIcon width={12} height={12} />
              Active
            </span>
          ) : (
            <button
              onClick={() => onActivate(selected)}
              disabled={isBusy}
              className="shrink-0 px-3 py-1.5 rounded-[8px] bg-[var(--color-accent)] text-white text-[12px] font-medium hover:bg-[var(--color-accent-hover)] disabled:opacity-50"
            >
              {isBusy ? "Activating…" : "Use"}
            </button>
          )}
        </div>
        <p className="m-0 text-[12px] text-[var(--color-text-secondary)] leading-snug">
          {selected.description}
        </p>
      </div>
    </section>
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
}: {
  voices: VoiceManifest[];
  activeEngine: string;
  activeVoiceId: string | null;
  busy: string | null;
  onActivateVoice: (v: VoiceManifest) => void;
  onDelete: (v: VoiceManifest) => void;
  onAdd: () => void;
  onImport: () => void;
}) {
  // Find the cloning engine matching the persisted tts_engine, if
  // any. Non-cloning engines (kokoro/piper) — or no match at all —
  // hide the voice list entirely; there's nothing useful to do.
  const currentEngine = ENGINES.find(
    (e) => e.cloning && e.ttsEngineValue === activeEngine,
  );
  if (!currentEngine || !currentEngine.voiceEngineKind) {
    return null;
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
