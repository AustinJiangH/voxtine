import { useEffect, useState } from "react";
import { useEngineCtx } from "../../hooks/EngineProvider";
import {
  AppSettings,
  ModelAssetStatus,
  ModelCacheStatus,
  ModelDownloadProgress,
  ModelSettings,
  deleteModelAssets,
  downloadModelAssets,
  getModelCacheStatus,
  getSettings,
  listenModelDownloadProgress,
  openModelsDir,
  reinitializeEngine,
  updateSettings,
} from "../../lib/tauri";
import { GlassSelect, GlassTooltip } from "../ui/GlassControls";

type ModelChoice = {
  id: string;
  label: string;
  selectLabel: string;
  description: string;
  traits: string[];
  assetIds: string[];
  settings: Partial<AppSettings["models"]>;
};

const STT_CHOICES: ModelChoice[] = [
  {
    id: "whisper-base-en-ggml",
    label: "Whisper base.en (GGML, Metal + ANE)",
    selectLabel: "Whisper base.en — fastest, GGML + Metal + ANE",
    description:
      "Smallest English-only Whisper. Encoder runs on the Apple Neural Engine via the .mlmodelc companion (~3× faster than Metal); decoder runs on Apple Silicon GPU via whisper.cpp + Metal with flash-attention. Best default on Apple Silicon.",
    traits: ["Fastest", "English", "ANE encoder", "Metal decoder"],
    // Includes the .mlmodelc.zip ANE encoder companion: the backend
    // marks it `required: true` whenever this GGML is selected, so
    // the bundle's "Active" badge mirrors the engine's startup gate
    // (`required_all_present`). Without this, users could see
    // "Active" while the engine refuses to boot.
    assetIds: ["whisper_ggml", "whisper_ggml_coreml", "silero_vad"],
    settings: { stt: "whisper-ggml/ggml-base.en.bin", vad: "" },
  },
  {
    id: "whisper-large-v3-turbo-ggml",
    label: "Whisper large-v3-turbo (GGML, Metal + ANE)",
    selectLabel:
      "Whisper large-v3-turbo — accurate, multilingual, GGML + Metal + ANE",
    description:
      "Distilled large-v3 (1.6 GB GGML). Near-large accuracy, multilingual + accented English. Encoder on the Apple Neural Engine (~3× faster than Metal), decoder on Apple Silicon GPU. Pick this on a powerful machine.",
    traits: ["Accurate", "Multilingual", "ANE encoder", "Metal decoder"],
    assetIds: ["whisper_ltv_ggml", "whisper_ltv_ggml_coreml", "silero_vad"],
    settings: { stt: "whisper-ggml/ggml-large-v3-turbo.bin", vad: "" },
  },
  {
    id: "whisper-base-en",
    label: "Whisper base.en (ONNX, fallback)",
    selectLabel: "Whisper base.en — fast, ONNX (CoreML EP)",
    description:
      "ONNX variant of base.en. Encoder runs on the ANE via ORT's CoreML execution provider; decoder on CPU. Use as a fallback if whisper.cpp misbehaves on this machine.",
    traits: ["Fast", "English", "ANE encoder"],
    assetIds: [
      "whisper_encoder",
      "whisper_decoder",
      "whisper_tokenizer",
      "whisper_preprocessor",
      "whisper_config",
      "whisper_generation_config",
      "silero_vad",
    ],
    settings: { stt: "whisper-base.en", vad: "" },
  },
  {
    id: "whisper-large-v3-turbo",
    label: "Whisper large-v3-turbo (ONNX, fallback)",
    selectLabel: "Whisper large-v3-turbo — accurate, ONNX (CoreML EP)",
    description:
      "ONNX large-v3-turbo. Encoder on ANE, decoder on CPU. Fallback when whisper.cpp's GGML variant isn't viable.",
    traits: ["Accurate", "Multilingual", "ANE encoder"],
    assetIds: [
      "whisper_ltv_encoder",
      "whisper_ltv_decoder",
      "whisper_ltv_tokenizer",
      "whisper_ltv_preprocessor",
      "whisper_ltv_config",
      "whisper_ltv_gen_config",
      "silero_vad",
    ],
    settings: { stt: "whisper-large-v3-turbo", vad: "" },
  },
];

const LLM_CHOICES: ModelChoice[] = [
  {
    id: "qwen3-4b",
    label: "Qwen3 4B",
    selectLabel: "Qwen3 4B — small, tool-capable",
    description:
      "Good balance of speed and tool-use quality on CPU. Best pick for real-time voice response on mid-range hardware.",
    traits: ["Small", "Tool-capable", "CPU"],
    assetIds: ["qwen3_4b_gguf"],
    settings: { llm: "llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf" },
  },
  {
    id: "qwen3-8b",
    label: "Qwen3 8B",
    selectLabel: "Qwen3 8B — better reasoning",
    description:
      "Stronger reasoning and instruction following than 4B. Comfortable on 16 GB RAM. Noticeably slower on CPU.",
    traits: ["Better reasoning", "16 GB RAM", "Slower"],
    assetIds: ["qwen3_8b_gguf"],
    settings: { llm: "llm/Qwen3-8B-Q4_K_M.gguf" },
  },
  {
    id: "qwen3-30b-a3b",
    label: "Qwen3 30B-A3B",
    selectLabel: "Qwen3 30B-A3B — MoE, fast inference",
    description:
      "Mixture-of-Experts with 3B active parameters. Full 30B quality at the inference cost of a ~3B dense model. Best quality-per-token for voice use.",
    traits: ["MoE", "3B active", "32 GB RAM"],
    assetIds: ["qwen3_30b_a3b_gguf"],
    settings: { llm: "llm/Qwen3-30B-A3B-Q4_K_M.gguf" },
  },
  {
    id: "qwen3-32b",
    label: "Qwen3 32B",
    selectLabel: "Qwen3 32B — highest quality",
    description:
      "Dense 32B model. Best overall quality but requires 32+ GB RAM and a fast CPU or GPU. Expect slower voice response.",
    traits: ["Highest quality", "32 GB RAM", "Slow on CPU"],
    assetIds: ["qwen3_32b_gguf"],
    settings: { llm: "llm/Qwen3-32B-Q4_K_M.gguf" },
  },
];

const TTS_CHOICES: ModelChoice[] = [
  {
    id: "kokoro",
    label: "Kokoro 82M",
    selectLabel: "Kokoro 82M — natural English voice",
    description:
      "High-quality English TTS at a moderate CPU cost. Downloads the model and the af_heart voice. Best default choice.",
    traits: ["Natural", "English", "Moderate CPU"],
    assetIds: ["kokoro_model", "kokoro_voice_af_heart"],
    settings: {
      tts_engine: "kokoro",
      tts_kokoro: "kokoro/model_quantized.onnx",
    },
  },
  {
    id: "chatterbox",
    label: "Chatterbox Turbo (~3.1 GB)",
    selectLabel: "Chatterbox Turbo — voice cloning, English",
    description:
      "MIT-licensed English voice cloning. ~3.1 GB total — each ONNX graph ships with a separate `.onnx_data` weight file that ORT auto-loads when present. After downloading, go to Voices to add a reference recording and activate Chatterbox.",
    traits: ["Voice cloning", "English", "MIT", "3.1 GB"],
    // The four ONNX graphs each ship as a `.onnx` (graph metadata,
    // ~1-2 MB) plus an `.onnx_data` sidecar (the actual tensor
    // weights, hundreds of MB to >1 GB). Without the sidecar files,
    // ORT can load the graph but every weight tensor is empty —
    // model produces noise. Listing both halves of each pair here
    // is what makes the bundle's "Active" badge actually mean
    // "model can run".
    assetIds: [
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
    settings: { tts_engine: "chatterbox" },
  },
  {
    id: "piper",
    label: "Piper Ukrainian medium",
    selectLabel: "Piper medium — fast, lightweight",
    description:
      "Fast legacy voice path. Lower quality than Kokoro, but quick to load and useful on weaker CPUs.",
    traits: ["Fast", "Lightweight", "Legacy"],
    assetIds: ["piper_voice", "piper_voice_config"],
    settings: {
      tts_engine: "piper",
      tts_piper: "piper/uk_UA-ukrainian_tts-medium/voice.onnx",
    },
  },
];

// Build a static asset-id → sectionId map for routing progress events.
//
// All three sections (STT / LLM / TTS) live on this page — Models is
// the single home for "what files are on disk." For STT and LLM,
// Apply both downloads files AND switches the engine to that
// bundle. For TTS, Apply ONLY downloads — engine + voice selection
// happens on the Voices page (which scopes itself to whatever's
// been downloaded here). Keeps the two responsibilities clean:
// Models = installation, Voices = selection.
const ALL_SECTION_CONFIGS = [
  { sectionId: "stt", sectionLabel: "STT", label: "Speech to text", choices: STT_CHOICES },
  { sectionId: "llm", sectionLabel: "LLM", label: "Assistant", choices: LLM_CHOICES },
  { sectionId: "tts", sectionLabel: "TTS", label: "Text to speech", choices: TTS_CHOICES },
] as const;

/// Sections whose Apply button only downloads files (doesn't write
/// the bundle's `settings` patch or trigger an engine reinit).
/// TTS engine selection lives on the Voices page; the Models page
/// just gets the bytes onto disk.
const DOWNLOAD_ONLY_SECTIONS = new Set<string>(["tts"]);

const ASSET_SECTION_MAP = new Map<string, string>();
ALL_SECTION_CONFIGS.forEach(({ sectionId, choices }) => {
  choices.forEach((choice) => {
    choice.assetIds.forEach((id) => ASSET_SECTION_MAP.set(id, sectionId));
  });
});

type LoadState =
  | { kind: "loading" }
  | { kind: "loaded"; settings: AppSettings; cache: ModelCacheStatus }
  | { kind: "error"; message: string };

export function ModelDownloadPage() {
  const { engine, conversation, modelGate } = useEngineCtx();
  const [state, setState] = useState<LoadState>({ kind: "loading" });
  const [sttId, setSttId] = useState(STT_CHOICES[0].id);
  const [llmId, setLlmId] = useState(LLM_CHOICES[0].id);
  const [ttsId, setTtsId] = useState(TTS_CHOICES[0].id);
  // Multiple sections can download simultaneously.
  const [downloadingSections, setDownloadingSections] = useState<Set<string>>(
    new Set(),
  );
  const [sectionProgress, setSectionProgress] = useState<
    Record<string, ModelDownloadProgress>
  >({});
  const [sectionError, setSectionError] = useState<Record<string, string>>({});
  const [deleteError, setDeleteError] = useState("");

  useEffect(() => {
    let alive = true;
    let stopProgress: (() => void) | null = null;

    Promise.all([getSettings(), getModelCacheStatus()])
      .then(([settings, cache]) => {
        if (!alive) return;
        setState({ kind: "loaded", settings, cache });
        setSttId(choiceFromSetting(STT_CHOICES, settings.models.stt));
        setLlmId(choiceFromSetting(LLM_CHOICES, settings.models.llm));
        setTtsId(choiceFromSetting(TTS_CHOICES, settings.models.tts_engine));
      })
      .catch((e) => alive && setState({ kind: "error", message: String(e) }));

    listenModelDownloadProgress((p) => {
      if (!alive) return;
      const sid = ASSET_SECTION_MAP.get(p.id);
      if (sid) setSectionProgress((prev) => ({ ...prev, [sid]: p }));
    }).then((unlisten) => {
      if (alive) stopProgress = unlisten;
      else unlisten();
    });

    return () => {
      alive = false;
      stopProgress?.();
    };
  }, []);

  if (state.kind === "loading") {
    return (
      <PageShell>
        <PageHeader anyPresent={false} onDeleteAll={() => {}} />
      </PageShell>
    );
  }

  if (state.kind === "error") {
    return (
      <PageShell>
        <PageHeader anyPresent={false} onDeleteAll={() => {}} />
        <p className="m-0 text-[13px] text-[var(--color-danger)]">
          {state.message}
        </p>
      </PageShell>
    );
  }

  const assetsById = new Map(state.cache.required.map((a) => [a.id, a]));
  const anyPresent = state.cache.required.some((a) => a.present);

  // Apply choice: download missing files then write settings.
  // Uses fresh getSettings() to avoid stale-closure races when multiple
  // sections download in parallel.
  const clearSectionProgress = (sectionId: string) =>
    setSectionProgress((prev) => {
      const next = { ...prev };
      delete next[sectionId];
      return next;
    });

  const applyChoice = async (sectionId: string, choice: ModelChoice) => {
    if (downloadingSections.has(sectionId)) return;
    setDownloadingSections((prev) => new Set([...prev, sectionId]));
    setSectionError((prev) => ({ ...prev, [sectionId]: "" }));
    clearSectionProgress(sectionId); // discard any stale bar from last run
    try {
      const freshCache = await getModelCacheStatus();
      const freshById = new Map(freshCache.required.map((a) => [a.id, a]));
      const missing = choice.assetIds.filter(
        (id) => !freshById.get(id)?.present,
      );
      if (missing.length > 0) {
        const cache = await downloadModelAssets(missing);
        setState((prev) =>
          prev.kind === "loaded" ? { ...prev, cache } : prev,
        );
        // Clear the bar as soon as download finishes — the button stays
        // busy (applying settings / initializing engine) but the
        // progress bar itself is no longer meaningful.
        clearSectionProgress(sectionId);
      }
      // Download-only sections (TTS today) just want files on disk;
      // engine activation happens elsewhere (Voices page). Skip
      // settings persistence + engine reinit for those, but still
      // refresh the cache state so the bundle's "Downloaded"
      // affordance flips immediately.
      if (DOWNLOAD_ONLY_SECTIONS.has(sectionId)) {
        const finalCache = await getModelCacheStatus();
        setState((prev) =>
          prev.kind === "loaded" ? { ...prev, cache: finalCache } : prev,
        );
        await modelGate.refresh();
        return;
      }

      const current = await getSettings();
      const next: AppSettings = {
        ...current,
        models: { ...current.models, ...choice.settings },
      };
      await updateSettings(next);
      const finalCache = await getModelCacheStatus();
      setState((prev) =>
        prev.kind === "loaded"
          ? { ...prev, settings: next, cache: finalCache }
          : prev,
      );
      // Keep the EngineProvider's gate state in sync. AutoInit reads
      // the gate's `requiredAllPresent`; without this refresh the
      // engine won't auto-warm even though the missing model just
      // landed on disk.
      await modelGate.refresh();
      // Apply the new model choice to the engine. If nothing is
      // running yet, do a cold initialize. Otherwise reinitialize.
      const status = conversation.status.kind;
      if (status === "uninitialized" || status === "error") {
        await engine.initialize({});
      } else {
        await reinitializeEngine();
      }
    } catch (e) {
      setSectionError((prev) => ({ ...prev, [sectionId]: String(e) }));
    } finally {
      setDownloadingSections((prev) => {
        const next = new Set(prev);
        next.delete(sectionId);
        return next;
      });
      clearSectionProgress(sectionId);
    }
  };

  const handleDeleteBundle = async (assetIds: string[]) => {
    setDeleteError("");
    try {
      const cache = await deleteModelAssets(assetIds);
      setState((prev) =>
        prev.kind === "loaded" ? { ...prev, cache } : prev,
      );
      // Drop any stale download-progress bars + section-error
      // strings for the deleted assets so the panel doesn't keep
      // showing "100% — done" next to a now-missing model.
      const deletedSectionIds = new Set(
        assetIds
          .map((id) => ASSET_SECTION_MAP.get(id))
          .filter((s): s is string => !!s),
      );
      if (deletedSectionIds.size > 0) {
        setSectionProgress((prev) => {
          const next = { ...prev };
          for (const sid of deletedSectionIds) delete next[sid];
          return next;
        });
        setSectionError((prev) => {
          const next = { ...prev };
          for (const sid of deletedSectionIds) delete next[sid];
          return next;
        });
      }
      // Refresh the EngineProvider's gate. Deleting a required
      // model flips `requiredAllPresent` to false, which the Apply
      // banner reads to disable its button — without this refresh
      // the banner stays green and the user could click Apply on a
      // broken setup.
      await modelGate.refresh();
    } catch (e) {
      setDeleteError(String(e));
    }
  };

  const handleDeleteAll = async () => {
    if (
      !window.confirm(
        "Delete all downloaded model files? You will need to re-download them.",
      )
    )
      return;
    const presentIds = state.cache.required
      .filter((a) => a.present)
      .map((a) => a.id);
    await handleDeleteBundle(presentIds);
  };

  const selectionState: Record<string, string> = {
    stt: sttId,
    llm: llmId,
    tts: ttsId,
  };
  const setters: Record<string, (v: string) => void> = {
    stt: setSttId,
    llm: setLlmId,
    tts: setTtsId,
  };

  // Bundles with at least one file on disk — shown in the Downloaded
  // section.
  const downloadedBundles = ALL_SECTION_CONFIGS.flatMap(
    ({ sectionLabel, choices }) =>
      (choices as ModelChoice[]).flatMap((choice) => {
        const presentAssets = choice.assetIds
          .map((id) => assetsById.get(id))
          .filter((a): a is ModelAssetStatus => !!a && a.present);
        if (presentAssets.length === 0) return [];
        return [
          {
            choice,
            sectionLabel: sectionLabel as string,
            presentCount: presentAssets.length,
            totalCount: choice.assetIds.length,
            totalBytes: presentAssets.reduce(
              (s, a) => s + (a.size_bytes ?? 0),
              0,
            ),
          },
        ];
      }),
  );

  return (
    <PageShell>
      <PageHeader anyPresent={anyPresent} onDeleteAll={handleDeleteAll} />

      <div className="mb-4 flex items-center gap-2">
        <GlassTooltip content={state.cache.root}>
          <div className="min-w-0 flex-1 truncate text-[12px] text-[var(--color-text-tertiary)]">
            {state.cache.root}
          </div>
        </GlassTooltip>
        <button
          onClick={() => openModelsDir()}
          className="shrink-0 rounded-[6px] border border-[var(--color-hairline)] px-2.5 py-1 text-[11px] text-[var(--color-text-secondary)] hover:border-[var(--color-accent)] hover:text-[var(--color-accent)]"
        >
          Show in Finder
        </button>
      </div>

      <div className="grid gap-3">
        {ALL_SECTION_CONFIGS.map(({ sectionId, label, choices }) => {
          const value = selectionState[sectionId];
          const choice = mustFind(choices as ModelChoice[], value);
          const isActive =
            isChoiceActive(choice, state.settings.models);
          const missingCount = choice.assetIds.filter(
            (id) => !assetsById.get(id)?.present,
          ).length;
          const downloading = downloadingSections.has(sectionId);

          return (
            <ChoicePanel
              key={sectionId}
              label={label}
              value={value}
              choices={choices as ModelChoice[]}
              missingCount={missingCount}
              isActive={isActive}
              downloadOnly={DOWNLOAD_ONLY_SECTIONS.has(sectionId)}
              downloading={downloading}
              progress={sectionProgress[sectionId] ?? null}
              error={sectionError[sectionId] ?? ""}
              onChange={setters[sectionId]}
              onApply={() => applyChoice(sectionId, choice)}
            />
          );
        })}
      </div>

      {deleteError && (
        <p className="mt-3 m-0 text-[12px] text-[var(--color-danger)]">
          Delete failed: {deleteError}
        </p>
      )}

      {downloadedBundles.length > 0 && (
        <section className="mt-5">
          <div className="mb-2 text-[12px] font-semibold uppercase tracking-[0.06em] text-[var(--color-text-tertiary)]">
            Downloaded
          </div>
          <div className="rounded-[8px] border border-[var(--color-hairline)] bg-[var(--color-surface-0)]">
            {downloadedBundles.map(
              ({ choice, sectionLabel, presentCount, totalCount, totalBytes }, idx) => (
                <div
                  key={choice.id}
                  className={`flex items-center gap-3 px-3 py-2.5 ${
                    idx < downloadedBundles.length - 1
                      ? "border-b border-[var(--color-hairline)]"
                      : ""
                  }`}
                >
                  <span className="min-w-0 flex-1 truncate text-[13px] font-medium">
                    {choice.label}
                  </span>
                  <span className="shrink-0 rounded-[4px] bg-[var(--color-hairline)] px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-[var(--color-text-tertiary)]">
                    {sectionLabel}
                  </span>
                  {presentCount < totalCount ? (
                    <span className="shrink-0 text-[12px] text-[var(--color-warn)]">
                      {presentCount}/{totalCount} files
                    </span>
                  ) : (
                    <span className="shrink-0 text-[12px] text-[var(--color-text-tertiary)]">
                      {formatBytes(totalBytes)}
                    </span>
                  )}
                  <button
                    onClick={() => handleDeleteBundle(choice.assetIds)}
                    className="shrink-0 rounded-[6px] border border-[var(--color-hairline)] px-2.5 py-1 text-[11px] text-[var(--color-danger)] hover:border-[var(--color-danger)] hover:bg-[var(--color-danger)]/10"
                  >
                    Delete
                  </button>
                </div>
              ),
            )}
          </div>
        </section>
      )}
    </PageShell>
  );
}

function ChoicePanel({
  label,
  value,
  choices,
  missingCount,
  isActive,
  downloadOnly,
  downloading,
  progress,
  error,
  onChange,
  onApply,
}: {
  label: string;
  value: string;
  choices: ModelChoice[];
  missingCount: number;
  isActive: boolean;
  /// True for sections whose Apply only downloads — no settings
  /// patch, no engine reinit. Suppresses the "Active" badge (engine
  /// status is meaningful elsewhere) and changes the post-download
  /// button label so it doesn't claim to "Use" the choice.
  downloadOnly: boolean;
  downloading: boolean;
  progress: ModelDownloadProgress | null;
  error: string;
  onChange: (v: string) => void;
  onApply: () => void;
}) {
  const choice = mustFind(choices, value);
  const fullyDownloaded = missingCount === 0;
  const showActiveBadge = !downloadOnly && isActive && fullyDownloaded;
  const showDownloadedBadge = downloadOnly && fullyDownloaded;

  return (
    <section className="rounded-[8px] border border-[var(--color-hairline)] bg-[var(--color-surface-0)] p-3">
      <div className="flex items-center gap-2">
        <div className="shrink-0 text-[12px] font-semibold uppercase tracking-[0.06em] text-[var(--color-text-tertiary)]">
          {label}
        </div>
        <div className="min-w-0 flex-1">
          <GlassSelect
            value={value}
            onChange={onChange}
            options={choices.map((item) => ({
              value: item.id,
              label: item.selectLabel,
            }))}
          />
        </div>
        {showActiveBadge ? (
          <span className="shrink-0 text-[11px] font-medium text-[var(--color-ok)]">
            Active
          </span>
        ) : showDownloadedBadge ? (
          // TTS bundles surface as "Downloaded" rather than "Active"
          // here — picking the engine to actually run lives on the
          // Voices page. Bare label, no button: the bytes are on disk
          // and there's nothing more to do from this page.
          <span className="shrink-0 text-[11px] font-medium text-[var(--color-text-tertiary)]">
            Downloaded
          </span>
        ) : (
          <button
            onClick={onApply}
            disabled={downloading}
            className="shrink-0 rounded-[6px] bg-[var(--color-accent)] px-3 py-1.5 text-[12px] font-medium text-white hover:bg-[var(--color-accent-hover)] disabled:opacity-50"
            title={
              downloadOnly
                ? "Download the files for this choice (engine activation lives on the Voices page)"
                : isActive && missingCount > 0
                  ? "Selected — but files are missing. Click to download."
                  : missingCount > 0
                    ? "Download the files for this choice"
                    : "Switch to this choice"
            }
          >
            {downloading
              ? "Downloading…"
              : missingCount > 0
                ? downloadOnly
                  ? `Download (${missingCount} missing)`
                  : isActive
                    ? `Download (${missingCount} missing)`
                    : "Download"
                : downloadOnly
                  ? "Download"
                  : "Use"}
          </button>
        )}
      </div>

      <p className="m-0 mt-2 text-[13px] leading-snug text-[var(--color-text-secondary)]">
        {choice.description}
      </p>
      <div className="mt-2 flex flex-wrap gap-1.5">
        {choice.traits.map((trait) => (
          <span
            key={trait}
            className="rounded-[6px] border border-[var(--color-hairline)] px-2 py-0.5 text-[11px] text-[var(--color-text-secondary)]"
          >
            {trait}
          </span>
        ))}
      </div>

      {downloading && (
        <div className="mt-3">
          <div className="h-1.5 overflow-hidden rounded-[999px] bg-[var(--color-hairline)]">
            <div
              className="h-full rounded-[999px] bg-[var(--color-accent)] transition-[width] duration-200"
              style={{
                width: progress
                  ? `${Math.round(
                      progress.bytesTotal > 0
                        ? (progress.bytesDownloaded / progress.bytesTotal) * 100
                        : (progress.completed / Math.max(progress.total, 1)) * 100,
                    )}%`
                  : "0%",
              }}
            />
          </div>
          <p className="m-0 mt-1 text-[12px] text-[var(--color-text-secondary)]">
            {progress ? (
              <>
                {progress.state}: {progress.label}
                {progress.bytesTotal > 0 && (
                  <span className="ml-2 text-[var(--color-text-tertiary)]">
                    {formatBytes(progress.bytesDownloaded)} /{" "}
                    {formatBytes(progress.bytesTotal)}
                  </span>
                )}
              </>
            ) : (
              "Starting download…"
            )}
          </p>
        </div>
      )}

      {error && (
        <p className="m-0 mt-2 text-[12px] text-[var(--color-danger)]">
          {error}
        </p>
      )}
    </section>
  );
}

function PageShell({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex-1 overflow-y-auto p-10">
      <div className="mx-auto flex w-full max-w-[720px] flex-col pb-10">
        {children}
      </div>
    </div>
  );
}

function PageHeader({
  anyPresent,
  onDeleteAll,
}: {
  anyPresent: boolean;
  onDeleteAll: () => void;
}) {
  return (
    <div className="mb-5 flex items-start justify-between gap-4">
      <header>
        <h2 className="m-0 mb-0.5 text-[22px] font-semibold">Models</h2>
        <p className="m-0 text-[13px] text-[var(--color-text-secondary)]">
          Download and activate models for each pipeline stage.
        </p>
      </header>
      {anyPresent && (
        <button
          onClick={onDeleteAll}
          className="mt-1 shrink-0 rounded-[6px] border border-[var(--color-hairline)] px-3 py-1.5 text-[12px] text-[var(--color-danger)] hover:border-[var(--color-danger)] hover:bg-[var(--color-danger)]/10"
        >
          Delete all
        </button>
      )}
    </div>
  );
}

function mustFind(choices: ModelChoice[], id: string): ModelChoice {
  return choices.find((c) => c.id === id) ?? choices[0];
}

function choiceFromSetting(choices: ModelChoice[], setting: string): string {
  return (
    choices.find((c) =>
      Object.values(c.settings).some((v) => v === setting),
    )?.id ?? choices[0].id
  );
}

function isChoiceActive(choice: ModelChoice, models: ModelSettings): boolean {
  return Object.entries(choice.settings).every(
    ([k, v]) => models[k as keyof ModelSettings] === v,
  );
}

function formatBytes(bytes: number): string {
  if (bytes === 0) return "—";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  if (bytes < 1024 * 1024 * 1024)
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}
