// Models page. Single home for "what files are on disk and which
// bundle is active per pipeline stage." Three sections (STT / LLM /
// TTS) each render a `ChoicePanel`; the catalog data + helpers live
// in `./catalog.ts`, the panel + tag styling lives in
// `./ChoicePanel.tsx`. This file orchestrates: load state, parallel
// downloads, progress event routing, deletion, and the Downloaded
// summary at the bottom.

import { useEffect, useState } from "react";
import { useEngineCtx } from "../../hooks/EngineProvider";
import {
  AppSettings,
  ENGINE_STATUS_KIND,
  ModelAssetStatus,
  ModelCacheStatus,
  ModelDownloadProgress,
  type TtsEngine,
  type VoiceEngineKind,
  deleteModelAssets,
  downloadModelAssets,
  getModelCacheStatus,
  getSettings,
  listVoices,
  listenModelDownloadProgress,
  openModelsDir,
  reinitializeEngine,
  updateSettings,
} from "../../lib/tauri";
import { GlassTooltip } from "../ui/GlassControls";
import {
  ALL_SECTION_CONFIGS,
  ASSET_SECTION_MAP,
  DOWNLOAD_ONLY_SECTIONS,
  LLM_CHOICES,
  STT_CHOICES,
  TTS_CHOICES,
  choiceFromSetting,
  formatBytes,
  isChoiceActive,
  mustFind,
  type ModelChoice,
  type SectionId,
} from "./catalog";
import { ChoicePanel } from "./ChoicePanel";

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
  const [downloadingSections, setDownloadingSections] = useState<Set<SectionId>>(
    new Set(),
  );
  const [sectionProgress, setSectionProgress] = useState<
    Partial<Record<SectionId, ModelDownloadProgress>>
  >({});
  const [sectionError, setSectionError] = useState<Partial<Record<SectionId, string>>>({});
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
        <PageHeader />
      </PageShell>
    );
  }

  if (state.kind === "error") {
    return (
      <PageShell>
        <PageHeader />
        <p className="m-0 text-[13px] text-[var(--color-danger)]">
          {state.message}
        </p>
      </PageShell>
    );
  }

  const assetsById = new Map(state.cache.required.map((a) => [a.id, a]));
  const anyPresent = state.cache.required.some((a) => a.present);

  const clearSectionProgress = (sectionId: SectionId) =>
    setSectionProgress((prev) => {
      const next = { ...prev };
      delete next[sectionId];
      return next;
    });

  // Apply choice: download missing files then write settings.
  // Uses fresh getSettings() to avoid stale-closure races when
  // multiple sections download in parallel.
  const applyChoice = async (sectionId: SectionId, choice: ModelChoice) => {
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
        // Clear the bar as soon as download finishes — the button
        // stays busy (applying settings / initializing engine) but
        // the progress bar itself is no longer meaningful.
        clearSectionProgress(sectionId);
      }
      // Download-only sections (none today) just want files on disk;
      // engine activation happens elsewhere. Skip settings persistence
      // + engine reinit but still refresh the cache state so the
      // bundle's "Downloaded" affordance flips immediately.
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
      // When the TTS engine actually changes, repick the active
      // voice so the new engine doesn't boot with a stale id
      // pointing at a different engine kind's voice (which the
      // backend would silently drop, leaving cloning engines to
      // error with "needs a reference voice"). Cloning engines pick
      // the most recent matching voice in the library; non-cloning
      // engines (Kokoro / Piper) clear the field. Re-applying the
      // same engine card is a no-op so a user's explicit Voices-
      // page pick isn't disturbed by an idempotent click.
      if (
        sectionId === "tts" &&
        choice.settings.tts_engine &&
        choice.settings.tts_engine !== current.models.tts_engine
      ) {
        next.active_voice_id = await pickVoiceForTtsEngine(
          choice.settings.tts_engine,
        );
      }
      await updateSettings(next);
      const finalCache = await getModelCacheStatus();
      setState((prev) =>
        prev.kind === "loaded"
          ? { ...prev, settings: next, cache: finalCache }
          : prev,
      );
      // Keep the EngineProvider's gate state in sync. AutoInit
      // reads the gate's `requiredAllPresent`; without this refresh
      // the engine won't auto-warm even though the missing model
      // just landed on disk.
      await modelGate.refresh();
      // Apply the new model choice to the engine. If nothing is
      // running yet, do a cold initialize. Otherwise reinitialize.
      const statusKind = conversation.status.kind;
      if (
        statusKind === ENGINE_STATUS_KIND.Uninitialized ||
        statusKind === ENGINE_STATUS_KIND.Error
      ) {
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
          .filter((s): s is SectionId => !!s),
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
      // banner reads to disable its button.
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

  const selectionState: Record<SectionId, string> = {
    stt: sttId,
    llm: llmId,
    tts: ttsId,
  };
  const setters: Record<SectionId, (v: string) => void> = {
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
      <PageHeader />

      <div className="grid gap-3">
        {ALL_SECTION_CONFIGS.map(({ sectionId, label, choices }) => {
          const value = selectionState[sectionId];
          const choice = mustFind(choices as ModelChoice[], value);
          const isActive = isChoiceActive(choice, state.settings.models);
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
        <section className="mt-6">
          <div className="mb-2 flex items-center gap-2">
            <span className="text-[12px] font-semibold uppercase tracking-[0.06em] text-[var(--color-text-tertiary)]">
              Downloaded
            </span>
            <GlassTooltip content={state.cache.root}>
              <div className="min-w-0 flex-1 truncate text-[11px] text-[var(--color-text-tertiary)]">
                {state.cache.root}
              </div>
            </GlassTooltip>
            <button
              onClick={() => openModelsDir()}
              className="shrink-0 rounded-[6px] border border-[var(--color-hairline)] px-2.5 py-1 text-[11px] text-[var(--color-text-secondary)] hover:border-[var(--color-accent)] hover:text-[var(--color-accent)]"
            >
              Show in Finder
            </button>
            {anyPresent && (
              <button
                onClick={handleDeleteAll}
                className="shrink-0 rounded-[6px] border border-[var(--color-hairline)] px-2.5 py-1 text-[11px] text-[var(--color-danger)] hover:border-[var(--color-danger)] hover:bg-[var(--color-danger)]/10"
              >
                Delete all
              </button>
            )}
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

function PageShell({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex-1 overflow-y-auto p-10">
      <div className="mx-auto flex w-full max-w-[720px] flex-col pb-10">
        {children}
      </div>
    </div>
  );
}

function PageHeader() {
  return (
    <header className="mb-5">
      <h2 className="m-0 mb-0.5 text-[22px] font-semibold">Models</h2>
      <p className="m-0 text-[13px] text-[var(--color-text-secondary)]">
        Download and activate models for each pipeline stage.
      </p>
    </header>
  );
}

// Maps the `tts_engine` setting to the matching
// `VoiceManifest.engine` kind for cloning engines. `null` marks
// non-cloning engines whose `active_voice_id` should be cleared
// when they become active. `Record<TtsEngine, ...>` makes the
// table exhaustive — adding a `TtsEngine` variant fails the
// type-check until this map covers it.
const TTS_ENGINE_TO_VOICE_KIND: Record<TtsEngine, VoiceEngineKind | null> = {
  "": null,
  kokoro: null,
  piper: null,
  chatterbox: "chatterbox",
  chatterbox_multilingual: "chatterbox_multilingual",
  qwen3_tts: "qwen3_tts",
  sine: "sine",
};

async function pickVoiceForTtsEngine(
  ttsEngine: TtsEngine,
): Promise<string | null> {
  const kind = TTS_ENGINE_TO_VOICE_KIND[ttsEngine];
  if (kind === null) return null;
  const voices = await listVoices();
  const matching = voices.filter((v) => v.engine === kind);
  if (matching.length === 0) return null;
  // VoiceManifest.created_at is ISO-8601 UTC; lexicographic sort
  // descending puts the newest first.
  matching.sort((a, b) => (a.created_at < b.created_at ? 1 : -1));
  return matching[0].id;
}
