// Thin wrapper around the Tauri JS API so component code doesn't
// import `@tauri-apps/api` directly. Makes mocking + future protocol
// changes (e.g. swapping Tauri commands for a WebSocket protocol if
// we ever spin up a daemon) a single-file change.

import { invoke } from "@tauri-apps/api/core";
import { listen, UnlistenFn } from "@tauri-apps/api/event";

// Engine lifecycle kinds. Mirrors Rust's `EngineStatus` variants in
// `app/src-tauri/src/engine_state.rs`. Centralized as a const so the
// six TS files that switch on `status.kind` import the names rather
// than retyping the literals.
export const ENGINE_STATUS_KIND = {
  Uninitialized: "uninitialized",
  Loading: "loading",
  Ready: "ready",
  Active: "active",
  Error: "error",
} as const;
export type EngineStatusKind =
  (typeof ENGINE_STATUS_KIND)[keyof typeof ENGINE_STATUS_KIND];

export type EngineStatus =
  | { kind: typeof ENGINE_STATUS_KIND.Uninitialized }
  | { kind: typeof ENGINE_STATUS_KIND.Loading; phase: string; pct: number }
  | { kind: typeof ENGINE_STATUS_KIND.Ready }
  | { kind: typeof ENGINE_STATUS_KIND.Active }
  | { kind: typeof ENGINE_STATUS_KIND.Error; message: string };

export type EngineConfig = {
  systemPrompt?: string;
  greeting?: string;
  fillerEnabled?: boolean;
};

// Mirrors `EngineEvent` in core/src/event.rs (serde tag = "type",
// rename_all = "snake_case"). Loose typing — we don't need to enumerate
// every variant for the proof-of-loop UI; we just stringify them in
// the event log. A typed map per variant lands when the orb + HUD
// components need it.
export type EngineEvent = {
  type: string;
  at?: number;
  // Event-specific fields are passed through as-is.
  [key: string]: unknown;
};

export async function getEngineStatus(): Promise<EngineStatus> {
  return invoke("engine_status");
}

export async function initializeEngine(config: EngineConfig): Promise<void> {
  return invoke("engine_initialize", { config });
}

export async function startConversation(): Promise<void> {
  return invoke("start_conversation");
}

export async function endConversation(): Promise<void> {
  return invoke("end_conversation");
}

export async function listenEngineStatus(
  fn: (s: EngineStatus) => void,
): Promise<UnlistenFn> {
  return listen<EngineStatus>("voxtine:status", (e) => fn(e.payload));
}

export async function listenEngineEvents(
  fn: (e: EngineEvent) => void,
): Promise<UnlistenFn> {
  return listen<EngineEvent>("voxtine:event", (e) => fn(e.payload));
}

// ---- Settings ---------------------------------------------------
//
// Persisted to <platform-config-dir>/voxtine/settings.toml. The
// engine reads these on each `initialize` call (so changes take
// effect on next initialize / app restart, not mid-session).

export type EngineSettings = {
  greeting: string;
  system_prompt: string;
  filler_enabled: boolean;
  thinking_enabled: boolean;
};

/// TTS backend selection. Wire format mirrors Rust's
/// `app/src-tauri/src/settings.rs::TtsEngine` — `Auto` rides the
/// IPC and on-disk `settings.toml` as the empty string for
/// back-compat with pre-typed installs. Adding a variant here
/// without a matching Rust arm will deserialize as Auto on the
/// backend with a warn log; keep the two lists in lockstep.
export const TTS_ENGINE = {
  Auto: "",
  Kokoro: "kokoro",
  Piper: "piper",
  Chatterbox: "chatterbox",
  ChatterboxMultilingual: "chatterbox_multilingual",
  Qwen3Tts: "qwen3_tts",
  Sine: "sine",
} as const;
export type TtsEngine = (typeof TTS_ENGINE)[keyof typeof TTS_ENGINE];

export type ModelSettings = {
  llm: string;
  stt: string;
  tts_engine: TtsEngine;
  tts_kokoro: string;
  /** Kokoro built-in voice id (e.g. `"af_heart"`, `"am_adam"`).
   *  Empty = engine default. The Voices page exposes a picker for
   *  the bundled subset; power users can set any string. */
  tts_kokoro_voice: string;
  tts_piper: string;
  vad: string;
};

/** Kokoro built-in voice presets surfaced in the Voices page picker.
 *  Order = display order. Adding more upstream voices is a matter of
 *  adding their catalog entries in `core/model_catalog.toml` and
 *  pinning the matching id here. */
export const KOKORO_VOICES = [
  { id: "af_heart", label: "af_heart — US female (default)" },
  { id: "af_bella", label: "af_bella — US female" },
  { id: "af_nova", label: "af_nova — US female" },
  { id: "am_adam", label: "am_adam — US male" },
  { id: "bf_emma", label: "bf_emma — UK female" },
  { id: "bm_george", label: "bm_george — UK male" },
] as const;
export type KokoroVoiceId = (typeof KOKORO_VOICES)[number]["id"];

export type McpServer = {
  name: string;
  command: string;
  args: string[];
  /** Environment variables to set on the spawned subprocess. */
  env: Record<string, string>;
  /** Override working directory; null/undefined = inherit. */
  working_dir: string | null;
  enabled: boolean;
};

export type McpSettings = {
  servers: McpServer[];
};

/** Developer / advanced toggles. Replaces the historical
 *  `VOXTINE_DISABLE_VPIO` and `VOXTINE_DISABLE_COREML` env vars with
 *  typed settings the engine reads on init. Defaults to all-off
 *  (everything-fast). */
export type AdvancedSettings = {
  /** macOS only: force the cpal audio backend instead of VPIO
   *  (hardware AEC). Useful for diagnosing audio-driver issues. */
  disable_vpio: boolean;
  /** macOS only: force the Whisper-ONNX encoder onto the CPU EP
   *  instead of CoreML / ANE. Useful when CoreML EP misbehaves on a
   *  specific machine. */
  disable_coreml: boolean;
};

export type AppSettings = {
  engine: EngineSettings;
  models: ModelSettings;
  mcp: McpSettings;
  advanced: AdvancedSettings;
  /** Currently-selected voice id (a key from the voice library). */
  active_voice_id: string | null;
};

export type ModelKind =
  | "llm"
  | "stt_whisper"
  | "tts_kokoro"
  | "tts_piper"
  | "tts_chatterbox"
  | "vad"
  | "other";

export type CachedModel = {
  path: string;
  kind: ModelKind;
  size_bytes: number;
};

export type ModelAssetStatus = {
  id: string;
  label: string;
  path: string;
  url: string;
  kind: ModelKind;
  /** True for assets the default engine load reads. False for
   * fallback / alternate-backend assets that are downloadable but
   * unused unless the user switches settings. AutoInit gates engine
   * startup on `required && present` only. */
  required: boolean;
  present: boolean;
  size_bytes: number | null;
};

export type ModelCacheStatus = {
  root: string;
  required: ModelAssetStatus[];
  /** True when every listed asset is on disk (including optional
   * fallback files). Surfaces a "completionist" indicator on the
   * Models page. */
  all_present: boolean;
  /** True when every asset with `required: true` is on disk. The
   * engine can boot when this is true; AutoInit gates on this. */
  required_all_present: boolean;
};

export type ModelDownloadProgress = {
  id: string;
  label: string;
  path: string;
  state: "downloading" | "skipped" | "done" | "error";
  completed: number;
  total: number;
  message: string | null;
  /** Bytes received so far (0 when unavailable). */
  bytesDownloaded: number;
  /** Total file size from Content-Length (0 when unknown). */
  bytesTotal: number;
};

export async function getSettings(): Promise<AppSettings> {
  return invoke("get_settings");
}

export async function updateSettings(settings: AppSettings): Promise<void> {
  return invoke("update_settings", { settings });
}

export async function listCachedModels(): Promise<CachedModel[]> {
  return invoke("list_cached_models");
}

export async function getModelCacheStatus(): Promise<ModelCacheStatus> {
  return invoke("model_cache_status");
}

export async function downloadDefaultModels(): Promise<ModelCacheStatus> {
  return invoke("download_default_models");
}

export async function downloadModelAssets(
  assetIds: string[],
): Promise<ModelCacheStatus> {
  return invoke("download_model_assets", { assetIds });
}

export async function deleteModelAssets(
  assetIds: string[],
): Promise<ModelCacheStatus> {
  return invoke("delete_model_assets", { assetIds });
}

export async function openModelsDir(): Promise<void> {
  return invoke("open_models_dir");
}

export async function listenModelDownloadProgress(
  fn: (p: ModelDownloadProgress) => void,
): Promise<UnlistenFn> {
  return listen<ModelDownloadProgress>("voxtine:model-download", (e) =>
    fn(e.payload),
  );
}

// ---- Voice library ---------------------------------------------
//
// All voice manifests live under `<voxtine_data_dir>/voices/<id>/`
// alongside the reference WAV. The backend owns serialization; the
// frontend just renders.

export type VoiceEngineKind =
  | "chatterbox"
  | "chatterbox_multilingual"
  | "qwen3_tts"
  | "kokoro"
  | "sine";

export type VoiceSource =
  | { kind: "uploaded" }
  | { kind: "imported_voicebox"; profile_id: string }
  | { kind: "bundled" };

export type VoiceManifest = {
  id: string;
  name: string;
  transcript: string;
  engine: VoiceEngineKind;
  language: string | null;
  source: VoiceSource;
  /** RFC-3339 / ISO-8601 UTC. */
  created_at: string;
};

export type VoiceboxProfileSummary = {
  id: string;
  name: string;
  language: string | null;
  sample_count: number;
  /** False = preset / designed / unknown profile (UI should disable). */
  can_import: boolean;
};

export async function listVoices(): Promise<VoiceManifest[]> {
  return invoke("list_voices");
}

export async function addVoiceFromUpload(args: {
  name: string;
  audioBytes: Uint8Array;
  transcript: string;
  engine: VoiceEngineKind;
  language: string | null;
}): Promise<VoiceManifest> {
  // Tauri's IPC layer can't ship `Uint8Array` directly through
  // `invoke` — it serialises args as JSON. Convert to a plain
  // `number[]` here; backend takes `Vec<u8>`. ~1 MB per upload is
  // fine over IPC; if uploads ever grow we'd switch to a streaming
  // command, but voice references are small by definition.
  return invoke("add_voice_from_upload", {
    name: args.name,
    audioBytes: Array.from(args.audioBytes),
    transcript: args.transcript,
    engine: args.engine,
    language: args.language,
  });
}

export async function deleteVoice(id: string): Promise<void> {
  return invoke("delete_voice", { id });
}

export async function importFromVoicebox(): Promise<VoiceboxProfileSummary[]> {
  return invoke("import_from_voicebox");
}

export async function importVoiceboxProfiles(args: {
  profileIds: string[];
  engine: VoiceEngineKind;
}): Promise<VoiceManifest[]> {
  return invoke("import_voicebox_profiles", {
    profileIds: args.profileIds,
    engine: args.engine,
  });
}

export async function setActiveVoice(id: string | null): Promise<void> {
  return invoke("set_active_voice", { id });
}

/** Atomic engine + voice activation. Writes `models.tts_engine`
 *  and `active_voice_id` together under one settings-mutex critical
 *  section. Use this from voice rows when picking a specific
 *  cloning voice — both fields change as a single transition. */
export async function activateVoice(args: {
  ttsEngine: TtsEngine;
  voiceId: string | null;
}): Promise<void> {
  return invoke("activate_voice", {
    ttsEngine: args.ttsEngine,
    voiceId: args.voiceId,
  });
}

/** Atomic engine-only activation. Writes `models.tts_engine` and
 *  optionally clears `active_voice_id`. Use from engine cards:
 *  `clearVoice: true` for Kokoro / Piper (drop any stale cloning-
 *  voice selection), `clearVoice: false` for cloning engines (keep
 *  the user's previously-picked voice). */
export async function activateEngine(args: {
  ttsEngine: TtsEngine;
  clearVoice: boolean;
}): Promise<void> {
  return invoke("activate_engine", {
    ttsEngine: args.ttsEngine,
    clearVoice: args.clearVoice,
  });
}

export async function getActiveVoice(): Promise<string | null> {
  return invoke("get_active_voice");
}

/** Reinitialize the engine (re-builds with the latest persisted settings). */
export async function reinitializeEngine(): Promise<void> {
  return invoke("engine_reinitialize", { config: {} });
}

/** Synthesise + play a phrase through the running TTS engine, no
 *  LLM. Used by the Voices page Preview button. Errors with an
 *  actionable message when the engine isn't built yet. */
export async function ttsSpeak(text: string): Promise<void> {
  return invoke("tts_speak", { text });
}

/** Hot-swap the active cloning voice on the running engine — no
 *  reinit. Persists `active_voice_id` so the swap survives restart.
 *  Errors when the active engine doesn't support cloning (use
 *  `activateVoice` + `reinitializeEngine` for the engine-swap path
 *  instead). */
export async function setVoiceHot(voiceId: string): Promise<void> {
  return invoke("set_voice_hot", { voiceId });
}
