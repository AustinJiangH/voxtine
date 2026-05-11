//! User-facing app settings — persisted to disk so they survive
//! across launches.
//!
//! Stored at `<platform-config-dir>/voxtine/settings.toml`:
//! * Windows: `%APPDATA%\voxtine\settings.toml`
//! * macOS:   `~/Library/Application Support/voxtine/settings.toml`
//! * Linux:   `~/.config/voxtine/settings.toml`
//!
//! Sections:
//! * `[engine]`     — greeting / system prompt / filler toggle.
//! * `[models]`     — per-backend model paths (overrides built-in
//!                    defaults). Empty path = use default.
//! * `[mcp.servers]` — list of MCP server entries (command + args
//!                    + enabled toggle).
//!
//! Save/load are best-effort — corrupt or missing files give
//! defaults rather than errors. The app should never refuse to
//! launch over settings issues.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// All user-editable settings.
///
/// `deny_unknown_fields` so a parse failure loudly signals "this
/// file is from an old or unsupported schema" instead of silently
/// dropping the keys we don't recognise. Combined with the
/// migration fallback in [`load`], pre-nested-schema files
/// (greeting/system_prompt/filler_enabled at the top level) are
/// migrated rather than discarded.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppSettings {
    #[serde(default)]
    pub engine: EngineSettings,
    #[serde(default)]
    pub models: ModelSettings,
    #[serde(default)]
    pub mcp: McpSettings,
    /// Developer-facing escape hatches. These used to be process env
    /// vars (`VOXTINE_DISABLE_VPIO`, `VOXTINE_DISABLE_COREML`) read
    /// inside `voxtine-core`; promoted to typed settings so the core
    /// stays free of global environment reads and every runtime
    /// decision flows from a `Settings` value the app constructs.
    #[serde(default)]
    pub advanced: AdvancedSettings,
    /// Currently-selected voice library entry. Set via the
    /// `set_active_voice` Tauri command. The engine driver looks the
    /// id up under `<app_data>/voxtine/voices/<id>/` and feeds the
    /// reference WAV into `TtsSettings::Chatterbox` at engine build
    /// time. `None` = use the engine's built-in default voice.
    ///
    /// `#[serde(default)]` so old `settings.toml` files without the
    /// field still parse cleanly. Persisted at the top level (rather
    /// than under `[engine]`) because it logically scopes the entire
    /// TTS choice, not just the engine's verbal-affordance knobs.
    #[serde(default)]
    pub active_voice_id: Option<String>,
}

/// Pre-2026-04-25 flat schema. Read-only — used by the migration
/// path in `load()`. Same defaults as the new schema so missing
/// keys produce the same fallback values.
#[derive(Debug, Clone, Deserialize)]
struct LegacyFlatSettings {
    #[serde(default = "default_greeting")]
    greeting: String,
    #[serde(default = "default_system_prompt")]
    system_prompt: String,
    #[serde(default = "default_filler_enabled")]
    filler_enabled: bool,
}

/// Engine-shaped knobs: what gets passed into `EngineBuilder`'s
/// optional configuration methods.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineSettings {
    #[serde(default = "default_greeting")]
    pub greeting: String,
    #[serde(default = "default_system_prompt")]
    pub system_prompt: String,
    #[serde(default = "default_filler_enabled")]
    pub filler_enabled: bool,
    /// Loop a soft thinking sound while the engine is mid-turn (STT
    /// transcribing, LLM thinking, TTS synthesising) so the user
    /// hears continuous activity instead of dead silence. Defaults
    /// to true. Mutually exclusive with `filler_enabled` — if both
    /// are set, the thinking sound wins (it covers a longer window).
    #[serde(default = "default_true")]
    pub thinking_sound_enabled: bool,
    /// Allow the LLM to produce a `<think>...</think>` reasoning
    /// trace before its final answer. Default `false` because
    /// thinking blocks add multiple seconds of latency per turn —
    /// the model emits hundreds of tokens of reasoning before the
    /// first user-visible token of the actual answer.
    ///
    /// When false: the engine appends `<think>\n\n</think>\n\n` to
    /// the assistant turn so models that support thinking-mode
    /// (Qwen3 family, etc.) skip the reasoning step entirely.
    /// Other models ignore the marker and behave as before.
    ///
    /// When true: the engine leaves the prompt alone. Reasoning
    /// content streams to the UI in a separate "thinking" chat
    /// bubble; only the post-`</think>` final answer is sent to
    /// TTS, so the user sees reasoning text without hearing it
    /// spoken.
    #[serde(default = "default_false")]
    pub thinking_enabled: bool,
}

/// Developer / advanced toggles. Surfaced in a "Developer" section
/// of the Settings page and also editable directly in
/// `settings.toml`. Defaults match the historical "everything fast"
/// behaviour — both flags off — so existing installs see no change.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdvancedSettings {
    /// Force the cpal audio backend on macOS even when the `vpio`
    /// feature is built in. Useful when AVAudioEngine misbehaves on
    /// a specific machine (driver bug, exotic interface, etc.) and
    /// the user needs to fall back to the cross-platform path
    /// without rebuilding. No-op on non-macOS.
    #[serde(default = "default_false")]
    pub disable_vpio: bool,
    /// Force the Whisper-ONNX encoder onto the CPU EP even when the
    /// host is macOS. Useful when CoreML EP misbehaves on a specific
    /// machine. No-op for the GGML / whisper-cpp path (which has its
    /// own Metal toggle elsewhere).
    #[serde(default = "default_false")]
    pub disable_coreml: bool,
}

impl Default for AdvancedSettings {
    fn default() -> Self {
        Self {
            disable_vpio: false,
            disable_coreml: false,
        }
    }
}

/// TTS backend selection. Persisted in `[models].tts_engine` of
/// `settings.toml` as a plain string for back-compat with
/// pre-typed installs; same string travels across the Tauri IPC.
///
/// `Auto` is the legacy empty-string default — the engine driver
/// picks the backend from the active voice's manifest kind, then
/// from a disk-presence ladder (Kokoro if present, else Piper).
/// Unknown / typo'd values on disk degrade to `Auto` with a warn
/// rather than failing settings load — the file's other fields are
/// always more useful than refusing to launch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TtsEngine {
    /// Empty wire string. Engine driver picks based on the active
    /// voice's kind + disk-presence ladder.
    #[default]
    Auto,
    Kokoro,
    Piper,
    Chatterbox,
    ChatterboxMultilingual,
    Qwen3Tts,
    Sine,
}

impl TtsEngine {
    /// Wire-format string for this variant — the literal stored in
    /// `settings.toml` and sent across Tauri IPC. `Auto` ↔ `""`
    /// preserves the pre-typed format byte-for-byte.
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            TtsEngine::Auto => "",
            TtsEngine::Kokoro => "kokoro",
            TtsEngine::Piper => "piper",
            TtsEngine::Chatterbox => "chatterbox",
            TtsEngine::ChatterboxMultilingual => "chatterbox_multilingual",
            TtsEngine::Qwen3Tts => "qwen3_tts",
            TtsEngine::Sine => "sine",
        }
    }

    fn from_wire_str(s: &str) -> Self {
        match s.trim() {
            "" => TtsEngine::Auto,
            "kokoro" => TtsEngine::Kokoro,
            "piper" => TtsEngine::Piper,
            "chatterbox" => TtsEngine::Chatterbox,
            "chatterbox_multilingual" => TtsEngine::ChatterboxMultilingual,
            "qwen3_tts" => TtsEngine::Qwen3Tts,
            "sine" => TtsEngine::Sine,
            other => {
                log::warn!(
                    "settings: unrecognised tts_engine {other:?}; \
                     falling back to Auto (engine driver's legacy ladder)"
                );
                TtsEngine::Auto
            }
        }
    }
}

impl Serialize for TtsEngine {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_str(self.as_wire_str())
    }
}

impl<'de> Deserialize<'de> for TtsEngine {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        let s = String::deserialize(de)?;
        Ok(TtsEngine::from_wire_str(&s))
    }
}

/// Per-backend model paths. Empty string = "use the built-in
/// default" (whichever path the engine driver would pick from
/// env-var or platform-cache fallback).
///
/// `Default` is the **first-run** profile — Whisper large-v3-turbo
/// (GGML) for STT, Qwen3 8B for LLM, Chatterbox-Turbo for TTS — and
/// matches the recommended-default rows of the Models page catalog.
/// The bundled Mochi voice (seeded by `seed_default_voices`) is
/// tagged `Chatterbox` and carries a transcript, so the default
/// settings boot a working voice agent the moment the matching
/// model bundles are downloaded.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSettings {
    #[serde(default = "default_llm")]
    pub llm: String,
    #[serde(default = "default_stt")]
    pub stt: String,
    /// Explicit TTS backend selection. `TtsEngine::Auto` (wire
    /// format `""`) preserves the legacy auto-pick behaviour;
    /// fresh installs land on `Chatterbox`.
    #[serde(default = "default_tts_engine")]
    pub tts_engine: TtsEngine,
    #[serde(default)]
    pub tts_kokoro: String,
    /// Kokoro built-in voice name (e.g. `"af_heart"`, `"am_adam"`).
    /// Empty = engine default (`af_heart` if present, else the
    /// alphabetically-first `.bin` in the voices directory). The
    /// engine driver passes this through as the `voice` field of
    /// `TtsSettings::Kokoro`. Lets users A/B different presets
    /// without touching the rest of the model layout.
    #[serde(default)]
    pub tts_kokoro_voice: String,
    #[serde(default)]
    pub tts_piper: String,
    #[serde(default)]
    pub vad: String,
}

impl Default for ModelSettings {
    fn default() -> Self {
        Self {
            llm: default_llm(),
            stt: default_stt(),
            tts_engine: default_tts_engine(),
            tts_kokoro: String::new(),
            tts_kokoro_voice: String::new(),
            tts_piper: String::new(),
            vad: String::new(),
        }
    }
}

fn default_llm() -> String {
    "llm/Qwen3-8B-Q4_K_M.gguf".into()
}

fn default_stt() -> String {
    "whisper-ggml/ggml-large-v3-turbo.bin".into()
}

fn default_tts_engine() -> TtsEngine {
    TtsEngine::Chatterbox
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct McpSettings {
    #[serde(default)]
    pub servers: Vec<McpServer>,
}

/// One MCP server's launch + identity info. `command` + `args` is
/// what gets handed to `tokio::process::Command`. `enabled = false`
/// keeps the entry in the file but the engine skips it on boot.
///
/// `env` and `working_dir` mirror what the Claude Desktop config
/// shape carries — many real-world MCP servers (github, postgres,
/// gitlab) require API keys via environment variables, and a few
/// expect to run from a specific directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpServer {
    /// Display label — shown in UI, used as the namespace prefix
    /// for tool names from this server.
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    /// Environment variables to set when spawning the subprocess.
    /// Empty by default. Common use: `GITHUB_TOKEN=...` for the
    /// GitHub MCP server.
    #[serde(default)]
    pub env: std::collections::HashMap<String, String>,
    /// Override the subprocess working directory. `None` =
    /// inherit from voxtine's CWD.
    #[serde(default)]
    pub working_dir: Option<String>,
    /// Defaults to **false** — MCP server connection adds 1–5 s of
    /// engine boot per server (npx download, JSON-RPC handshake,
    /// initial tool listing). Users opt in per server in the
    /// settings UI; toggling fires `engine_reinitialize`. Existing
    /// configs that omit the field will land at false on parse,
    /// matching the new "off until I ask for it" UX.
    #[serde(default)]
    pub enabled: bool,
}

fn default_greeting() -> String {
    "Hi, how can I help you today?".into()
}

/// Previous default system prompts that we now refresh in place on
/// load. Anyone whose saved `engine.system_prompt` exactly matches
/// one of these is running the historical default rather than a real
/// customisation, so we swap it for the current default. Real
/// customisations (any string not in this list) are left alone.
///
/// Append the old text whenever you change `default_system_prompt`,
/// otherwise users with the previous default stuck in their
/// settings.toml never see the new one.
const HISTORICAL_DEFAULT_SYSTEM_PROMPTS: &[&str] = &[
    "You are a helpful, concise voice assistant. Keep replies short \
     and conversational; the user is listening, not reading.",
];

fn default_system_prompt() -> String {
    // The reply is read aloud by a TTS engine, not rendered as text.
    // Anything that's purely visual formatting (markdown, bullet
    // lists, code fences, headers) gets read literally by the synth
    // — "asterisk asterisk bold asterisk asterisk" — and breaks the
    // illusion of a conversation. Spell the constraint out so the
    // model doesn't reach for those by default.
    "You are a helpful, concise voice assistant. Your reply is read \
     aloud by a text-to-speech engine, so write the way you would \
     speak. Keep replies short and conversational; the user is \
     listening, not reading.\n\
     \n\
     Plain text only. No markdown of any kind: no **bold**, no \
     *italics*, no `code`, no code fences, no headers, no bullet \
     lists, no numbered lists, no tables, no horizontal rules. No \
     emoji. Do not spell out URLs, file paths, or long alphanumeric \
     IDs. Write numbers, symbols, and units as a person would say \
     them (\"fifty percent\" not \"50%\", \"and\" not \"&\"). If you \
     need to enumerate items, weave them into sentences (\"first… \
     second… and finally…\") instead of using a list."
        .into()
}

fn default_filler_enabled() -> bool {
    true
}

fn default_true() -> bool {
    true
}

fn default_false() -> bool {
    false
}

impl Default for EngineSettings {
    fn default() -> Self {
        Self {
            greeting: default_greeting(),
            system_prompt: default_system_prompt(),
            filler_enabled: default_filler_enabled(),
            thinking_sound_enabled: true,
            thinking_enabled: false,
        }
    }
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            engine: EngineSettings::default(),
            models: ModelSettings::default(),
            mcp: McpSettings::default(),
            advanced: AdvancedSettings::default(),
            // Matches the Mochi entry seeded by `seed_default_voices`
            // — a Chatterbox-tagged cloning reference with a
            // transcript. Pairs with `default_tts_engine() = Chatterbox`
            // so the engine driver lands on Chatterbox-Turbo + Mochi
            // out of the box once the bundle is downloaded.
            active_voice_id: Some("default-mochi".to_string()),
        }
    }
}

/// Resolve the on-disk path for `settings.toml`. Creates the parent
/// directory on demand so a clean install doesn't fail at first
/// save.
pub fn settings_path() -> Result<PathBuf> {
    Ok(voxtine_data_dir()?.join("settings.toml"))
}

/// Per-platform application-data root for voxtine. Single source of
/// truth for both `settings.toml` and the voice library — both live
/// directly under `<config_dir>/voxtine/`. Creates the directory on
/// demand.
///
/// Why `dirs::config_dir()` and not Tauri's `app.path().app_data_dir()`:
/// settings.toml has lived under `dirs::config_dir()` since the
/// settings module landed; switching now would orphan every existing
/// install's settings file. The voice library tags along under the
/// same root so users see one "voxtine" directory in the platform
/// app-data location, not two.
pub fn voxtine_data_dir() -> Result<PathBuf> {
    let base =
        dirs::config_dir().ok_or_else(|| anyhow::anyhow!("no platform config dir available"))?;
    let dir = base.join("voxtine");
    std::fs::create_dir_all(&dir).with_context(|| format!("creating voxtine data dir {dir:?}"))?;
    Ok(dir)
}

/// `<voxtine_data_dir>/voices/`. Doesn't create the subdirectory —
/// the voice-library code will when it writes; an empty library
/// shouldn't leave an empty `voices/` dir behind on a clean install.
pub fn voices_dir() -> Result<PathBuf> {
    Ok(voxtine_data_dir()?.join(crate::voices::VOICES_SUBDIR))
}

/// Load settings from disk. Returns defaults on any error
/// (file missing, corrupt, partial) so the app always boots.
///
/// Migration order:
///   1. Try the current nested schema.
///   2. Fall back to the legacy flat schema (pre-2026-04-25). On
///      success, log + immediately persist the migrated form so
///      subsequent loads take the fast path.
///   3. Defaults if neither parses.
pub fn load() -> AppSettings {
    let path = match settings_path() {
        Ok(p) => p,
        Err(e) => {
            log::warn!("settings: {e:#}; using defaults");
            return AppSettings::default();
        }
    };
    let raw = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(_) => {
            log::info!("settings: no file at {path:?}; using defaults");
            return AppSettings::default();
        }
    };

    // Current schema.
    if let Ok(mut s) = toml::from_str::<AppSettings>(&raw) {
        log::info!("settings: loaded from {path:?}");
        if refresh_default_system_prompt(&mut s) {
            log::info!("settings: refreshed stale default system_prompt");
            if let Err(e) = save(&s) {
                log::warn!("settings: persist after prompt refresh failed: {e:#}");
            }
        }
        return s;
    }

    // Legacy flat schema. We only attempt this if the new-schema
    // parse failed — keeps the fast path fast.
    if let Ok(legacy) = toml::from_str::<LegacyFlatSettings>(&raw) {
        log::warn!("settings: migrating {path:?} from legacy flat schema to nested form");
        let migrated = AppSettings {
            engine: EngineSettings {
                greeting: legacy.greeting,
                system_prompt: legacy.system_prompt,
                filler_enabled: legacy.filler_enabled,
                thinking_sound_enabled: true,
                thinking_enabled: false,
            },
            models: ModelSettings::default(),
            mcp: McpSettings::default(),
            advanced: AdvancedSettings::default(),
            active_voice_id: None,
        };
        // Persist immediately so the next load takes the fast
        // path. Best-effort — write failure isn't fatal.
        if let Err(e) = save(&migrated) {
            log::warn!("settings: legacy migration save failed: {e:#}");
        }
        return migrated;
    }

    log::warn!(
        "settings: failed to parse {path:?} as either current or legacy \
         schema; using defaults (your file is preserved on disk)"
    );
    AppSettings::default()
}

/// One-shot migration: if the loaded `system_prompt` exactly matches
/// a past default, overwrite with the current default and return
/// true so the caller knows to persist. Real user customisations
/// (anything not in `HISTORICAL_DEFAULT_SYSTEM_PROMPTS`) are
/// untouched. Idempotent — once the prompt has been refreshed, the
/// stored value matches `default_system_prompt()` and this returns
/// false on subsequent loads.
///
/// Comparison is on a whitespace-collapsed normalisation of both
/// sides: trim, then merge any run of whitespace (spaces, tabs,
/// CR/LF) into a single space. That way an editor reflowing the
/// prompt across line breaks, or someone normalising their
/// settings.toml's line endings, doesn't pin them to a stale
/// default forever just because byte-equality drifted.
fn refresh_default_system_prompt(settings: &mut AppSettings) -> bool {
    let current_norm = normalize_prompt(&settings.engine.system_prompt);
    let matches_past = HISTORICAL_DEFAULT_SYSTEM_PROMPTS
        .iter()
        .any(|past| normalize_prompt(past) == current_norm);
    if matches_past {
        settings.engine.system_prompt = default_system_prompt();
        return true;
    }
    false
}

/// Whitespace-insensitive prompt comparison key. Trims and
/// collapses every run of ASCII whitespace into a single space.
/// Used only for "is this prompt one of our historical defaults"
/// — never persisted, never shown.
fn normalize_prompt(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Persist settings to disk. Errors propagate so the UI can show a
/// toast — but disk writes failing is rare on a desktop install.
pub fn save(settings: &AppSettings) -> Result<()> {
    let path = settings_path()?;
    let body = toml::to_string_pretty(settings).context("serializing settings to TOML")?;
    std::fs::write(&path, body).with_context(|| format!("writing {path:?}"))?;
    log::info!("settings: saved to {path:?}");
    Ok(())
}

/// Process-wide lock serialising compound read-modify-write
/// operations against `settings.toml`. Plain `load()` reads don't
/// take it (they're short and the worst case is reading a slightly
/// stale snapshot); but every command that does
/// `load → mutate → save` MUST go through [`modify`] so two
/// concurrent commands don't drop each other's writes by
/// interleaving their load/save pairs (e.g. the user double-clicks
/// "Use voice" and the second `set_active_voice` clobbers the
/// `tts_engine` write that just landed).
static SETTINGS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Atomic compound update on `settings.toml`. Locks
/// [`SETTINGS_LOCK`], loads the current settings, hands them to
/// `f` mutably, and saves the result. The closure may return an
/// error to abort the update without persisting.
///
/// Use this for any command that needs to read-and-then-write the
/// settings file in a single logical step. Plain `update_settings`
/// (full replace) and the new `activate_voice` (compound patch)
/// both route through here so there's exactly one critical section
/// guarding the on-disk file.
pub fn modify<F>(f: F) -> Result<AppSettings>
where
    F: FnOnce(&mut AppSettings) -> Result<()>,
{
    // Poisoned-mutex recovery: a panic inside a previous `modify`
    // closure poisons the lock, but the on-disk file is still
    // valid (we never start writing without holding the lock to
    // completion). Reclaim and continue rather than punish the
    // next caller for someone else's panic.
    let _guard = SETTINGS_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let mut s = load();
    f(&mut s)?;
    save(&s)?;
    Ok(s)
}

/// List candidate model files in the platform cache dir. Used by
/// the Settings UI to populate model pickers without making the
/// user type paths. Pure best-effort: missing dir / unreadable
/// entries → empty result, never errors out the UI.
///
/// Each returned `CachedModel` is identified by its path relative
/// to the cache root so the UI can show a clean "subdir/file.gguf"
/// label and persist the same string in settings.toml; the engine
/// driver resolves the relative form against the cache root at
/// load time.
pub fn list_cached_models() -> Vec<CachedModel> {
    let mut out = Vec::new();
    let root = match resolve_models_root() {
        Some(p) => p,
        None => return out,
    };
    walk_for_models(&root, &root, &mut out, 0);
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

pub fn model_cache_status() -> ModelCacheStatus {
    let root = default_models_root();
    // Compute the required set DYNAMICALLY from current settings: which
    // STT path the user chose drives whether `whisper_ggml` (base.en)
    // or `whisper_ltv_ggml` (turbo) is required, etc. Without this,
    // the static `required: true` on a single asset will mislead the
    // gate when the user picks a different model — they'd see "you
    // need base.en" when they actually configured turbo.
    let settings = load();
    let required_ids = required_asset_ids(&settings);
    let required: Vec<ModelAssetStatus> = default_model_assets()
        .iter()
        .map(|asset| {
            // Zip-bundle assets (path ends `.zip`): the downloader
            // extracts adjacent and deletes the zip, so the live
            // artifact on disk is the unpacked directory. Strip the
            // `.zip` suffix and check the directory's existence.
            let is_zip_bundle = asset.path.ends_with(".zip");
            let disk_path = if is_zip_bundle {
                root.join(asset.path.trim_end_matches(".zip"))
            } else {
                root.join(&asset.path)
            };
            let present = if is_zip_bundle {
                disk_path.is_dir()
            } else {
                disk_path.is_file()
                    && disk_path.metadata().map(|m| m.len() > 0).unwrap_or(false)
            };
            let size_bytes = if is_zip_bundle {
                disk_dir_size(&disk_path)
            } else {
                disk_path.metadata().map(|m| m.len()).ok()
            };
            ModelAssetStatus {
                id: asset.id.clone(),
                label: asset.label.clone(),
                path: asset.path.clone(),
                url: asset.url.clone(),
                kind: asset.kind,
                required: required_ids.contains(asset.id.as_str()),
                present,
                size_bytes,
            }
        })
        .collect();
    // `all_present` includes optional fallback assets — used to drive
    // a "completionist" indicator on the Models page. The
    // `required_all_present` flag is the load-bearing one: the engine
    // can boot when every asset with `required == true` (per current
    // settings) is on disk; alternate-backend / non-chosen assets
    // don't gate startup.
    let all_present = required.iter().all(|a| a.present);
    let required_all_present = required.iter().all(|a| !a.required || a.present);
    ModelCacheStatus {
        root: root.to_string_lossy().to_string(),
        required,
        all_present,
        required_all_present,
    }
}

/// Determine which asset IDs are actually needed for the user's
/// current settings. Looks at:
///
/// * `models.stt` — either a GGML `.bin` file path (matches one
///   asset by exact path) or an ONNX directory name (matches every
///   asset whose path starts with `<dir>/`).
/// * `models.llm` — exact-path match on a single GGUF asset.
/// * `models.tts_engine` — selects the relevant TTS bundle:
///   `kokoro` → kokoro_model + voice; `chatterbox` → all 5
///   chatterbox assets; `piper` → piper_voice + config.
/// * VAD: silero is unconditionally required.
///
/// Empty / missing settings fall back to the documented defaults
/// (whisper-ggml base.en for STT, qwen3-4b for LLM, kokoro for TTS).
fn required_asset_ids(settings: &AppSettings) -> std::collections::HashSet<&'static str> {
    use std::collections::HashSet;
    let mut req: HashSet<&'static str> = HashSet::new();

    // VAD: always required.
    req.insert("silero_vad");

    // STT: match by path. Empty → default GGML base.en.
    let stt_choice = if settings.models.stt.trim().is_empty() {
        "whisper-ggml/ggml-base.en.bin"
    } else {
        settings.models.stt.as_str()
    };
    let stt_dir_prefix = format!("{}/", stt_choice);
    for asset in default_model_assets() {
        if asset.path == stt_choice || asset.path.starts_with(&stt_dir_prefix) {
            req.insert(asset.id.as_str());
        }
    }
    // ANE encoder companion (`.mlmodelc.zip`) is part of the bundle
    // for the matching GGML file. whisper.cpp auto-detects the
    // unpacked `.mlmodelc/` directory next to the GGML weights and
    // runs the encoder on the Apple Neural Engine (~3× speedup over
    // Metal). We mark it required so the platform-default experience
    // is the fast one — bundle Active iff ANE is on disk too. (Falls
    // back gracefully to the Metal encoder if a user manually deletes
    // the .mlmodelc directory, but the default install always
    // downloads it.)
    if stt_choice == "whisper-ggml/ggml-base.en.bin" {
        req.insert("whisper_ggml_coreml");
    } else if stt_choice == "whisper-ggml/ggml-large-v3-turbo.bin" {
        req.insert("whisper_ltv_ggml_coreml");
    }

    // LLM: exact-path match. Empty → default qwen3-4b.
    let llm_choice = if settings.models.llm.trim().is_empty() {
        "llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
    } else {
        settings.models.llm.as_str()
    };
    for asset in default_model_assets() {
        if asset.path == llm_choice {
            req.insert(asset.id.as_str());
        }
    }

    // TTS: pick the right bundle. `Auto` = legacy empty-string
    // path → kokoro. `Sine` has no bundle (synthetic test
    // backend); falls through to kokoro so the gate doesn't lie
    // about a missing bundle.
    match settings.models.tts_engine {
        TtsEngine::Chatterbox => {
            req.insert("chatterbox_embed_tokens");
            req.insert("chatterbox_embed_tokens_data");
            req.insert("chatterbox_speech_encoder");
            req.insert("chatterbox_speech_encoder_data");
            req.insert("chatterbox_language_model");
            req.insert("chatterbox_language_model_data");
            req.insert("chatterbox_conditional_decoder");
            req.insert("chatterbox_conditional_decoder_data");
            req.insert("chatterbox_tokenizer");
        }
        TtsEngine::ChatterboxMultilingual => {
            req.insert("chatterbox_mtl_tokenizer");
            req.insert("chatterbox_mtl_embed_tokens");
            req.insert("chatterbox_mtl_embed_tokens_data");
            req.insert("chatterbox_mtl_speech_encoder");
            req.insert("chatterbox_mtl_speech_encoder_data");
            req.insert("chatterbox_mtl_language_model");
            req.insert("chatterbox_mtl_language_model_data");
            req.insert("chatterbox_mtl_conditional_decoder");
            req.insert("chatterbox_mtl_conditional_decoder_data");
        }
        TtsEngine::Qwen3Tts => {
            req.insert("qwen3_tts_speaker_encoder");
            req.insert("qwen3_tts_text_embed_proj");
            req.insert("qwen3_tts_codec_embed");
            req.insert("qwen3_tts_talker_prefill");
            req.insert("qwen3_tts_talker_step");
            req.insert("qwen3_tts_local_prefill");
            req.insert("qwen3_tts_local_step");
            req.insert("qwen3_tts_local_lm_head");
            req.insert("qwen3_tts_codec_decoder");
            // Dynamic-axis sibling of codec_decoder. Required for
            // partial trailing chunks; without it, the engine
            // zero-pads the final chunk and the codec stream
            // produces audible static noise. See the catalog
            // comment on this asset.
            req.insert("qwen3_tts_codec_decoder_dynamic");
            req.insert("qwen3_tts_vocab");
            req.insert("qwen3_tts_merges");
        }
        TtsEngine::Piper => {
            req.insert("piper_voice");
            req.insert("piper_voice_config");
        }
        TtsEngine::Auto | TtsEngine::Kokoro | TtsEngine::Sine => {
            req.insert("kokoro_model");
            // Required voice asset depends on the user's pick.
            // Default (empty / "af_heart") keeps the bundle gate
            // pointing at af_heart so a fresh install still
            // boots; any explicit name maps to the matching
            // catalog id. Unknown names degrade to af_heart so
            // an old setting doesn't refuse to launch.
            let voice_id = match settings.models.tts_kokoro_voice.trim() {
                "" | "af_heart" => "kokoro_voice_af_heart",
                "af_bella" => "kokoro_voice_af_bella",
                "af_nova" => "kokoro_voice_af_nova",
                "am_adam" => "kokoro_voice_am_adam",
                "bf_emma" => "kokoro_voice_bf_emma",
                "bm_george" => "kokoro_voice_bm_george",
                _ => "kokoro_voice_af_heart",
            };
            req.insert(voice_id);
        }
    }

    req
}

/// Total size in bytes of every regular file under `dir`, summed
/// recursively. Used for the "size on disk" indicator of a
/// zip-extracted bundle (e.g. an unpacked `.mlmodelc/` directory).
/// Returns `None` if the directory can't be read; partial-walk
/// errors during traversal are silently skipped (the indicator is
/// best-effort).
fn disk_dir_size(dir: &std::path::Path) -> Option<u64> {
    if !dir.is_dir() {
        return None;
    }
    fn walk(p: &std::path::Path, total: &mut u64) {
        let Ok(entries) = std::fs::read_dir(p) else {
            return;
        };
        for entry in entries.flatten() {
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.is_dir() {
                walk(&entry.path(), total);
            } else if meta.is_file() {
                *total += meta.len();
            }
        }
    }
    let mut total = 0u64;
    walk(dir, &mut total);
    Some(total)
}

pub fn default_models_root() -> PathBuf {
    if let Some(p) = std::env::var_os("VOXTINE_MODEL_DIR") {
        return PathBuf::from(p);
    }
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("voxtine")
        .join("models")
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelCacheStatus {
    pub root: String,
    pub required: Vec<ModelAssetStatus>,
    /// True when every listed asset is on disk (including optional
    /// fallback files). Used by the Models page for the
    /// "everything cached" indicator.
    pub all_present: bool,
    /// True when every asset with `required: true` is on disk. The
    /// engine can boot when this is true; optional / fallback assets
    /// don't gate startup. The frontend's auto-init flow gates on
    /// THIS flag, not `all_present`.
    pub required_all_present: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelAssetStatus {
    pub id: String,
    pub label: String,
    pub path: String,
    pub url: String,
    pub kind: ModelKind,
    /// `true` for assets that the default engine load actually
    /// reads — STT/LLM/TTS/VAD models the user's current settings
    /// resolve to. `false` for fallback / alternate-backend assets
    /// that are downloadable but unused unless the user switches.
    pub required: bool,
    pub present: bool,
    pub size_bytes: Option<u64>,
}

/// Re-export of [`voxtine_core::catalog::ModelAsset`] under the
/// historical name. The catalog itself lives in core
/// (`core/model_catalog.toml`) so any consumer of `voxtine-core` —
/// CLI, integration tests, alternate frontends — can discover the
/// same set of supported models. The Tauri app is just one consumer.
pub type DefaultModelAsset = voxtine_core::catalog::ModelAsset;

/// Catalog of downloadable model assets. Thin pass-through to
/// [`voxtine_core::catalog::assets`] kept as a stable name for the
/// rest of `voxtine-app` to call against. Add new entries by editing
/// `core/model_catalog.toml`; no Rust change required.
pub fn default_model_assets() -> &'static [DefaultModelAsset] {
    voxtine_core::catalog::assets()
}

#[derive(Debug, Clone, Serialize)]
pub struct CachedModel {
    /// Path relative to the cache root, e.g. `"llm/Qwen3-4B.gguf"`.
    pub path: String,
    /// Best-guess category from the filename + extension, so the
    /// UI can surface the same model in the right picker (LLM /
    /// STT / TTS / VAD). `Other` for things we don't recognise.
    pub kind: ModelKind,
    /// Size in bytes for display ("4.2 GB").
    pub size_bytes: u64,
}

/// Re-export of [`voxtine_core::catalog::ModelKind`]. Lives in core
/// so the catalog and the engine speak the same vocabulary; the app
/// just passes the value through to the UI as snake_case JSON.
pub use voxtine_core::catalog::ModelKind;

fn resolve_models_root() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("VOXTINE_MODEL_DIR") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    let dir = default_models_root();
    if dir.exists() {
        Some(dir)
    } else {
        None
    }
}

fn walk_for_models(root: &PathBuf, dir: &PathBuf, out: &mut Vec<CachedModel>, depth: usize) {
    // Cap recursion at 3 levels so a misconfigured cache pointing
    // at the home dir doesn't enumerate the whole filesystem.
    if depth > 3 {
        return;
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let meta = match entry.metadata() {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.is_dir() {
            walk_for_models(root, &path, out, depth + 1);
            continue;
        }
        let rel = match path.strip_prefix(root) {
            Ok(r) => r.to_string_lossy().replace('\\', "/"),
            Err(_) => continue,
        };
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_lowercase())
            .unwrap_or_default();
        let kind = classify(&rel, &ext);
        if matches!(kind, ModelKind::Other) {
            // Skip noise — README files, configs, etc. Only show
            // things we'd actually load.
            continue;
        }
        out.push(CachedModel {
            path: rel,
            kind,
            size_bytes: meta.len(),
        });
    }
}

fn classify(rel: &str, ext: &str) -> ModelKind {
    let lower = rel.to_lowercase();
    if ext == "gguf" {
        return ModelKind::Llm;
    }
    if lower.contains("kokoro") && ext == "onnx" {
        return ModelKind::TtsKokoro;
    }
    if lower.contains("piper") && ext == "onnx" {
        return ModelKind::TtsPiper;
    }
    if lower.contains("chatterbox") && (ext == "onnx" || ext == "json") {
        return ModelKind::TtsChatterbox;
    }
    if lower.contains("silero") && ext == "onnx" {
        return ModelKind::Vad;
    }
    if lower.contains("whisper") && ext == "onnx" {
        return ModelKind::SttWhisper;
    }
    ModelKind::Other
}

#[cfg(test)]
mod tts_engine_tests {
    //! Wire-format coverage for [`TtsEngine`]. The serde
    //! representation is byte-compatible with the pre-typed
    //! `String` field, so old `settings.toml` files keep loading
    //! and unknown values degrade gracefully.

    use super::*;

    #[test]
    fn known_strings_map_to_variants() {
        for (s, expected) in [
            ("", TtsEngine::Auto),
            ("kokoro", TtsEngine::Kokoro),
            ("piper", TtsEngine::Piper),
            ("chatterbox", TtsEngine::Chatterbox),
            ("chatterbox_multilingual", TtsEngine::ChatterboxMultilingual),
            ("qwen3_tts", TtsEngine::Qwen3Tts),
            ("sine", TtsEngine::Sine),
        ] {
            assert_eq!(
                TtsEngine::from_wire_str(s),
                expected,
                "wire string {s:?} should map to {expected:?}"
            );
            // And the variant round-trips back to the same string.
            assert_eq!(expected.as_wire_str(), s);
        }
    }

    #[test]
    fn unknown_string_degrades_to_auto() {
        // The deserialiser swallows typos / dropped variants from
        // pre-typed installs into Auto with a warn — never errors
        // the whole settings load.
        assert_eq!(TtsEngine::from_wire_str("totally-bogus"), TtsEngine::Auto);
        assert_eq!(TtsEngine::from_wire_str("KOKORO"), TtsEngine::Auto); // case-sensitive
    }

    #[test]
    fn whitespace_is_trimmed() {
        assert_eq!(TtsEngine::from_wire_str("  kokoro  "), TtsEngine::Kokoro);
        assert_eq!(TtsEngine::from_wire_str("   "), TtsEngine::Auto);
    }

    #[test]
    fn legacy_settings_toml_with_empty_string_loads() {
        // Old install: `tts_engine = ""` in settings.toml. The
        // typed field must accept it as Auto.
        let toml = r#"
[engine]
greeting = ""
system_prompt = ""
filler_enabled = false
thinking_enabled = false

[models]
llm = ""
stt = ""
tts_engine = ""
tts_kokoro = ""
tts_piper = ""
vad = ""

[mcp]
servers = []

[advanced]
disable_vpio = false
disable_coreml = false
"#;
        let parsed: AppSettings = toml::from_str(toml).expect("legacy toml must parse");
        assert_eq!(parsed.models.tts_engine, TtsEngine::Auto);
    }

    #[test]
    fn known_engine_round_trips_through_toml() {
        // Sanity: setting a typed variant + serialising lands the
        // same wire string the pre-typed code wrote. Anything else
        // would silently break the on-disk format mid-upgrade.
        let mut s = AppSettings::default();
        s.models.tts_engine = TtsEngine::Chatterbox;
        let out = toml::to_string(&s).expect("serialize");
        assert!(
            out.contains(r#"tts_engine = "chatterbox""#),
            "serialised TOML should carry the wire string, got:\n{out}"
        );
        // And re-parsing the result gets us the same variant back.
        let back: AppSettings = toml::from_str(&out).expect("re-parse");
        assert_eq!(back.models.tts_engine, TtsEngine::Chatterbox);
    }
}
