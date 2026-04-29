//! User-facing app settings — persisted to disk so they survive
//! across launches.
//!
//! Stored at `<platform-config-dir>/voixtin/settings.toml`:
//! * Windows: `%APPDATA%\voixtin\settings.toml`
//! * macOS:   `~/Library/Application Support/voixtin/settings.toml`
//! * Linux:   `~/.config/voixtin/settings.toml`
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
    /// Currently-selected voice library entry. Set via the
    /// `set_active_voice` Tauri command. The engine driver looks the
    /// id up under `<app_data>/voixtin/voices/<id>/` and feeds the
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
}

/// Per-backend model paths. Empty string = "use the built-in
/// default" (whichever path the engine driver would pick from
/// env-var or platform-cache fallback).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelSettings {
    #[serde(default)]
    pub llm: String,
    #[serde(default)]
    pub stt: String,
    #[serde(default)]
    pub tts_kokoro: String,
    #[serde(default)]
    pub tts_piper: String,
    #[serde(default)]
    pub vad: String,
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
    /// inherit from voixtin's CWD.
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

fn default_system_prompt() -> String {
    "You are a helpful, concise voice assistant. Keep replies short \
     and conversational; the user is listening, not reading."
        .into()
}

fn default_filler_enabled() -> bool {
    true
}

fn default_true() -> bool {
    true
}

impl Default for EngineSettings {
    fn default() -> Self {
        Self {
            greeting: default_greeting(),
            system_prompt: default_system_prompt(),
            filler_enabled: default_filler_enabled(),
            thinking_sound_enabled: true,
        }
    }
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            engine: EngineSettings::default(),
            models: ModelSettings::default(),
            mcp: McpSettings::default(),
            active_voice_id: None,
        }
    }
}

/// Resolve the on-disk path for `settings.toml`. Creates the parent
/// directory on demand so a clean install doesn't fail at first
/// save.
pub fn settings_path() -> Result<PathBuf> {
    Ok(voixtin_data_dir()?.join("settings.toml"))
}

/// Per-platform application-data root for voixtin. Single source of
/// truth for both `settings.toml` and the voice library — both live
/// directly under `<config_dir>/voixtin/`. Creates the directory on
/// demand.
///
/// Why `dirs::config_dir()` and not Tauri's `app.path().app_data_dir()`:
/// settings.toml has lived under `dirs::config_dir()` since the
/// settings module landed; switching now would orphan every existing
/// install's settings file. The voice library tags along under the
/// same root so users see one "voixtin" directory in the platform
/// app-data location, not two.
pub fn voixtin_data_dir() -> Result<PathBuf> {
    let base = dirs::config_dir()
        .ok_or_else(|| anyhow::anyhow!("no platform config dir available"))?;
    let dir = base.join("voixtin");
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("creating voixtin data dir {dir:?}"))?;
    Ok(dir)
}

/// `<voixtin_data_dir>/voices/`. Doesn't create the subdirectory —
/// the voice-library code will when it writes; an empty library
/// shouldn't leave an empty `voices/` dir behind on a clean install.
pub fn voices_dir() -> Result<PathBuf> {
    Ok(voixtin_data_dir()?.join(crate::voices::VOICES_SUBDIR))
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
    if let Ok(s) = toml::from_str::<AppSettings>(&raw) {
        log::info!("settings: loaded from {path:?}");
        return s;
    }

    // Legacy flat schema. We only attempt this if the new-schema
    // parse failed — keeps the fast path fast.
    if let Ok(legacy) = toml::from_str::<LegacyFlatSettings>(&raw) {
        log::warn!(
            "settings: migrating {path:?} from legacy flat schema to nested form"
        );
        let migrated = AppSettings {
            engine: EngineSettings {
                greeting: legacy.greeting,
                system_prompt: legacy.system_prompt,
                filler_enabled: legacy.filler_enabled,
                thinking_sound_enabled: true,
            },
            models: ModelSettings::default(),
            mcp: McpSettings::default(),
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

/// Persist settings to disk. Errors propagate so the UI can show a
/// toast — but disk writes failing is rare on a desktop install.
pub fn save(settings: &AppSettings) -> Result<()> {
    let path = settings_path()?;
    let body = toml::to_string_pretty(settings)
        .context("serializing settings to TOML")?;
    std::fs::write(&path, body)
        .with_context(|| format!("writing {path:?}"))?;
    log::info!("settings: saved to {path:?}");
    Ok(())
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Llm,
    SttWhisper,
    TtsKokoro,
    TtsPiper,
    Vad,
    Other,
}

fn resolve_models_root() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("VOIXTIN_MODEL_DIR") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    let base = dirs::cache_dir()?;
    let dir = base.join("voixtin").join("models");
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
    if lower.contains("silero") && ext == "onnx" {
        return ModelKind::Vad;
    }
    if lower.contains("whisper") && ext == "onnx" {
        return ModelKind::SttWhisper;
    }
    ModelKind::Other
}
