//! User-facing app settings — persisted to disk so they survive
//! across launches.
//!
//! Stored at `<platform-config-dir>/voixtin/settings.toml`:
//! * Windows: `%APPDATA%\voixtin\settings.toml`
//! * macOS:   `~/Library/Application Support/voixtin/settings.toml`
//! * Linux:   `~/.config/voixtin/settings.toml`
//!
//! V1 covers the small set of knobs the engine actually consumes
//! today (system prompt, greeting text, filler on/off, theme
//! preference). Model-picker / voice-picker / MCP-server settings
//! land in a follow-up branch as the picker UIs ship.
//!
//! Save/load are best-effort — corrupt or missing files give
//! defaults rather than errors. The app should never refuse to
//! launch over settings issues.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// All user-editable settings. Field names match the snake_case
/// convention the TS side uses; `serde(default)` on every field so
/// adding new ones in future versions of the TOML doesn't break old
/// files.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppSettings {
    /// What the engine says when a conversation starts. Empty
    /// disables the greeting.
    #[serde(default = "default_greeting")]
    pub greeting: String,

    /// System prompt prepended to every LLM turn.
    #[serde(default = "default_system_prompt")]
    pub system_prompt: String,

    /// Whether to play a "thinking" sound during dead air between
    /// user speech and bot reply.
    #[serde(default = "default_filler_enabled")]
    pub filler_enabled: bool,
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

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            greeting: default_greeting(),
            system_prompt: default_system_prompt(),
            filler_enabled: default_filler_enabled(),
        }
    }
}

/// Resolve the on-disk path for `settings.toml`. Creates the parent
/// directory on demand so a clean install doesn't fail at first
/// save.
pub fn settings_path() -> Result<PathBuf> {
    let base = dirs::config_dir()
        .ok_or_else(|| anyhow::anyhow!("no platform config dir available"))?;
    let dir = base.join("voixtin");
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("creating settings dir {dir:?}"))?;
    Ok(dir.join("settings.toml"))
}

/// Load settings from disk. Returns defaults on any error
/// (file missing, corrupt, partial) so the app always boots.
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
    match toml::from_str::<AppSettings>(&raw) {
        Ok(s) => {
            log::info!("settings: loaded from {path:?}");
            s
        }
        Err(e) => {
            log::warn!("settings: failed to parse {path:?}: {e}; using defaults");
            AppSettings::default()
        }
    }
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
