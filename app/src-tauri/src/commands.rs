//! Tauri command handlers.
//!
//! All real engine work lives on the dedicated engine thread (see
//! [`crate::engine_driver`]); commands here just package the request
//! into an `EngineCommand`, await the reply via `oneshot`, and
//! return the result to the webview.
//!
//! Settings + model-list commands are sync — they touch disk only.

use crate::engine_state::{EngineCommand, EngineStatus, SharedController};
use crate::settings::{self, AppSettings, CachedModel};
use crate::voices::{self, VoiceEngineKind, VoiceManifest, VoiceboxProfileSummary};
use serde::Deserialize;
use tokio::sync::oneshot;

/// Engine-shaped initialise config the JS may pass in. Optional
/// fields override the persisted settings; anything `None` falls
/// through to the disk values.
#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct AppEngineConfig {
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub greeting: Option<String>,
    #[serde(default)]
    pub filler_enabled: Option<bool>,
    #[serde(default)]
    pub thinking_sound_enabled: Option<bool>,
}

#[tauri::command]
pub async fn engine_status(
    controller: tauri::State<'_, SharedController>,
) -> Result<EngineStatus, String> {
    Ok(controller.snapshot().await)
}

#[tauri::command]
pub async fn engine_initialize(
    controller: tauri::State<'_, SharedController>,
    config: AppEngineConfig,
) -> Result<(), String> {
    initialize_inner(controller, config, /*reinit=*/ false).await
}

/// Tear down the running engine (if any) and rebuild with the
/// supplied config + the latest persisted settings. Call this from
/// the settings UI after the user toggles a knob that changes
/// engine construction (MCP server enable, model swap, system
/// prompt change, …). The engine emits Loading → Ready (or Error)
/// status transitions just like Initialize, so the UI can reuse
/// its existing spinner.
#[tauri::command]
pub async fn engine_reinitialize(
    controller: tauri::State<'_, SharedController>,
    config: AppEngineConfig,
) -> Result<(), String> {
    initialize_inner(controller, config, /*reinit=*/ true).await
}

async fn initialize_inner(
    controller: tauri::State<'_, SharedController>,
    config: AppEngineConfig,
    reinit: bool,
) -> Result<(), String> {
    // Merge with persisted settings. Explicit fields win, anything
    // unset falls back to disk values. Lets the frontend pass `{}`
    // and have everything come from the user's saved preferences.
    let settings = settings::load();
    let merged = AppEngineConfig {
        system_prompt: config
            .system_prompt
            .or(Some(settings.engine.system_prompt.clone())),
        greeting: config.greeting.or(Some(settings.engine.greeting.clone())),
        filler_enabled: config
            .filler_enabled
            .or(Some(settings.engine.filler_enabled)),
        thinking_sound_enabled: config
            .thinking_sound_enabled
            .or(Some(settings.engine.thinking_sound_enabled)),
    };
    let (reply, rx) = oneshot::channel();
    let cmd = if reinit {
        EngineCommand::Reinitialize {
            config: merged,
            settings,
            reply,
        }
    } else {
        EngineCommand::Initialize {
            config: merged,
            settings,
            reply,
        }
    };
    controller.send(cmd)?;
    rx.await
        .map_err(|_| "engine driver dropped reply".to_string())?
}

#[tauri::command]
pub async fn start_conversation(
    controller: tauri::State<'_, SharedController>,
) -> Result<(), String> {
    let (reply, rx) = oneshot::channel();
    controller.send(EngineCommand::Start { reply })?;
    rx.await.map_err(|_| "engine driver dropped reply".to_string())?
}

#[tauri::command]
pub async fn end_conversation(
    controller: tauri::State<'_, SharedController>,
) -> Result<(), String> {
    let (reply, rx) = oneshot::channel();
    controller.send(EngineCommand::End { reply })?;
    rx.await.map_err(|_| "engine driver dropped reply".to_string())?
}

// ---- Settings commands -----------------------------------------

#[tauri::command]
pub fn get_settings() -> AppSettings {
    settings::load()
}

#[tauri::command]
pub fn update_settings(settings: AppSettings) -> Result<(), String> {
    settings::save(&settings).map_err(|e| format!("{e:#}"))
}

#[tauri::command]
pub fn list_cached_models() -> Vec<CachedModel> {
    settings::list_cached_models()
}

// ---- Voice library commands ------------------------------------
//
// All of these operate on `<voixtin_data_dir>/voices/`. The path is
// resolved per-call so we don't have to thread it through Tauri's
// State — it's cheap (a few `dirs::config_dir` lookups) and keeps the
// command bodies small.

/// List every voice in the local library, newest-first.
#[tauri::command]
pub fn list_voices() -> Result<Vec<VoiceManifest>, String> {
    let root = settings::voices_dir().map_err(|e| format!("{e:#}"))?;
    voices::list_voices(&root).map_err(|e| format!("{e:#}"))
}

/// Add a voice from in-memory WAV bytes the frontend has already
/// read off disk. We take bytes (not a path) because the webview's
/// `<input type=file>` API surfaces a `File` object, not a real
/// filesystem path — Tauri 2's plugin-dialog would give us a path,
/// but pulling that plugin in is more weight than the alternative
/// of just shipping the bytes through IPC. WAV files are small
/// (~100 KB-1 MB for a typical 5-15 s reference) so the IPC round
/// trip is fine.
#[tauri::command]
pub fn add_voice_from_upload(
    name: String,
    audio_bytes: Vec<u8>,
    transcript: String,
    engine: VoiceEngineKind,
    language: Option<String>,
) -> Result<VoiceManifest, String> {
    let root = settings::voices_dir().map_err(|e| format!("{e:#}"))?;
    voices::add_voice_from_bytes(&root, &name, &audio_bytes, &transcript, engine, language)
        .map_err(|e| format!("{e:#}"))
}

/// Delete a voice. Idempotent — returns `Ok` even if the voice was
/// already gone (the UI may race a double-click on the trash icon).
/// If the deleted voice is currently active, also clears
/// `active_voice_id` so the next engine reinit falls back to the
/// engine's built-in default voice.
#[tauri::command]
pub fn delete_voice(id: String) -> Result<(), String> {
    let root = settings::voices_dir().map_err(|e| format!("{e:#}"))?;
    voices::delete_voice(&root, &id).map_err(|e| format!("{e:#}"))?;
    let mut s = settings::load();
    if s.active_voice_id.as_deref() == Some(id.as_str()) {
        s.active_voice_id = None;
        if let Err(e) = settings::save(&s) {
            log::warn!("voices: failed to clear active_voice_id after delete: {e:#}");
        }
    }
    Ok(())
}

/// Look at the local Voicebox install (if any) and return a friendly
/// summary of every profile it knows about. Empty `Vec` when no
/// Voicebox install is detected — the UI uses that as the
/// "show install hint" signal.
#[tauri::command]
pub fn import_from_voicebox() -> Result<Vec<VoiceboxProfileSummary>, String> {
    voices::list_voicebox_profiles().map_err(|e| format!("{e:#}"))
}

/// Materialise N Voicebox profiles into the local voice library.
/// Skips profile ids that fail to import (e.g. preset / designed
/// profiles, or samples missing on disk) — the UI surfaces the count
/// of successful imports vs. requested.
#[tauri::command]
pub fn import_voicebox_profiles(
    profile_ids: Vec<String>,
    engine: VoiceEngineKind,
) -> Result<Vec<VoiceManifest>, String> {
    let root = settings::voices_dir().map_err(|e| format!("{e:#}"))?;
    Ok(voices::import_voicebox_profiles(&root, &profile_ids, engine))
}

/// Set (or clear) the active voice id. Persists through `AppSettings`
/// so it survives an app restart. Engine reinit picks it up on the
/// next call — this command does NOT trigger reinit on its own;
/// the frontend chains a `engine_reinitialize` after when the user
/// wants the change applied immediately.
#[tauri::command]
pub fn set_active_voice(id: Option<String>) -> Result<(), String> {
    let mut s = settings::load();
    s.active_voice_id = id;
    settings::save(&s).map_err(|e| format!("{e:#}"))
}

/// Convenience getter — `get_settings()` already exposes the field,
/// but the frontend's voice-picker only needs this single value, so
/// shipping a dedicated command is friendlier than fetching the
/// whole settings struct. Mirrors `get_settings` shape (sync, no
/// engine state needed).
#[tauri::command]
pub fn get_active_voice() -> Option<String> {
    settings::load().active_voice_id
}
