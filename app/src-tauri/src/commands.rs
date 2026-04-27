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
