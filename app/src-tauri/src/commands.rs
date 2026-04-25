//! Tauri command handlers.
//!
//! All real work lives on the dedicated engine thread (see
//! [`crate::engine_driver`]); commands here just package the request
//! into an `EngineCommand`, await the reply via `oneshot`, and return
//! the result to the webview.

use crate::engine_state::{EngineCommand, EngineStatus, SharedController};
use crate::settings::{self, AppSettings};
use serde::Deserialize;
use tokio::sync::oneshot;

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct AppEngineConfig {
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub greeting: Option<String>,
    #[serde(default)]
    pub filler_enabled: Option<bool>,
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
    // Merge with persisted settings: explicit fields in `config`
    // win, anything unset falls back to disk values. Lets the
    // frontend pass `{}` and have everything come from the user's
    // saved preferences.
    let s = settings::load();
    let merged = AppEngineConfig {
        system_prompt: config.system_prompt.or(Some(s.system_prompt)),
        greeting: config.greeting.or(Some(s.greeting)),
        filler_enabled: config.filler_enabled.or(Some(s.filler_enabled)),
    };
    let (reply, rx) = oneshot::channel();
    controller.send(EngineCommand::Initialize {
        config: merged,
        reply,
    })?;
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
//
// `get_settings` reads the persisted file. `update_settings` writes
// to disk. The engine doesn't pick up changes until the next
// `engine_initialize` (or app restart) — settings persistence is
// independent of engine lifecycle on purpose, since reloading the
// LLM mid-session would be jarring.

#[tauri::command]
pub fn get_settings() -> AppSettings {
    settings::load()
}

#[tauri::command]
pub fn update_settings(settings: AppSettings) -> Result<(), String> {
    settings::save(&settings).map_err(|e| format!("{e:#}"))
}
