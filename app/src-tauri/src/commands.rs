//! Tauri command handlers.
//!
//! All real work lives on the dedicated engine thread (see
//! [`crate::engine_driver`]); commands here just package the request
//! into an `EngineCommand`, await the reply via `oneshot`, and return
//! the result to the webview.

use crate::engine_state::{EngineCommand, EngineStatus, SharedController};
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
    let (reply, rx) = oneshot::channel();
    controller.send(EngineCommand::Initialize { config, reply })?;
    rx.await.map_err(|_| "engine driver dropped reply".to_string())?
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
