//! Forwards `EngineEvent`s from the controller's broadcast onto the
//! webview's `voixtin:event` Tauri event channel.
//!
//! Spawned once at app startup. Subscribes to the controller's
//! broadcast (which the engine-driver thread feeds from the engine's
//! own broadcast). Stays alive for the app's lifetime.

use crate::engine_state::SharedController;
use tauri::Emitter;
use tokio::sync::broadcast::error::RecvError;

pub fn spawn<R: tauri::Runtime>(app: tauri::AppHandle<R>, controller: SharedController) {
    let mut rx = controller.events.subscribe();
    tauri::async_runtime::spawn(async move {
        log::info!("webview event forwarder online");
        loop {
            match rx.recv().await {
                Ok(ev) => {
                    if let Err(e) = app.emit("voixtin:event", &ev) {
                        log::warn!("emit voixtin:event failed: {e}");
                    }
                }
                Err(RecvError::Lagged(n)) => {
                    log::warn!("webview event forwarder lagged by {n} events");
                }
                Err(RecvError::Closed) => {
                    log::info!("controller broadcast closed; webview forwarder exiting");
                    return;
                }
            }
        }
    });
}
