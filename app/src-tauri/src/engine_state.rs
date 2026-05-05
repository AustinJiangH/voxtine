//! Engine controller — the Send + Sync handle that Tauri's `State<T>`
//! can hold safely.
//!
//! `RunningEngine` is `!Send` on Windows + macOS because CPAL's
//! `Stream` is bound to a single thread (COM apartment / CoreAudio
//! AudioUnit). We can't put it directly into `tauri::State`. Instead
//! we spawn a **dedicated engine thread** with its own current-thread
//! Tokio runtime, give that thread sole ownership of the engine, and
//! talk to it via mpsc commands + a broadcast event stream.
//!
//! Public surface is the `EngineController`, which is just a couple of
//! channel handles and a status RwLock — all Send + Sync.

use anyhow::Result;
use serde::Serialize;
use std::sync::Arc;
use tokio::sync::{broadcast, mpsc, oneshot, RwLock};
use voxtine_core::event::EngineEvent;

/// Status the UI sees. Matches `EngineStatus` in
/// `app/src/lib/tauri.ts`. Internally tagged with `kind`, snake_case
/// variants — same convention as `EngineEvent` over the wire.
///
/// `dead_code` is allowed on the variants because they're constructed
/// across module boundaries (driver pushes them, controller forwards
/// them) and rustc's dead-code analysis can't see across the serde
/// derive into the JSON payload.
#[allow(dead_code)]
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EngineStatus {
    Uninitialized,
    Loading { phase: String, pct: u8 },
    Ready,
    Active,
    Error { message: String },
}

/// What the controller sends to the dedicated engine thread.
pub enum EngineCommand {
    Initialize {
        config: crate::commands::AppEngineConfig,
        /// Snapshot of persisted settings — the engine driver
        /// reads model paths + MCP server configs from this.
        settings: crate::settings::AppSettings,
        reply: oneshot::Sender<Result<(), String>>,
    },
    /// Tear down the running engine (if any) and rebuild with the
    /// supplied config + settings. Used by the settings UI when the
    /// user toggles a knob that affects engine construction (MCP
    /// server enable, model swap, system prompt change, …). The
    /// reply fires after the new engine is up; the UI should treat
    /// it like Initialize for status purposes.
    ///
    /// Differs from sending Shutdown + Initialize because:
    ///   * Single command — no risk of a Start landing between the
    ///     two and racing against a half-torn engine.
    ///   * The engine driver guarantees status transitions Loading
    ///     → Ready (or → Error) so the UI's spinner is right.
    Reinitialize {
        config: crate::commands::AppEngineConfig,
        settings: crate::settings::AppSettings,
        reply: oneshot::Sender<Result<(), String>>,
    },
    Start {
        reply: oneshot::Sender<Result<(), String>>,
    },
    End {
        reply: oneshot::Sender<Result<(), String>>,
    },
    /// Synthesise a phrase through the running TTS engine, bypassing
    /// VAD/STT/LLM. Used by the Voices page's Preview button so users
    /// can hear what a candidate voice or engine sounds like without
    /// committing to a conversation. No-op if the engine isn't built
    /// yet (returns Err so the UI can show a "load the engine first"
    /// hint).
    SpeakText {
        text: String,
        reply: oneshot::Sender<Result<(), String>>,
    },
    /// Hot-swap the cloning reference voice without rebuilding the
    /// engine. Loads the voice from the library on the engine thread
    /// (need filesystem access; shouldn't run on Tauri's command
    /// runtime). Persists `active_voice_id` as a side effect so the
    /// next reinit picks up the same voice. Errs if the engine isn't
    /// built, the voice id doesn't exist, or the engine doesn't
    /// support hot-swap (Kokoro / Piper / Sine — the trait's default
    /// impl returns an actionable error message).
    SetVoiceHot {
        voice_id: String,
        reply: oneshot::Sender<Result<(), String>>,
    },
    /// Sent by the Tauri `CloseRequested` handler so the engine
    /// thread tears the engine down before the process exits.
    Shutdown,
}

/// Send + Sync handle held in `tauri::State`. Tauri commands send
/// `EngineCommand`s through this; the dedicated engine thread does
/// the real work.
pub struct EngineController {
    cmd_tx: mpsc::UnboundedSender<EngineCommand>,
    status: Arc<RwLock<EngineStatus>>,
    /// Forwards every `EngineEvent` from the engine's broadcast onto
    /// a controller-local broadcast so multiple Tauri command threads
    /// can subscribe without contending on the engine's bus.
    pub events: broadcast::Sender<EngineEvent>,
}

impl EngineController {
    pub fn new(
        cmd_tx: mpsc::UnboundedSender<EngineCommand>,
        status: Arc<RwLock<EngineStatus>>,
        events: broadcast::Sender<EngineEvent>,
    ) -> Self {
        Self {
            cmd_tx,
            status,
            events,
        }
    }

    pub async fn snapshot(&self) -> EngineStatus {
        self.status.read().await.clone()
    }

    /// Push a `Loading` status. Used by the driver during `Initialize`
    /// to report progress; exposed publicly so other code paths could
    /// hypothetically push status updates too (none today).
    pub async fn set_status<R: tauri::Runtime>(
        &self,
        app: &tauri::AppHandle<R>,
        status: EngineStatus,
    ) {
        *self.status.write().await = status.clone();
        // Best-effort emit; if the webview isn't listening yet the
        // event is dropped silently — the next status read picks it up.
        let _ = app.emit("voxtine:status", status);
    }

    pub fn send(&self, cmd: EngineCommand) -> Result<(), String> {
        self.cmd_tx
            .send(cmd)
            .map_err(|_| "engine driver thread is gone".to_string())
    }
}

pub type SharedController = Arc<EngineController>;

// `tauri::AppHandle::emit` is the v2 API; bring the trait into scope.
use tauri::Emitter;
