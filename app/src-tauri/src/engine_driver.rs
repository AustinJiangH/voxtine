//! Dedicated engine thread.
//!
//! Spawns an OS thread at app startup that runs a current-thread
//! Tokio runtime + a `LocalSet` so it can host `!Send` types
//! (`RunningEngine` and friends). The thread owns the engine for its
//! full lifetime; communication is via the channels defined in
//! [`crate::engine_state`].
//!
//! Why a dedicated thread instead of running on Tauri's main runtime:
//! * `RunningEngine` holds a CPAL `Stream` which is `!Send` on
//!   Windows and macOS. Tauri's `State<T>` requires `Send + Sync`.
//! * Putting the engine on its own thread sidesteps that entirely
//!   and gives us a clean ownership model — the engine has one home,
//!   and every other code path goes through channels.
//!
//! The driver loop is sequential: one command at a time, no
//! concurrent engine mutations. Plenty for the consumer-app workload
//! (a single user clicks Initialize / Start / End — no parallelism
//! required).

use crate::commands::AppEngineConfig;
use crate::engine_state::{EngineCommand, EngineStatus, SharedController};
use anyhow::{Context, Result};
use std::sync::Arc;
use std::thread;
use tokio::sync::{broadcast, mpsc, RwLock};
use voxtine_core::audio::{FillerConfig, GreetingConfig};
use voxtine_core::engine::NoOpHandler;
use voxtine_core::event::EngineEvent;
use voxtine_core::settings::{
    LlmSettings, ModelsSettings, Settings, SttSettings, TtsSettings, VadSettings,
};
use voxtine_core::RunningEngine;

/// Kick off the dedicated engine thread + return the controller
/// handle. Call once at app startup.
pub fn launch<R: tauri::Runtime>(app: tauri::AppHandle<R>) -> SharedController {
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel::<EngineCommand>();
    let status = Arc::new(RwLock::new(EngineStatus::Uninitialized));
    let (events_tx, _) = broadcast::channel::<EngineEvent>(512);

    let controller = Arc::new(crate::engine_state::EngineController::new(
        cmd_tx,
        status.clone(),
        events_tx.clone(),
    ));

    let driver_app = app.clone();
    let driver_controller = controller.clone();
    let driver_status = status.clone();
    let driver_events = events_tx.clone();
    // Held only to recover from a panic / setup error and report it
    // back to the UI. Released as soon as the thread exits cleanly.
    let recovery_app = app.clone();
    let recovery_controller = controller.clone();
    thread::Builder::new()
        .name("voxtine-engine".into())
        .spawn(move || {
            // Catch any panic inside the driver loop and surface it
            // as `EngineStatus::Error` instead of leaving the UI
            // staring at a stale "Loading…" forever. Without this,
            // a panic anywhere in run_driver would unwind, kill the
            // thread, and the only signal Tauri would see is mpsc
            // sends starting to fail with no user-visible feedback.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        log::error!(
                            "engine thread: tokio runtime build failed: {e}"
                        );
                        return Err(format!("tokio runtime build: {e}"));
                    }
                };
                let local = tokio::task::LocalSet::new();
                local.block_on(&rt, async move {
                    run_driver(
                        driver_app,
                        driver_controller,
                        driver_status,
                        driver_events,
                        cmd_rx,
                    )
                    .await;
                });
                Ok(())
            }));

            match result {
                Ok(Ok(())) => {
                    log::info!("engine thread exiting cleanly");
                }
                Ok(Err(e)) => {
                    log::error!("engine thread setup failed: {e}");
                    push_fatal_status(&recovery_app, &recovery_controller, e);
                }
                Err(panic_payload) => {
                    let msg = panic_message(&panic_payload);
                    log::error!("engine thread panicked: {msg}");
                    push_fatal_status(
                        &recovery_app,
                        &recovery_controller,
                        format!("engine thread panicked: {msg}"),
                    );
                }
            }
        })
        .expect("failed to spawn voxtine-engine thread");

    controller
}

/// Best-effort status push from a non-async context. Spawns a
/// detached task on Tauri's runtime so the call works even though
/// we're outside the engine thread's local runtime here.
fn push_fatal_status<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    controller: &SharedController,
    message: String,
) {
    let app = app.clone();
    let controller = controller.clone();
    tauri::async_runtime::spawn(async move {
        controller
            .set_status(&app, EngineStatus::Error { message })
            .await;
    });
}

/// Extract a human-readable panic message from `catch_unwind`'s
/// payload. Panics carry either `&str` or `String`; anything else
/// gets a generic label.
fn panic_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "<non-string panic payload>".to_string()
    }
}

/// Driver loop: process commands until shutdown or channel close.
async fn run_driver<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
    controller: SharedController,
    status: Arc<RwLock<EngineStatus>>,
    events_tx: broadcast::Sender<EngineEvent>,
    mut cmd_rx: mpsc::UnboundedReceiver<EngineCommand>,
) {
    let mut engine: Option<RunningEngine> = None;

    while let Some(cmd) = cmd_rx.recv().await {
        match cmd {
            EngineCommand::Initialize {
                config,
                settings,
                reply,
            } => {
                if engine.is_some() {
                    let _ = reply.send(Err(
                        "engine is already initialized — use engine_reinitialize to swap settings"
                            .into(),
                    ));
                    continue;
                }
                let result = build_and_install(
                    &app,
                    &controller,
                    &status,
                    &events_tx,
                    config,
                    settings,
                    &mut engine,
                )
                .await;
                if let Err(ref msg) = result {
                    log::error!("engine init failed: {msg}");
                    controller
                        .set_status(
                            &app,
                            EngineStatus::Error {
                                message: msg.clone(),
                            },
                        )
                        .await;
                }
                let _ = reply.send(result);
            }
            EngineCommand::Reinitialize {
                config,
                settings,
                reply,
            } => {
                // Snapshot whether a conversation was active BEFORE we
                // tear the engine down. The new engine starts with
                // `conversation_active = false` (its pipeline initialises
                // that way), so even though the UI may have been in the
                // Active state moments ago, the new pipeline silently
                // drops every audio frame until something sends
                // `ConversationCommand::Start`. Without this auto-resume
                // the user lands in a mute "looks active but isn't"
                // state where the mic indicator stays green but no
                // speech reaches STT — visible to the user as "the
                // conversation became unresponsive after I switched the
                // voice model." See pipeline/direct.rs handle_audio_frame
                // for the silent-drop site.
                let was_active = matches!(
                    controller.snapshot().await,
                    EngineStatus::Active
                );
                // Tear down the existing engine first. If it fails
                // we still try to build the new one — the worst
                // case is the old engine leaks a few JoinHandles
                // (CPAL stream auto-closes via Drop on the
                // keep_alive list) and the new engine takes over
                // the device. Better than refusing to reinitialize
                // because shutdown was flaky.
                if let Some(prev) = engine.take() {
                    log::info!(
                        "engine: reinitialize — tearing down running engine (was_active={was_active})"
                    );
                    if let Err(err) = prev.shutdown() {
                        log::warn!("engine: prior shutdown failed during reinitialize: {err:#}");
                    }
                }
                let result = build_and_install(
                    &app,
                    &controller,
                    &status,
                    &events_tx,
                    config,
                    settings,
                    &mut engine,
                )
                .await;
                match result.as_ref() {
                    Err(msg) => {
                        log::error!("engine reinit failed: {msg}");
                        controller
                            .set_status(
                                &app,
                                EngineStatus::Error {
                                    message: msg.clone(),
                                },
                            )
                            .await;
                    }
                    Ok(()) if was_active => {
                        // Auto-resume: re-issue Start on the new engine
                        // so the new pipeline's `conversation_active`
                        // flips to true and audio frames stop being
                        // silently dropped. Match the explicit Start
                        // path's behaviour (push Active status on
                        // success) so the UI reflects the new state
                        // without a Ready→Active flicker.
                        if let Some(e) = engine.as_ref() {
                            match e.start_conversation().await {
                                Ok(()) => {
                                    log::info!(
                                        "engine: reinitialize — auto-resumed conversation on new engine"
                                    );
                                    controller
                                        .set_status(&app, EngineStatus::Active)
                                        .await;
                                }
                                Err(err) => {
                                    log::warn!(
                                        "engine: reinitialize — auto-resume failed, leaving Ready: {err:#}"
                                    );
                                }
                            }
                        }
                    }
                    Ok(()) => {}
                }
                let _ = reply.send(result);
            }
            EngineCommand::Start { reply } => {
                // Refuse to start if the engine is in an Error
                // state — a queued Start that landed after a failed
                // End would otherwise run against a half-broken
                // engine and produce a worse error. The user has to
                // restart the app to clear an Error.
                let current = controller.snapshot().await;
                let result = if matches!(current, EngineStatus::Error { .. }) {
                    Err(
                        "engine is in an error state; restart the app to recover"
                            .to_string(),
                    )
                } else {
                    match engine.as_ref() {
                        None => Err("engine not initialized".to_string()),
                        Some(e) => match e.start_conversation().await {
                            Ok(()) => {
                                controller
                                    .set_status(&app, EngineStatus::Active)
                                    .await;
                                Ok(())
                            }
                            Err(err) => Err(format!("{err:#}")),
                        },
                    }
                };
                let _ = reply.send(result);
            }
            EngineCommand::End { reply } => {
                // Push the Ready status BEFORE awaiting the engine —
                // end_conversation goes through the pipeline command
                // channel and finishes asynchronously, so the UI was
                // briefly seeing stale "active" or worse during the
                // gap. Optimistic transition fixes the "Preparing
                // engine…" flash users reported after hangup. If
                // end_conversation fails (rare), we swap to Error.
                if engine.is_some() {
                    controller
                        .set_status(&app, EngineStatus::Ready)
                        .await;
                    log::info!("engine: end_conversation requested");
                }
                let result = match engine.as_ref() {
                    None => Err("engine not initialized".to_string()),
                    Some(e) => match e.end_conversation().await {
                        Ok(()) => Ok(()),
                        Err(err) => {
                            let msg = format!("{err:#}");
                            controller
                                .set_status(
                                    &app,
                                    EngineStatus::Error {
                                        message: msg.clone(),
                                    },
                                )
                                .await;
                            Err(msg)
                        }
                    },
                };
                let _ = reply.send(result);
            }
            EngineCommand::SpeakText { text, reply } => {
                let result = match engine.as_ref() {
                    None => Err("engine not initialized — load a model first".to_string()),
                    Some(e) => match e.speak_text(text).await {
                        Ok(()) => Ok(()),
                        Err(err) => Err(format!("{err:#}")),
                    },
                };
                let _ = reply.send(result);
            }
            EngineCommand::SetVoiceHot { voice_id, reply } => {
                let result = handle_set_voice_hot(engine.as_ref(), &voice_id).await;
                let _ = reply.send(result);
            }
            EngineCommand::Shutdown => {
                if let Some(e) = engine.take() {
                    if let Err(err) = e.shutdown() {
                        log::warn!("engine shutdown failed: {err:#}");
                    }
                }
                break;
            }
        }
    }
    log::info!("engine driver loop exited");
}

/// Resolve a voice id to a `VoiceReference` and hot-swap it onto the
/// running engine. Persists `active_voice_id` so the next reinit
/// picks up the same voice — without this, a hot-swap would be
/// invisible after restart.
///
/// Returns a user-facing error string. Failure modes:
/// * Engine not built yet.
/// * Voice id has no manifest on disk (deleted out of band).
/// * Audio file missing (corrupt voice directory).
/// * Engine doesn't support hot-swap (Kokoro / Piper — the trait's
///   default impl returns a specific error; we surface it).
async fn handle_set_voice_hot(
    engine: Option<&voxtine_core::RunningEngine>,
    voice_id: &str,
) -> Result<(), String> {
    let engine = engine.ok_or_else(|| "engine not initialized — load a model first".to_string())?;
    let voices_root = crate::settings::voices_dir().map_err(|e| format!("{e:#}"))?;
    let manifest = crate::voices::get_voice(&voices_root, voice_id)
        .map_err(|e| format!("{e:#}"))?
        .ok_or_else(|| format!("voice {voice_id:?} no longer exists"))?;
    let audio_path = crate::voices::audio_path(&voices_root, &manifest.id);
    let voice_ref = voxtine_core::inference::voice::VoiceReference::load_wav(
        &audio_path,
        manifest.transcript.clone(),
    )
    .map_err(|e| format!("loading voice {:?}: {e:#}", manifest.name))?;
    engine
        .set_active_voice(voice_ref)
        .await
        .map_err(|e| format!("{e:#}"))?;
    // Persist the active voice id only after the swap succeeded —
    // otherwise a "you've switched to voice X" indicator would lie if
    // the engine rejected the swap (e.g. Kokoro engine + Chatterbox
    // voice).
    crate::settings::modify(|s| {
        s.active_voice_id = Some(voice_id.to_string());
        Ok(())
    })
    .map_err(|e| format!("persisting active voice: {e:#}"))?;
    log::info!(
        "engine: hot-swapped voice to {:?} ({})",
        manifest.name,
        manifest.id
    );
    Ok(())
}

/// The expensive bit: resolve model paths, build the engine, install
/// it into the driver-local slot, and start the event-forwarder task.
async fn build_and_install<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    controller: &SharedController,
    _status: &Arc<RwLock<EngineStatus>>,
    events_tx: &broadcast::Sender<EngineEvent>,
    config: AppEngineConfig,
    settings: crate::settings::AppSettings,
    slot: &mut Option<RunningEngine>,
) -> Result<(), String> {
    macro_rules! push {
        ($phase:expr, $pct:expr) => {
            controller
                .set_status(
                    app,
                    EngineStatus::Loading {
                        phase: $phase.to_string(),
                        pct: $pct,
                    },
                )
                .await;
        };
    }

    push!("Finding models", 5);
    // Settings-supplied model paths win over env-var fallbacks
    // (which themselves win over the built-in defaults).
    let paths = resolve_paths(&settings.models).map_err(|e| format!("{e:#}"))?;

    // Resolve the active voice (if any) to a `VoiceReference` so the
    // TTS settings builder can wire it into Chatterbox. Failures here
    // are logged + ignored: a bad voice id (e.g. file deleted out of
    // band) shouldn't prevent the engine from booting — we fall back
    // to the engine's built-in voice and the user sees a warning in
    // the log.
    let active_voice = resolve_active_voice(&settings);

    push!("Configuring", 15);
    // Developer escape hatches. Settings file is the source of truth;
    // the historical env vars (`VOXTINE_DISABLE_VPIO`,
    // `VOXTINE_DISABLE_COREML`) still override when set so existing
    // CLI workflows / test scripts keep working without code change.
    let disable_vpio = env_truthy("VOXTINE_DISABLE_VPIO")
        .unwrap_or(settings.advanced.disable_vpio);
    let disable_coreml = env_truthy("VOXTINE_DISABLE_COREML")
        .unwrap_or(settings.advanced.disable_coreml);
    let core_settings =
        build_engine_settings(&paths, active_voice, disable_coreml, &settings.models)?;

    push!("Loading models", 30);
    let mut builder = core_settings
        .build_direct()
        .map_err(|e| format!("build_direct: {e:#}"))?
        .auto_audio_io(disable_vpio)
        .map_err(|e| format!("auto_audio_io: {e:#}"))?
        .with_manual_start();

    if let Some(prompt) = config.system_prompt.as_deref().filter(|s| !s.is_empty()) {
        builder = builder.with_system_prompt(prompt);
    }
    // Thinking-mode toggle. Precedence: per-call `config` override
    // beats the persisted `settings.engine.thinking_enabled`. Default
    // is false (suppress reasoning blocks for low-latency turns).
    let thinking_enabled = config
        .thinking_enabled
        .unwrap_or(settings.engine.thinking_enabled);
    builder = builder.with_thinking(thinking_enabled);
    log::info!("engine: thinking_enabled={thinking_enabled}");
    if let Some(text) = config
        .greeting
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        builder = builder.with_greeting(GreetingConfig::text(text));
    }
    // Thinking sound takes precedence over filler when both are
    // enabled. The two surfaces are mutually exclusive at the engine
    // level (the sink concatenates rather than mixes) and thinking
    // sound covers a longer, more variable wait — better for the
    // STT + LLM-prefill window we're trying to mask. Filler stays
    // available as the fallback when users explicitly turn the
    // thinking sound off.
    let thinking_on = config.thinking_sound_enabled.unwrap_or(true);
    let filler_on = config.filler_enabled.unwrap_or(true);
    if thinking_on {
        // Build the thinking-sound buffer at the sink's actual rate
        // so we don't have to hardcode 48 kHz here and then break
        // later when a CPAL config option changes the sink. The
        // builder errors on rate mismatch (Phase G review fix), so
        // this is the only safe way to wire it.
        let sink_rate = builder.sink_rate().ok_or_else(|| {
            "engine: thinking sound requested but sink isn't wired yet".to_string()
        })?;
        builder = builder.with_thinking_sound(
            voxtine_core::audio::voice_ux::ThinkingSoundConfig::soft_breath(sink_rate),
        );
        if filler_on {
            log::info!("engine: filler skipped — thinking sound takes precedence");
        }
    } else if filler_on {
        builder = builder.with_filler(FillerConfig::default_phrases());
    }

    // MCP registry from settings. Each enabled server entry maps
    // to one stdio MCP client. The legacy `VOXTINE_MCP_FILESYSTEM_ROOT`
    // env var is honoured as a fallback if no servers are
    // configured in settings — keeps the demo flow working out of
    // the box on a fresh install.
    push!("Connecting tools", 75);
    if let Some(registry) = build_mcp_registry(&settings.mcp).await {
        log::info!(
            "engine: MCP registry ready with {} tool(s)",
            registry.tool_defs().len()
        );
        builder = builder.with_mcp_registry(registry);
    }

    // builder.run() is synchronous and blocks here for the
    // duration of the LLM cache prime (10–30s on a cold cache for
    // a 4B model) plus filler audio pre-render (~10s for the
    // default 5-phrase bank on Kokoro). The user used to see this
    // as "stuck at 90%". We split the message so the wait is
    // attributable; the rust-side log line below corroborates
    // progress in the terminal.
    push!("Warming up", 90);
    log::info!("engine: builder.run() — priming LLM + pre-rendering filler");
    let engine = builder
        .run(NoOpHandler)
        .map_err(|e| format!("run: {e:#}"))?;
    log::info!("engine: builder.run() returned, engine is up");

    // Spawn the event forwarder before installing so the first
    // events the engine emits are captured.
    let mut rx = engine.subscribe();
    let events_tx = events_tx.clone();
    tokio::task::spawn_local(async move {
        loop {
            match rx.recv().await {
                Ok(ev) => {
                    let _ = events_tx.send(ev);
                }
                Err(broadcast::error::RecvError::Lagged(n)) => {
                    log::warn!(
                        "engine driver event forwarder lagged by {n} events"
                    );
                }
                Err(broadcast::error::RecvError::Closed) => {
                    log::info!("engine broadcast closed; forwarder exiting");
                    return;
                }
            }
        }
    });

    *slot = Some(engine);
    controller.set_status(app, EngineStatus::Ready).await;
    log::info!("engine ready");
    Ok(())
}

/// Pull together the same path-resolution logic the talking_demo uses.
/// For v1 we read the same env vars + fall back to platform cache —
/// the app stays compatible with whatever model layout the user
/// already has working in the demo.
struct ResolvedPaths {
    models_root: std::path::PathBuf,
    /// User-chosen Whisper model. Either a directory (ONNX bundle —
    /// e.g. `whisper-base.en/`) or a `.bin` file (GGML — e.g.
    /// `whisper-ggml/ggml-large-v3-turbo.bin`). The engine driver
    /// inspects the path's extension to pick `WhisperCpp` (`.bin`)
    /// vs `WhisperOnnx` (directory).
    stt_whisper: std::path::PathBuf,
    vad_file: std::path::PathBuf,
    llm_file: std::path::PathBuf,
    piper_voice: std::path::PathBuf,
    kokoro_model: std::path::PathBuf,
}

/// Resolve per-backend paths. Precedence (high → low):
///   1. Settings.toml `[models]` section (UI-set value)
///   2. `VOXTINE_*` env var
///   3. Platform cache dir + built-in default filename
///
/// Empty strings in settings are treated as "unset" so the user can
/// clear a value to fall back without deleting the line.
fn resolve_paths(models: &crate::settings::ModelSettings) -> Result<ResolvedPaths> {
    use std::env;
    use std::path::PathBuf;
    use voxtine_core::settings::platform_cache_dir;

    let models_root = match env::var_os("VOXTINE_MODEL_DIR") {
        Some(p) => PathBuf::from(p),
        None => platform_cache_dir().context("resolving platform cache dir")?,
    };
    if !models_root.exists() {
        std::fs::create_dir_all(&models_root)
            .with_context(|| format!("creating model dir {models_root:?}"))?;
    }

    let pick = |setting: &str, env_var: &str, default: &str| -> PathBuf {
        // Settings value: empty = unset.
        if !setting.trim().is_empty() {
            let pb = PathBuf::from(setting);
            return if pb.is_absolute() {
                pb
            } else {
                models_root.join(pb)
            };
        }
        match env::var_os(env_var) {
            Some(p) => {
                let pb = PathBuf::from(p);
                if pb.is_absolute() {
                    pb
                } else {
                    models_root.join(pb)
                }
            }
            None => models_root.join(default),
        }
    };

    Ok(ResolvedPaths {
        // One STT slot. The `models.stt` value can name either an
        // ONNX directory (e.g. `whisper-base.en` or
        // `whisper-large-v3-turbo`) or a GGML file (e.g.
        // `whisper-ggml/ggml-base.en.bin`). The default points at the
        // GGML base.en path; existing settings.toml files that name
        // an ONNX directory are honoured and route to the WhisperOnnx
        // backend instead — see `build_engine_settings`.
        stt_whisper: pick(
            &models.stt,
            "VOXTINE_WHISPER_MODEL",
            "whisper-ggml/ggml-base.en.bin",
        ),
        vad_file: pick(&models.vad, "VOXTINE_VAD_FILE", "silero-vad/silero_vad.onnx"),
        llm_file: pick(
            &models.llm,
            "VOXTINE_LLM_MODEL",
            "llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        ),
        piper_voice: pick(
            &models.tts_piper,
            "VOXTINE_PIPER_VOICE",
            "piper/uk_UA-ukrainian_tts-medium/voice.onnx",
        ),
        kokoro_model: pick(
            &models.tts_kokoro,
            "VOXTINE_KOKORO_MODEL",
            "kokoro/model_quantized.onnx",
        ),
        models_root,
    })
}

/// Per-server timeout for the rmcp handshake. `npx` cold-installs
/// a missing package on first run which can take >10s on a slow
/// network; 30s is a safe upper bound for "the server isn't
/// actually going to come up." A bad server that exceeds this
/// gets logged + skipped rather than blocking the whole engine
/// startup.
const MCP_CONNECT_TIMEOUT_SECS: u64 = 30;

/// Build an `McpServerRegistry` from settings + env-var fallback.
/// Returns `None` if there's nothing configured OR if every
/// configured server failed to connect within the timeout.
///
/// We connect each server INDIVIDUALLY (not via core's
/// `McpSettings::build_registry` which is sequential + has no
/// per-server timeout) so a single hung server can't block the
/// rest. Failed servers are logged and skipped; the engine boots
/// with whatever connected.
async fn build_mcp_registry(
    mcp: &crate::settings::McpSettings,
) -> Option<std::sync::Arc<voxtine_core::mcp::McpServerRegistry>> {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Duration;
    use voxtine_core::mcp::{
        McpClient, McpServerConfig, McpServerRegistry, McpStdioTransport,
        McpTransportConfig,
    };

    fn to_core_config(s: &crate::settings::McpServer) -> McpServerConfig {
        McpServerConfig {
            label: s.name.clone(),
            transport: McpTransportConfig::Stdio(McpStdioTransport {
                command: s.command.clone(),
                args: s.args.clone(),
                env: s.env.clone(),
                working_dir: s
                    .working_dir
                    .as_ref()
                    .filter(|p| !p.trim().is_empty())
                    .map(PathBuf::from),
            }),
            enabled_tools: Vec::new(),
            default_tool_timeout: std::time::Duration::from_secs(30),
        }
    }

    let mut configs: Vec<McpServerConfig> = mcp
        .servers
        .iter()
        .filter(|s| s.enabled)
        .map(to_core_config)
        .collect();

    // Legacy env-var fallback: if no servers are configured in
    // settings, honour `VOXTINE_MCP_FILESYSTEM_ROOT` so the demo
    // flow keeps working on a clean install.
    if configs.is_empty() {
        if let Ok(root) = std::env::var("VOXTINE_MCP_FILESYSTEM_ROOT") {
            log::info!("engine: MCP from env: filesystem @ {root}");
            configs.push(McpServerConfig {
                label: "filesystem".into(),
                transport: McpTransportConfig::Stdio(McpStdioTransport {
                    command: npx_command(),
                    args: vec![
                        "-y".to_string(),
                        "@modelcontextprotocol/server-filesystem".to_string(),
                        root,
                    ],
                    env: std::collections::HashMap::new(),
                    working_dir: None,
                }),
                enabled_tools: Vec::new(),
                default_tool_timeout: std::time::Duration::from_secs(30),
            });
        }
    }

    if configs.is_empty() {
        return None;
    }

    let mut builder = McpServerRegistry::builder();
    let per_server = Duration::from_secs(MCP_CONNECT_TIMEOUT_SECS);
    // Global cap so N hung servers can't multiply the worst-case
    // boot time. With 5 hung servers at 30s each we'd otherwise
    // wait 150s; cap the whole loop at 60s.
    let global_budget = Duration::from_secs(60);
    let started = std::time::Instant::now();
    for cfg in &configs {
        if started.elapsed() >= global_budget {
            log::warn!(
                "engine: MCP global connect budget exceeded; skipping \
                 remaining server(s)"
            );
            break;
        }
        log::info!("engine: connecting MCP server '{}'…", cfg.label);
        let connect = voxtine_core::mcp::rmcp_client::RmcpClient::connect(cfg);
        match tokio::time::timeout(per_server, connect).await {
            Ok(Ok(client)) => {
                log::info!(
                    "engine: MCP server '{}' connected ({} tool(s))",
                    cfg.label,
                    client.tools().len()
                );
                builder = builder.add_client(client as Arc<dyn McpClient>);
            }
            Ok(Err(e)) => {
                log::warn!(
                    "engine: MCP server '{}' failed to connect: {e:#}; skipping",
                    cfg.label
                );
            }
            Err(_) => {
                log::warn!(
                    "engine: MCP server '{}' connect timed out after {}s; \
                     skipping (engine will boot without it)",
                    cfg.label,
                    MCP_CONNECT_TIMEOUT_SECS
                );
            }
        }
    }

    let registry = builder.build();
    if registry.tool_defs().is_empty() {
        log::warn!(
            "engine: no MCP servers connected — booting without MCP"
        );
        return None;
    }
    Some(Arc::new(registry))
}

fn npx_command() -> String {
    if cfg!(target_os = "windows") {
        "npx.cmd".into()
    } else {
        "npx".into()
    }
}

/// Resolved active voice — either a concrete cloning reference (with
/// the engine kind it targets) or `None` to fall back to the built-in
/// voice. We do this resolution once at engine-build time rather than
/// inline in `build_engine_settings` so the failure path (missing
/// WAV, unreadable manifest, etc.) is centralised + always logs.
struct ActiveVoice {
    engine: crate::voices::VoiceEngineKind,
    /// `None` for non-cloning engines (Kokoro / Sine) — the WAV
    /// exists on disk but isn't fed into TTS construction.
    reference: Option<voxtine_core::inference::voice::VoiceReference>,
    /// Carried through for diagnostics + the (eventual) Kokoro path
    /// where `name` doubles as the preset voice id.
    #[allow(dead_code)]
    name: String,
    /// BCP-47 language tag from the manifest (`"en"`, `"en-US"`, etc.)
    /// or `None` when the user didn't pick one. Used by the Qwen3-TTS
    /// arm — that engine is multilingual and needs an explicit
    /// language at engine-build time. Other engines ignore it.
    language: Option<String>,
}

/// Read the active voice id out of `AppSettings`, look it up in the
/// voice library, and load the WAV. Failures (no active voice, voice
/// id no longer exists, audio file missing on disk, manifest
/// unreadable) all collapse to `None` with a `warn!` so engine boot
/// continues without it.
fn resolve_active_voice(
    settings: &crate::settings::AppSettings,
) -> Option<ActiveVoice> {
    let id = settings.active_voice_id.as_deref()?;
    let voices_root = match crate::settings::voices_dir() {
        Ok(d) => d,
        Err(e) => {
            log::warn!("active_voice: cannot resolve voices dir: {e:#}");
            return None;
        }
    };
    let manifest = match crate::voices::get_voice(&voices_root, id) {
        Ok(Some(m)) => m,
        Ok(None) => {
            log::warn!(
                "active_voice: id={id} has no manifest on disk — \
                 falling back to engine default voice"
            );
            return None;
        }
        Err(e) => {
            log::warn!(
                "active_voice: failed to read manifest for {id}: {e:#}; \
                 falling back to engine default"
            );
            return None;
        }
    };
    // Cloning architectures need a (audio, transcript) pair. Non-
    // cloning engines (Kokoro / Sine) don't load anything from the
    // voice library at engine-build time today — we still report the
    // active voice's existence so the caller can short-circuit if it
    // wants to surface the choice in logs.
    let reference = match manifest.engine {
        crate::voices::VoiceEngineKind::Chatterbox
        | crate::voices::VoiceEngineKind::ChatterboxMultilingual
        | crate::voices::VoiceEngineKind::Qwen3Tts => {
            let audio = crate::voices::audio_path(&voices_root, &manifest.id);
            match voxtine_core::inference::voice::VoiceReference::load_wav(
                &audio,
                manifest.transcript.clone(),
            ) {
                Ok(v) => {
                    log::info!(
                        "active_voice: loaded {:?} reference {:?} ({} samples @ {} Hz)",
                        manifest.engine,
                        manifest.name,
                        v.samples.len(),
                        v.sample_rate,
                    );
                    Some(v)
                }
                Err(e) => {
                    log::warn!(
                        "active_voice: failed to load WAV for {id}: {e:#}; \
                         falling back to engine default"
                    );
                    return None;
                }
            }
        }
        crate::voices::VoiceEngineKind::Kokoro
        | crate::voices::VoiceEngineKind::Sine => None,
    };
    Some(ActiveVoice {
        engine: manifest.engine,
        reference,
        name: manifest.name,
        language: manifest.language,
    })
}

/// Read a "yes/no" env var the way the engine used to interpret
/// `VOXTINE_DISABLE_*` flags: `1` / `true` / `yes` / `on`
/// (case-insensitive) → `Some(true)`; `0` / `false` / `no` / `off` /
/// empty → `Some(false)`; unset → `None`. Returning `Option<bool>`
/// (rather than `bool`) lets the caller distinguish "env explicitly
/// said off" from "no env override" — only the latter falls back to
/// the persisted setting.
fn env_truthy(key: &str) -> Option<bool> {
    let raw = std::env::var(key).ok()?;
    let v = raw.trim().to_ascii_lowercase();
    match v.as_str() {
        "" => Some(false),
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        other => {
            log::warn!(
                "engine: ignoring unrecognised value for env {key}={other:?}; \
                 using persisted setting"
            );
            None
        }
    }
}

fn build_engine_settings(
    paths: &ResolvedPaths,
    active_voice: Option<ActiveVoice>,
    disable_coreml: bool,
    models: &crate::settings::ModelSettings,
) -> Result<Settings, String> {
    let vad = VadSettings::Silero {
        model: Some(paths.vad_file.clone()),
        sample_rate: 16_000,
        start_threshold: None,
        end_threshold: None,
        min_silence_ms: None,
        min_speech_frames: None,
    };
    // STT routing: pick WhisperCpp (whisper.cpp + Metal) when
    // `models.stt` resolves to a `.bin` file, else WhisperOnnx
    // (ORT + CoreML EP) for directory-named ONNX bundles. This
    // honours whatever the user picked in the Models page —
    // whisper-base.en GGML, whisper-large-v3-turbo GGML, or either
    // ONNX variant — without forcing a backend choice on them.
    //
    // Default (empty/no settings) lands at `whisper-ggml/ggml-base.en.bin`
    // (see `resolve_paths`) so a fresh install gets the fast Metal
    // path automatically.
    let stt_is_ggml = paths
        .stt_whisper
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("bin"))
        .unwrap_or(false);
    let stt = if stt_is_ggml {
        log::info!(
            "engine: STT routing -> WhisperCpp (.bin file at {:?})",
            paths.stt_whisper,
        );
        SttSettings::WhisperCpp {
            model: Some(paths.stt_whisper.clone()),
            sample_rate: 16_000,
            // `use_gpu` flips both `WhisperContextParameters.use_gpu`
            // and `flash_attn` in `runtime_cpp.rs`. True on macOS so
            // Metal engages.
            use_gpu: cfg!(target_os = "macos"),
            initial_prompt: None,
        }
    } else {
        log::info!(
            "engine: STT routing -> WhisperOnnx (directory at {:?})",
            paths.stt_whisper,
        );
        SttSettings::WhisperOnnx {
            model: Some(paths.stt_whisper.clone()),
            sample_rate: 16_000,
            use_gpu: cfg!(target_os = "macos"),
            initial_prompt: None,
            intra_op_threads: None,
            disable_coreml,
        }
    };
    // GPU layer offload. 99 is "offload everything llama.cpp can"; on
    // models with fewer layers (like our 49-layer one) llama.cpp caps
    // it to the actual layer count, so 99 is safe shorthand for "all".
    // Gated on the build's hardware-acceleration feature so the cargo
    // alias is the single source of truth:
    //   cargo app           → 0 (CPU baseline, every platform)
    //   cargo app-cuda      → 99 (NVIDIA, llama.cpp/cuda backend)
    //   cargo app-metal     → 99 (Apple Silicon, llama.cpp/metal)
    //   cargo app-vulkan    → 99 (cross-vendor GPU on Linux/Windows)
    //   cargo app-rocm      → 99 (AMD ROCm on Linux)
    let n_gpu_layers: u32 = if cfg!(any(
        feature = "cuda",
        feature = "metal",
        feature = "vulkan",
        feature = "rocm",
    )) {
        99
    } else {
        0
    };
    let llm = LlmSettings::LlamaCpp {
        model: Some(paths.llm_file.clone()),
        n_ctx: 4096,
        n_gpu_layers,
        seed: 0xFFFF_FFFF,
        threads: 0,
    };
    // TTS choice precedence:
    //   1. `models.tts_engine` (the Models page's primary control)
    //      maps to a concrete TtsSettings variant. Cloning engines
    //      (Chatterbox / ChatterboxMtl / Qwen3-TTS) additionally
    //      consult `active_voice` to pick a reference recording.
    //   2. Empty `tts_engine` (legacy / pre-existing settings) falls
    //      back to the active-voice-driven ladder so users who never
    //      visited the Models page keep their old behaviour.
    //   3. Final fallback: Kokoro if its model is cached, else Piper.
    //
    // Important: the Models page sets `tts_engine` directly, so a
    // user who picks Chatterbox there expects the engine to honour
    // that pick — not silently fall back to the Voices-page choice.
    // That mismatch was why Chatterbox would "show Active" but the
    // engine would still load Kokoro until app restart.
    let tts = build_tts_settings(paths, active_voice, models.tts_engine, models)?;

    let models = ModelsSettings {
        cache_dir: paths.models_root.clone(),
        ..ModelsSettings::default()
    };

    Ok(Settings::new()
        .with_vad(vad)
        .with_stt(stt)
        .with_llm(llm)
        .with_tts(tts)
        .with_models(models))
}

/// Resolve the engine's `TtsSettings` from the Models-page choice
/// (`tts_engine` string) plus the optional active voice (which
/// supplies a reference recording for cloning engines).
///
/// Behaviour:
/// * `tts_engine == "kokoro"` / `"piper"` → that engine, ignoring
///   `active_voice` (those backends don't take a voice ref).
/// * `tts_engine == "chatterbox"` / `"chatterbox_multilingual"` /
///   `"qwen3_tts"` → matching cloning engine. If `active_voice`
///   matches, use its reference. Otherwise return an error: the
///   silent fallback to Kokoro that used to live here was the same
///   "looks Active but isn't" trap we already fixed elsewhere on
///   this branch. Surfacing as `EngineStatus::Error` lets the UI
///   render an actionable message ("pick a voice on the Voices
///   page") instead of leaving the user staring at Kokoro audio
///   while the log file silently scolds them.
/// * Empty `tts_engine` → preserves the legacy active-voice-driven
///   ladder for users who haven't touched the Models page.
fn build_tts_settings(
    paths: &ResolvedPaths,
    active_voice: Option<ActiveVoice>,
    tts_engine: crate::settings::TtsEngine,
    models: &crate::settings::ModelSettings,
) -> Result<TtsSettings, String> {
    use crate::settings::TtsEngine;
    use crate::voices::VoiceEngineKind;
    // One-line trace of the inputs so we can tell, from the log
    // alone, whether a Kokoro-load happened because the user picked
    // it, because tts_engine was Auto (legacy), or because of a
    // cloning-engine fallback (warning would print just below).
    log::info!(
        "engine: TTS routing — tts_engine={:?}, active_voice_engine={:?}, has_reference={}",
        tts_engine.as_wire_str(),
        active_voice.as_ref().map(|v| format!("{:?}", v.engine)),
        active_voice.as_ref().map(|v| v.reference.is_some()).unwrap_or(false),
    );
    match tts_engine {
        TtsEngine::Kokoro => Ok(kokoro_tts(paths, &models.tts_kokoro_voice)),
        TtsEngine::Piper => Ok(piper_tts(paths)),
        TtsEngine::Chatterbox => match active_voice {
            Some(ActiveVoice {
                engine,
                reference: Some(vref),
                ..
            }) if is_cloning_kind(engine) && !vref.transcript.trim().is_empty() => {
                // Turbo cross-attends on (audio, transcript). Any
                // cloning voice with a non-empty transcript is
                // usable — most often this is a manifest tagged
                // `chatterbox`, but an MTL or Qwen3 voice the user
                // happened to add a transcript for works too.
                Ok(TtsSettings::Chatterbox {
                    model_dir: None,
                    voice_reference: Some(vref),
                    repetition_penalty: 1.2,
                    max_new_tokens: 1000,
                    max_phrase_chars:
                        voxtine_core::inference::architectures::chatterbox::DEFAULT_MAX_PHRASE_CHARS,
                    intra_op_threads: None,
                })
            }
            Some(ActiveVoice {
                reference: Some(vref),
                ..
            }) if vref.transcript.trim().is_empty() => {
                Err(missing_transcript_msg("Chatterbox"))
            }
            _ => Err(missing_voice_msg("Chatterbox")),
        },
        TtsEngine::ChatterboxMultilingual => match active_voice {
            Some(ActiveVoice {
                engine,
                reference: Some(vref),
                language,
                ..
            }) if is_cloning_kind(engine) => {
                // MTL is audio-only. Any cloning voice in the library
                // works regardless of which engine the user originally
                // tagged it for.
                Ok(TtsSettings::ChatterboxMultilingual {
                    model_dir: None,
                    voice_reference: Some(vref),
                    language: language.unwrap_or_else(|| "en".to_string()),
                    max_new_tokens:
                        voxtine_core::inference::architectures::chatterbox_mtl::DEFAULT_MAX_NEW_TOKENS,
                    repetition_penalty:
                        voxtine_core::inference::architectures::chatterbox_mtl::DEFAULT_REPETITION_PENALTY,
                    max_phrase_chars:
                        voxtine_core::inference::architectures::chatterbox_mtl::DEFAULT_MAX_PHRASE_CHARS,
                    intra_op_threads: None,
                })
            }
            _ => Err(missing_voice_msg("Chatterbox Multilingual")),
        },
        TtsEngine::Qwen3Tts => match active_voice {
            Some(ActiveVoice {
                engine,
                reference: Some(vref),
                language,
                ..
            }) if is_cloning_kind(engine) => {
                // Qwen3-TTS is audio-only — same compatibility rule
                // as MTL.
                Ok(TtsSettings::Qwen3Tts {
                    model_dir: None,
                    voice_reference: Some(vref),
                    language: language.unwrap_or_else(|| "en".to_string()),
                    max_new_tokens:
                        voxtine_core::inference::architectures::qwen3_tts::DEFAULT_MAX_NEW_TOKENS,
                    repetition_penalty:
                        voxtine_core::inference::architectures::qwen3_tts::DEFAULT_REPETITION_PENALTY,
                    max_phrase_chars:
                        voxtine_core::inference::architectures::qwen3_tts::DEFAULT_MAX_PHRASE_CHARS,
                    intra_op_threads: None,
                })
            }
            _ => Err(missing_voice_msg("Qwen3-TTS")),
        },
        // `Auto` (= legacy empty wire string) and `Sine` route
        // through the active-voice ladder. Sine has no UI surface
        // today; if a Sine voice is the active one the ladder picks
        // it up, otherwise we land at the disk-presence fallback.
        TtsEngine::Auto | TtsEngine::Sine => Ok(match active_voice {
            Some(ActiveVoice {
                engine: VoiceEngineKind::Chatterbox,
                reference: Some(vref),
                ..
            }) => TtsSettings::Chatterbox {
                model_dir: None,
                voice_reference: Some(vref),
                repetition_penalty: 1.2,
                max_new_tokens: 1000,
                max_phrase_chars:
                    voxtine_core::inference::architectures::chatterbox::DEFAULT_MAX_PHRASE_CHARS,
                intra_op_threads: None,
            },
            Some(ActiveVoice {
                engine: VoiceEngineKind::ChatterboxMultilingual,
                reference: Some(vref),
                language,
                ..
            }) => TtsSettings::ChatterboxMultilingual {
                model_dir: None,
                voice_reference: Some(vref),
                language: language.unwrap_or_else(|| "en".to_string()),
                max_new_tokens:
                    voxtine_core::inference::architectures::chatterbox_mtl::DEFAULT_MAX_NEW_TOKENS,
                repetition_penalty:
                    voxtine_core::inference::architectures::chatterbox_mtl::DEFAULT_REPETITION_PENALTY,
                max_phrase_chars:
                    voxtine_core::inference::architectures::chatterbox_mtl::DEFAULT_MAX_PHRASE_CHARS,
                intra_op_threads: None,
            },
            Some(ActiveVoice {
                engine: VoiceEngineKind::Qwen3Tts,
                reference: Some(vref),
                language,
                ..
            }) => TtsSettings::Qwen3Tts {
                model_dir: None,
                voice_reference: Some(vref),
                language: language.unwrap_or_else(|| "en".to_string()),
                max_new_tokens:
                    voxtine_core::inference::architectures::qwen3_tts::DEFAULT_MAX_NEW_TOKENS,
                repetition_penalty:
                    voxtine_core::inference::architectures::qwen3_tts::DEFAULT_REPETITION_PENALTY,
                max_phrase_chars:
                    voxtine_core::inference::architectures::qwen3_tts::DEFAULT_MAX_PHRASE_CHARS,
                intra_op_threads: None,
            },
            Some(ActiveVoice {
                engine: VoiceEngineKind::Sine, ..
            }) => TtsSettings::Sine { sample_rate: 48_000 },
            _ => {
                if paths.kokoro_model.exists() {
                    kokoro_tts(paths, &models.tts_kokoro_voice)
                } else {
                    piper_tts(paths)
                }
            }
        }),
    }
}

/// User-facing message for the cloning-engine-without-voice case.
/// Names the specific engine the user picked, points at the fix
/// (Voices page), and avoids implementation jargon. Surfaced via
/// `EngineStatus::Error` so the UI can render it.
fn missing_voice_msg(engine_label: &str) -> String {
    format!(
        "{engine_label} needs a reference voice to synthesise. \
         Open the Voices page, pick {engine_label} from the engine \
         dropdown, then click Use on a voice (or add one with the \
         buttons on the right)."
    )
}

/// Specifically: voice exists but has no transcript, and the
/// requested engine needs one. Today only Chatterbox Turbo is in
/// this bucket — its T3 LM cross-attends on the reference text. The
/// MTL/Qwen3 voices the user has don't carry transcripts by default
/// (those engines ignore them at synth time), so reusing one on
/// Turbo requires the user to add a transcript first.
fn missing_transcript_msg(engine_label: &str) -> String {
    format!(
        "{engine_label} needs a reference TRANSCRIPT in addition to \
         the audio (its language model cross-attends on the spoken \
         text). The active voice has audio but no transcript. \
         Either pick a different voice that has one, or re-add this \
         voice with the spoken text filled in."
    )
}

/// Predicate: does this voice's manifest engine kind belong to one
/// of the three cloning architectures? Audio-only engines (MTL,
/// Qwen3) accept the whole set; Turbo additionally requires a
/// transcript, which is checked separately at the call site.
///
/// Sine voices and any future non-cloning kinds are deliberately
/// excluded — they don't carry a usable reference recording (Sine
/// is a synthetic test backend; the WAV on disk is just a stub).
fn is_cloning_kind(kind: crate::voices::VoiceEngineKind) -> bool {
    use crate::voices::VoiceEngineKind;
    matches!(
        kind,
        VoiceEngineKind::Chatterbox
            | VoiceEngineKind::ChatterboxMultilingual
            | VoiceEngineKind::Qwen3Tts,
    )
}

fn kokoro_tts(paths: &ResolvedPaths, voice_name: &str) -> TtsSettings {
    // Empty / whitespace = engine default (af_heart). British-English
    // phonemiser flips for any voice id starting with `b` (bf_/bm_):
    // those are the British presets and the Misaki phoneme layer
    // handles them differently. Other voices use the default
    // (American) phoneme inventory.
    let voice = voice_name.trim();
    let voice_opt = if voice.is_empty() {
        None
    } else {
        Some(voice.to_string())
    };
    let british_english = voice.starts_with('b');
    TtsSettings::Kokoro {
        model: Some(paths.kokoro_model.clone()),
        voices_dir: None,
        voice: voice_opt,
        speed: 1.0,
        british_english,
        max_phrase_chars:
            voxtine_core::inference::architectures::kokoro::DEFAULT_MAX_PHRASE_CHARS,
        intra_op_threads: None,
    }
}

fn piper_tts(paths: &ResolvedPaths) -> TtsSettings {
    TtsSettings::Piper {
        model: Some(paths.piper_voice.clone()),
        voice: None,
        length_scale: 1.0,
        noise_scale: 0.667,
        noise_w: 0.8,
    }
}

#[cfg(test)]
mod tts_routing_tests {
    //! Routing-table coverage for [`build_tts_settings`]. The
    //! function fans out across `tts_engine` strings × active-voice
    //! kinds, with cloning engines erroring on missing-voice and
    //! the empty-engine path falling back through a small ladder.
    //! Pin every cell so a future regression has to rewrite the
    //! test rather than slip through silently.

    use super::*;
    use crate::settings::TtsEngine;
    use crate::voices::VoiceEngineKind;
    use std::path::PathBuf;
    use voxtine_core::inference::voice::VoiceReference;
    use voxtine_core::settings::TtsSettings;

    fn fake_paths() -> ResolvedPaths {
        ResolvedPaths {
            models_root: PathBuf::from("/tmp/voxtine-test"),
            stt_whisper: PathBuf::from("/tmp/voxtine-test/whisper.bin"),
            vad_file: PathBuf::from("/tmp/voxtine-test/silero.onnx"),
            llm_file: PathBuf::from("/tmp/voxtine-test/llm.gguf"),
            piper_voice: PathBuf::from("/tmp/voxtine-test/piper/voice.onnx"),
            kokoro_model: PathBuf::from("/tmp/voxtine-test/kokoro.onnx"),
        }
    }

    fn fake_voice(engine: VoiceEngineKind, with_ref: bool) -> ActiveVoice {
        // Transcript defaults to a non-empty string so the Chatterbox
        // Turbo arm (which requires one) is exercised by the existing
        // happy-path tests. Tests that specifically want to assert the
        // "no transcript" path use `fake_voice_no_transcript` below.
        ActiveVoice {
            engine,
            reference: if with_ref {
                Some(VoiceReference::from_pcm(
                    vec![0.0; 24_000],
                    24_000,
                    "the quick brown fox jumps over the lazy dog",
                ))
            } else {
                None
            },
            name: "test".into(),
            language: Some("en".into()),
        }
    }

    fn fake_voice_no_transcript(engine: VoiceEngineKind) -> ActiveVoice {
        ActiveVoice {
            engine,
            reference: Some(VoiceReference::from_pcm(vec![0.0; 24_000], 24_000, "")),
            name: "test-no-transcript".into(),
            language: Some("en".into()),
        }
    }

    /// Default `ModelSettings` for tests that don't care about
    /// per-engine sub-knobs (kokoro voice, piper voice, etc.) — every
    /// field defaults to empty string, which the engine driver treats
    /// as "use the platform default".
    fn fake_models() -> crate::settings::ModelSettings {
        crate::settings::ModelSettings::default()
    }

    /// Test wrapper so existing call sites don't have to repeat
    /// `, &fake_models()` everywhere.
    fn build(
        p: &ResolvedPaths,
        v: Option<ActiveVoice>,
        e: TtsEngine,
    ) -> Result<TtsSettings, String> {
        build_tts_settings(p, v, e, &fake_models())
    }

    #[test]
    fn kokoro_engine_routes_to_kokoro_regardless_of_voice() {
        let p = fake_paths();
        // No voice
        let r = build(&p, None, TtsEngine::Kokoro).expect("kokoro: None ok");
        assert!(matches!(r, TtsSettings::Kokoro { .. }));
        // Chatterbox voice present — still ignored, kokoro doesn't
        // take a reference.
        let v = Some(fake_voice(VoiceEngineKind::Chatterbox, true));
        let r = build(&p, v, TtsEngine::Kokoro).expect("kokoro: vref ignored");
        assert!(matches!(r, TtsSettings::Kokoro { .. }));
    }

    #[test]
    fn piper_engine_routes_to_piper_regardless_of_voice() {
        let p = fake_paths();
        let r = build(&p, None, TtsEngine::Piper).expect("piper: None ok");
        assert!(matches!(r, TtsSettings::Piper { .. }));
    }

    #[test]
    fn chatterbox_with_matching_voice_and_reference_routes_to_chatterbox() {
        let p = fake_paths();
        let v = Some(fake_voice(VoiceEngineKind::Chatterbox, true));
        let r = build(&p, v, TtsEngine::Chatterbox).expect("chatterbox happy path");
        assert!(matches!(r, TtsSettings::Chatterbox { .. }));
    }

    #[test]
    fn chatterbox_with_no_voice_errors_with_actionable_message() {
        let p = fake_paths();
        let err = build(&p, None, TtsEngine::Chatterbox)
            .expect_err("chatterbox without voice should error");
        // Don't pin the wording too tightly, but it should name
        // the engine and the Voices page so the UI can render
        // something useful.
        assert!(err.contains("Chatterbox"), "missing engine name: {err}");
        assert!(err.contains("Voices"), "missing fix pointer: {err}");
    }

    #[test]
    fn chatterbox_accepts_borrowed_mtl_voice_with_transcript() {
        // A Multilingual-tagged voice that happens to have a
        // transcript IS usable by Turbo — its T3 LM only needs
        // (audio, transcript), not a specific manifest tag. Cross-
        // engine reuse covers this case.
        let p = fake_paths();
        let v = Some(fake_voice(VoiceEngineKind::ChatterboxMultilingual, true));
        assert!(matches!(
            build(&p, v, TtsEngine::Chatterbox).unwrap(),
            TtsSettings::Chatterbox { .. }
        ));
    }

    #[test]
    fn chatterbox_rejects_voice_without_transcript_with_specific_message() {
        // An audio-only voice (typical of MTL/Qwen3 manifests where
        // the user skipped the transcript field) cannot drive Turbo.
        // The error should say "transcript" specifically so the user
        // can fix it instead of generic "no voice."
        let p = fake_paths();
        let v = Some(fake_voice_no_transcript(VoiceEngineKind::Qwen3Tts));
        let err = build(&p, v, TtsEngine::Chatterbox)
            .expect_err("Turbo without transcript should error");
        assert!(
            err.to_lowercase().contains("transcript"),
            "expected transcript-specific error, got: {err}"
        );
    }

    #[test]
    fn chatterbox_with_voice_lacking_reference_errors() {
        let p = fake_paths();
        let v = Some(fake_voice(VoiceEngineKind::Chatterbox, false));
        assert!(build(&p, v, TtsEngine::Chatterbox).is_err());
    }

    #[test]
    fn chatterbox_multilingual_happy_and_error_paths() {
        let p = fake_paths();
        let v = Some(fake_voice(VoiceEngineKind::ChatterboxMultilingual, true));
        assert!(matches!(
            build(&p, v, TtsEngine::ChatterboxMultilingual).unwrap(),
            TtsSettings::ChatterboxMultilingual { .. }
        ));
        assert!(build(&p, None, TtsEngine::ChatterboxMultilingual).is_err());
    }

    /// MTL is audio-only; it accepts any cloning-kind voice
    /// (Chatterbox-Turbo manifests, Qwen3-TTS manifests). Pin both
    /// arms — without this the strict `engine: Multilingual { .. }`
    /// pattern could regress and silently break cross-engine reuse.
    #[test]
    fn chatterbox_multilingual_accepts_borrowed_voices() {
        let p = fake_paths();
        for borrowed_kind in [
            VoiceEngineKind::Chatterbox,
            VoiceEngineKind::Qwen3Tts,
        ] {
            let v = Some(fake_voice(borrowed_kind, true));
            assert!(
                matches!(
                    build(&p, v, TtsEngine::ChatterboxMultilingual).unwrap(),
                    TtsSettings::ChatterboxMultilingual { .. }
                ),
                "MTL should accept a {borrowed_kind:?} voice"
            );
        }
        // Audio-only voice (no transcript) is also fine — MTL ignores
        // the transcript at synth time.
        let v = Some(fake_voice_no_transcript(VoiceEngineKind::ChatterboxMultilingual));
        assert!(matches!(
            build(&p, v, TtsEngine::ChatterboxMultilingual).unwrap(),
            TtsSettings::ChatterboxMultilingual { .. }
        ));
    }

    #[test]
    fn qwen3_tts_happy_and_error_paths() {
        let p = fake_paths();
        let v = Some(fake_voice(VoiceEngineKind::Qwen3Tts, true));
        assert!(matches!(
            build(&p, v, TtsEngine::Qwen3Tts).unwrap(),
            TtsSettings::Qwen3Tts { .. }
        ));
        assert!(build(&p, None, TtsEngine::Qwen3Tts).is_err());
    }

    #[test]
    fn qwen3_tts_accepts_borrowed_voices() {
        let p = fake_paths();
        for borrowed_kind in [
            VoiceEngineKind::Chatterbox,
            VoiceEngineKind::ChatterboxMultilingual,
        ] {
            let v = Some(fake_voice(borrowed_kind, true));
            assert!(
                matches!(
                    build(&p, v, TtsEngine::Qwen3Tts).unwrap(),
                    TtsSettings::Qwen3Tts { .. }
                ),
                "Qwen3-TTS should accept a {borrowed_kind:?} voice"
            );
        }
    }

    /// Sine voices aren't a cloning reference — they're a synthetic
    /// test backend. None of the cloning engines should accept one.
    /// Pinning this guards against a future "loosen everything"
    /// regression that would route a meaningless WAV through a real
    /// model.
    #[test]
    fn cloning_engines_reject_sine_voice() {
        let p = fake_paths();
        for engine in [
            TtsEngine::Chatterbox,
            TtsEngine::ChatterboxMultilingual,
            TtsEngine::Qwen3Tts,
        ] {
            let v = Some(fake_voice(VoiceEngineKind::Sine, true));
            assert!(
                build(&p, v, engine).is_err(),
                "{engine:?} should reject a Sine voice"
            );
        }
    }

    #[test]
    fn auto_engine_with_chatterbox_voice_routes_to_chatterbox() {
        // Legacy ladder: `Auto` (= empty wire string) → active
        // voice picks the engine.
        let p = fake_paths();
        let v = Some(fake_voice(VoiceEngineKind::Chatterbox, true));
        assert!(matches!(
            build(&p, v, TtsEngine::Auto).unwrap(),
            TtsSettings::Chatterbox { .. }
        ));
    }

    #[test]
    fn auto_engine_with_no_voice_falls_back_to_piper_when_kokoro_absent() {
        // The disk-presence fallback at the bottom of the legacy
        // ladder picks Kokoro when its model exists, else Piper.
        // Our fake paths point at a non-existent kokoro model, so
        // we land at Piper.
        let p = fake_paths();
        assert!(matches!(
            build(&p, None, TtsEngine::Auto).unwrap(),
            TtsSettings::Piper { .. }
        ));
    }

    #[test]
    fn auto_engine_sine_voice_routes_to_sine() {
        let p = fake_paths();
        let v = Some(fake_voice(VoiceEngineKind::Sine, false));
        assert!(matches!(
            build(&p, v, TtsEngine::Auto).unwrap(),
            TtsSettings::Sine { .. }
        ));
    }
}
