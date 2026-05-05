// Prevents additional console window on Windows in release, DO NOT REMOVE!!
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod commands;
mod engine_driver;
mod engine_state;
mod events;
mod settings;
mod voices;

use crate::engine_state::EngineCommand;
use std::path::PathBuf;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::EnvFilter;

/// Path of the rolling log file. Lives next to settings.toml in
/// the platform config dir so it's easy to find + send for
/// debugging. Returns None if config_dir is unavailable (very
/// rare; logging falls back to stderr-only in that case).
fn log_dir() -> Option<PathBuf> {
    let base = dirs::config_dir()?;
    let dir = base.join("voxtine").join("logs");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

fn init_logging() -> Option<tracing_appender::non_blocking::WorkerGuard> {
    let env_filter = || {
        // ORT's own INFO logs include a per-node "Force fallback to
        // CPU execution for node …" line during graph optimization
        // (one per CPU-pinned op — hundreds of lines on a typical
        // model boot). Useful when debugging EP partitioning;
        // pure noise otherwise. Drop ORT to WARN by default; the
        // user can override via `RUST_LOG=ort=info,…`.
        EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| EnvFilter::new("info,voxtine_core=info,ort=warn"))
    };

    // File appender. Daily-rotated so a long-running install
    // doesn't pile up gigabytes of logs. Uses non_blocking so
    // log writes happen on a dedicated background thread.
    let (file_writer, guard) = match log_dir() {
        Some(dir) => {
            let appender = tracing_appender::rolling::daily(dir, "voxtine.log");
            let (nb, guard) = tracing_appender::non_blocking(appender);
            (Some(nb), Some(guard))
        }
        None => (None, None),
    };

    let stderr_layer = tracing_subscriber::fmt::layer()
        .with_writer(std::io::stderr)
        .with_target(false);

    let subscriber = tracing_subscriber::registry()
        .with(env_filter())
        .with(stderr_layer);

    if let Some(file_writer) = file_writer {
        let file_layer = tracing_subscriber::fmt::layer()
            .with_writer(file_writer)
            .with_ansi(false) // strip color codes from file
            .with_target(false);
        let _ = subscriber.with(file_layer).try_init();
    } else {
        let _ = subscriber.try_init();
    }

    if let Some(dir) = log_dir() {
        // Print the log path so dev mode + the file both have it.
        // Also useful for the eventual Settings UI surface that
        // shows "Log file:" with a clickable open-folder button.
        eprintln!("voxtine: logs at {dir:?}");
        log::info!("voxtine: logs at {}", dir.display());
    }

    guard
}

/// Raise the process to `ABOVE_NORMAL_PRIORITY_CLASS` on Windows.
/// No-op on other platforms.
///
/// Why ABOVE_NORMAL and not HIGH:
/// HIGH was the first attempt and it worked too well — under
/// inference load (8 worker threads pegged), HIGH-priority threads
/// preempt NORMAL-priority ones aggressively, including Tauri's
/// IPC-to-webview event forwarder. Symptom: audio plays out of
/// the speaker BEFORE the corresponding text appears in the UI,
/// because the `LlmSentence` broadcast queues up while the engine
/// hogs the CPU. CPAL/WASAPI audio is MMCSS-prioritised so it's
/// fine; the webview pipe isn't.
///
/// ABOVE_NORMAL still bypasses Windows' EcoQoS / "efficiency mode"
/// background-throttling (the original goal — keep boost clocks
/// high on Surface tablets), but doesn't aggressively preempt
/// other normal-priority work. UI thread + audio + engine all
/// coexist.
///
/// On macOS / Linux there's no equivalent that makes sense as a
/// blanket process-wide knob (per-thread QoS classes / setpriority
/// nice values are the right primitive but require per-thread
/// setup). Add platform-specific paths if real measurement shows
/// throttling there too.
fn boost_process_priority() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess, SetPriorityClass, ABOVE_NORMAL_PRIORITY_CLASS,
        };
        // SAFETY: GetCurrentProcess returns a pseudo-handle that's
        // always valid for the calling process; SetPriorityClass is
        // a single FFI call with no aliasing concerns.
        let ok = unsafe { SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS) };
        if ok != 0 {
            tracing::info!("voxtine: process priority raised to ABOVE_NORMAL_PRIORITY_CLASS");
        } else {
            tracing::warn!(
                "voxtine: SetPriorityClass(ABOVE_NORMAL) failed — process stays at default priority"
            );
        }
    }
    #[cfg(not(windows))]
    {
        tracing::debug!("voxtine: process-priority boost skipped (only implemented on Windows)");
    }
}

fn main() {
    // Set up logging to BOTH stderr (visible in debug `cargo run`)
    // AND a rotating file in the platform config dir (the only
    // visible log on Windows release builds where
    // `windows_subsystem = "windows"` detaches the process from
    // the parent console). Keep the appender's `WorkerGuard`
    // alive for the process lifetime so writes don't get dropped
    // on shutdown.
    let _log_guard = init_logging();

    // Boost process priority so the OS scheduler favours us during
    // contention with browser tabs / other apps. On Windows this
    // also exempts us from EcoQoS / efficiency-mode throttling
    // that the scheduler applies to "background" processes by
    // default — Surface tablets in particular run hot under that
    // policy and get clamped to ~1.5 GHz despite spec'd 4.8 GHz
    // boost. We use ABOVE_NORMAL_PRIORITY_CLASS: enough to bypass
    // EcoQoS, but doesn't preempt the UI / audio threads the way
    // HIGH did (HIGH starved Tauri's IPC-to-webview forwarder and
    // text appeared after audio).
    boost_process_priority();

    tauri::Builder::default()
        .setup(|app| {
            use tauri::Manager;

            // OS-level vibrancy on the main window. Mac: real
            // NSVisualEffectView so the desktop refracts through.
            // Windows 11+: Mica when available, Acrylic as fallback
            // on older Windows 11 / 10. On other targets this is a
            // no-op — the CSS gradient stays as the visible
            // backdrop.
            if let Some(window) = app.get_webview_window("main") {
                #[cfg(target_os = "macos")]
                {
                    // macOS chrome setup. Three steps, in this order:
                    //
                    //   1. Flip the NSWindow's styleMask first.
                    //      `decorations: false` in tauri.conf.json gave us
                    //      a borderless NSWindow — Cocoa doesn't auto-round
                    //      borderless windows, and there are no traffic
                    //      lights. ORing `Titled | FullSizeContentView |
                    //      Closable | Miniaturizable | Resizable` gives:
                    //        - OS-level auto-rounded corners (only Titled
                    //          windows get this — no contentView CALayer
                    //          hack required, which is critical because
                    //          `setWantsLayer:YES` creates an opaque layer
                    //          that hides NSVisualEffectView entirely; see
                    //          WWDC 2012 Session 217 + commit 5a9bead).
                    //        - Native traffic lights at OS-default position.
                    //        - Content extending under the title-bar region.
                    //      Hiding the title chrome via
                    //      setTitlebarAppearsTransparent + Hidden title
                    //      visibility leaves only the traffic lights showing.
                    //
                    //   2. Re-assert opaque=false + clearColor. Changing
                    //      the styleMask can reset Tauri's
                    //      `transparent: true` config back to opaque,
                    //      causing a brief white flash. Restating these
                    //      belt-and-braces avoids the flicker.
                    //
                    //   3. THEN apply_vibrancy. Doing this after the mask
                    //      change means `apply_vibrancy` snapshots the
                    //      already-correct contentView bounds and blends
                    //      against an already-transparent window — no
                    //      visible re-paint when the mask flip later
                    //      resizes the contentView.
                    //
                    // The 4th `apply_vibrancy` arg = corner radius on the
                    // NSVisualEffectView itself, so its blur clips to the
                    // rounded shape rather than painting square corners
                    // through.
                    //
                    // CAVEAT — Mac App Store: linking `_setDrawsBackground:`
                    // (which `macOSPrivateApi: true` activates in
                    // tauri.conf.json) is rejected by Apple's static
                    // analyzer. This setup is fine for direct distribution
                    // + notarization, but a future MAS build would need a
                    // feature-gated path that drops the private-API flag
                    // and falls back to opaque chrome. See the project doc
                    // at obsidian-dev/dev/voxtine/2026-05-03 Tauri 2 Window
                    // Transparency on macOS.md.
                    //
                    // Reference: github.com/cloudworxx/tauri-plugin-mac-rounded-corners
                    use objc2::MainThreadMarker;
                    use objc2_app_kit::{
                        NSColor, NSWindow, NSWindowStyleMask, NSWindowTitleVisibility,
                    };
                    use window_vibrancy::{apply_vibrancy, NSVisualEffectMaterial};

                    if let Ok(ns_window_ptr) = window.ns_window() {
                        let ns_window_ptr = ns_window_ptr as *mut NSWindow;
                        if !ns_window_ptr.is_null() {
                            // Assert main-thread invariant for objc2's type
                            // system. Setup hooks ARE on main; this catches
                            // future refactors that move chrome work into a
                            // window-event callback (which may not be).
                            let _mtm = MainThreadMarker::new()
                                .expect("macOS chrome setup must run on the main thread");
                            // SAFETY: Tauri's `ns_window()` returns a valid
                            // NSWindow pointer for the main window; the
                            // MainThreadMarker above proves we're on main.
                            unsafe {
                                let ns_window: &NSWindow = &*ns_window_ptr;
                                let mask = ns_window.styleMask()
                                    | NSWindowStyleMask::FullSizeContentView
                                    | NSWindowStyleMask::Titled
                                    | NSWindowStyleMask::Closable
                                    | NSWindowStyleMask::Miniaturizable
                                    | NSWindowStyleMask::Resizable;
                                ns_window.setStyleMask(mask);
                                ns_window.setTitlebarAppearsTransparent(true);
                                ns_window
                                    .setTitleVisibility(NSWindowTitleVisibility::Hidden);
                                ns_window.setHasShadow(true);
                                ns_window.setOpaque(false);
                                ns_window.setBackgroundColor(Some(&NSColor::clearColor()));
                            }
                        }
                    }

                    if let Err(e) = apply_vibrancy(
                        &window,
                        NSVisualEffectMaterial::Menu,
                        None,
                        Some(10.0),
                    ) {
                        log::warn!("apply_vibrancy (macOS) failed: {e}");
                    }
                }
                #[cfg(target_os = "windows")]
                {
                    use window_vibrancy::{apply_acrylic, apply_mica};
                    // Try Mica first (Win11+), fall back to Acrylic
                    // (Win10+ with composition). On a pure Win10
                    // both fail and we fall through to the CSS
                    // gradient — that's fine.
                    if apply_mica(&window, None).is_err() {
                        if let Err(e) = apply_acrylic(&window, None) {
                            log::warn!(
                                "Mica unsupported and Acrylic failed: {e}; \
                                 falling back to CSS gradient"
                            );
                        }
                    }
                }
                let _ = window; // silence unused on Linux
            }

            // Spawn the dedicated engine thread + its controller.
            // The controller is Send+Sync; install it as Tauri State.
            let controller = engine_driver::launch(app.handle().clone());
            // Forward engine events to the webview.
            events::spawn(app.handle().clone(), controller.clone());
            app.manage(controller);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::engine_status,
            commands::engine_initialize,
            commands::engine_reinitialize,
            commands::start_conversation,
            commands::end_conversation,
            commands::get_settings,
            commands::update_settings,
            commands::list_cached_models,
            commands::model_cache_status,
            commands::download_default_models,
            commands::download_model_assets,
            commands::delete_model_assets,
            commands::open_models_dir,
            // Voice library (PR5).
            commands::list_voices,
            commands::add_voice_from_upload,
            commands::delete_voice,
            commands::import_from_voicebox,
            commands::import_voicebox_profiles,
            commands::set_active_voice,
            commands::activate_voice,
            commands::activate_engine,
            commands::get_active_voice,
            // TTS preview + hot-swap.
            commands::tts_speak,
            commands::set_voice_hot,
        ])
        .on_window_event(|window, event| {
            use tauri::Manager;
            if matches!(event, tauri::WindowEvent::CloseRequested { .. }) {
                // Tell the engine thread to drop the engine. Best-
                // effort: if the controller is gone for some reason
                // (driver thread crashed), we still let the app exit.
                if let Some(controller) = window
                    .app_handle()
                    .try_state::<crate::engine_state::SharedController>()
                {
                    let _ = controller.send(EngineCommand::Shutdown);
                }
            }
            // The `EngineCommand::Shutdown` above is the trigger
            // for the engine's deterministic drop: it tells the
            // engine driver thread to take the engine out of its
            // slot, run `LlamaCppEngine::Drop`, and join the LLM
            // worker. That happens on the engine thread.
            //
            // Race condition: `app.run()` returns when the
            // event-loop sees the window close, NOT when our engine
            // thread finishes draining shutdown. If the static
            // destructor in libggml-metal runs before our Drop
            // chain finishes releasing Metal resource sets, we hit
            // `GGML_ASSERT([rsets->data count] == 0)` and abort.
            // The `RunEvent::Exit` handler at the bottom of this
            // file bypasses that whole atexit cascade via
            // `_exit(0)` after a small delay, so the assert can't
            // fire even on a slow shutdown.
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|_app, event| {
            // Intercept process exit and bypass libc `exit()`'s
            // atexit + C++-static-destructor cascade. Background:
            //
            // `cargo app-metal` (and any build that statically links
            // ggml-metal via llama-cpp-2) holds a process-static
            // `vector<unique_ptr<ggml_metal_device>>` somewhere in
            // libggml-metal. When the OS runtime calls `exit()`,
            // `__cxa_finalize_ranges` walks that vector and runs
            // `ggml_metal_device_free`, which asserts
            //   `[rsets->data count] == 0`
            // (every Metal resource set must be released before the
            // device). The Drop chain we trigger via
            // `EngineCommand::Shutdown` on `WindowEvent::CloseRequested`
            // is asynchronous — `app.run()` returns as soon as the
            // event-loop thread sees the close, while the engine
            // driver thread is still mid-drop. The static destructor
            // wins the race, hits the assert, and we abort with a
            // ggml backtrace instead of exiting cleanly.
            //
            // The right long-term fix is a synchronous engine-thread
            // join before `app.run()` returns. Until that lands,
            // intercept `RunEvent::Exit`, give the engine thread a
            // beat to finish its shutdown drain, and then call
            // `_exit(0)` — terminates immediately, OS reclaims
            // everything, no atexit handlers run, no C++ destructors
            // assert.
            if matches!(event, tauri::RunEvent::Exit) {
                std::thread::sleep(std::time::Duration::from_millis(150));
                // SAFETY: `_exit` is async-signal-safe and always
                // available on Unix. We accept losing whatever
                // atexit handlers Rust / loaded libraries registered
                // — the only meaningful one is the ggml-metal
                // destructor that's currently broken anyway.
                #[cfg(unix)]
                unsafe {
                    extern "C" {
                        fn _exit(status: i32) -> !;
                    }
                    _exit(0);
                }
            }
        });
}
