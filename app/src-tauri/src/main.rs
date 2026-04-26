// Prevents additional console window on Windows in release, DO NOT REMOVE!!
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod commands;
mod engine_driver;
mod engine_state;
mod events;
mod settings;

use crate::engine_state::EngineCommand;

fn main() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(
                |_| tracing_subscriber::EnvFilter::new("info,voixtin_core=info"),
            ),
        )
        .try_init();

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
                    use window_vibrancy::{apply_vibrancy, NSVisualEffectMaterial};
                    if let Err(e) = apply_vibrancy(
                        &window,
                        NSVisualEffectMaterial::HudWindow,
                        None,
                        None,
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
            commands::start_conversation,
            commands::end_conversation,
            commands::get_settings,
            commands::update_settings,
            commands::list_cached_models,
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
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
