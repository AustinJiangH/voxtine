//! Tauri command handlers.
//!
//! All real engine work lives on the dedicated engine thread (see
//! [`crate::engine_driver`]); commands here just package the request
//! into an `EngineCommand`, await the reply via `oneshot`, and
//! return the result to the webview.
//!
//! Settings + model-list commands are sync — they touch disk only.

use crate::engine_state::{EngineCommand, EngineStatus, SharedController};
use crate::settings::{self, AppSettings, CachedModel, ModelCacheStatus};
use crate::voices::{self, VoiceEngineKind, VoiceManifest, VoiceboxProfileSummary};
use serde::{Deserialize, Serialize};
use tauri::Emitter;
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
    /// Forwarded to `EngineBuilder::with_thinking`. None falls
    /// through to the persisted setting in `EngineSettings`.
    #[serde(default)]
    pub thinking_enabled: Option<bool>,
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
        thinking_enabled: config
            .thinking_enabled
            .or(Some(settings.engine.thinking_enabled)),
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
    rx.await
        .map_err(|_| "engine driver dropped reply".to_string())?
}

#[tauri::command]
pub async fn end_conversation(
    controller: tauri::State<'_, SharedController>,
) -> Result<(), String> {
    let (reply, rx) = oneshot::channel();
    controller.send(EngineCommand::End { reply })?;
    rx.await
        .map_err(|_| "engine driver dropped reply".to_string())?
}

/// Synthesise `text` through the active TTS engine + play it,
/// without involving STT or the LLM. Used by the Voices page's
/// Preview button so the user can A/B different engines and
/// reference voices in <500 ms instead of a ~15 s reinit cycle.
///
/// Errors when the engine isn't built yet — the caller should
/// surface "load a model first" guidance to the user.
#[tauri::command]
pub async fn tts_speak(
    controller: tauri::State<'_, SharedController>,
    text: String,
) -> Result<(), String> {
    let (reply, rx) = oneshot::channel();
    controller.send(EngineCommand::SpeakText { text, reply })?;
    rx.await
        .map_err(|_| "engine driver dropped reply".to_string())?
}

/// Hot-swap the active cloning voice on the running engine — no
/// reinit. Voice id must reference a manifest in the local library.
/// Persists `active_voice_id` so the swap survives the next reinit.
///
/// Errors when:
/// * The engine isn't built yet.
/// * The voice id no longer exists (deleted out of band).
/// * The active engine doesn't support cloning (Kokoro / Piper /
///   Sine — the user is told to use `activate_voice` + reinit
///   instead, which is the engine-swap path).
#[tauri::command]
pub async fn set_voice_hot(
    controller: tauri::State<'_, SharedController>,
    voice_id: String,
) -> Result<(), String> {
    let (reply, rx) = oneshot::channel();
    controller.send(EngineCommand::SetVoiceHot { voice_id, reply })?;
    rx.await
        .map_err(|_| "engine driver dropped reply".to_string())?
}

// ---- Settings commands -----------------------------------------

#[tauri::command]
pub fn get_settings() -> AppSettings {
    settings::load()
}

#[tauri::command]
pub fn update_settings(settings: AppSettings) -> Result<(), String> {
    // Take the settings lock for symmetry with `set_active_voice`
    // and `activate_voice` — every settings.toml writer goes
    // through `settings::modify` so a "full replace" save can't
    // interleave with a compound-update RMW. Throw away the
    // returned snapshot (we don't need to read it back; the
    // frontend already has the value it just wrote).
    settings::modify(|cur| {
        *cur = settings;
        Ok(())
    })
    .map(|_| ())
    .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
pub fn list_cached_models() -> Vec<CachedModel> {
    settings::list_cached_models()
}

#[tauri::command]
pub fn model_cache_status() -> ModelCacheStatus {
    settings::model_cache_status()
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelDownloadProgress {
    pub id: String,
    pub label: String,
    pub path: String,
    pub state: String,
    pub completed: usize,
    pub total: usize,
    pub message: Option<String>,
    /// Bytes received so far (0 when unavailable).
    pub bytes_downloaded: u64,
    /// Total file size from Content-Length (0 when unknown).
    pub bytes_total: u64,
}

#[tauri::command]
pub async fn download_default_models<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
) -> Result<ModelCacheStatus, String> {
    let ids = settings::default_model_assets()
        .iter()
        .map(|asset| asset.id.clone())
        .collect::<Vec<_>>();
    download_model_assets_inner(app, ids).await
}

#[tauri::command]
pub async fn download_model_assets<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
    asset_ids: Vec<String>,
) -> Result<ModelCacheStatus, String> {
    download_model_assets_inner(app, asset_ids).await
}

#[tauri::command]
pub fn open_models_dir() -> Result<(), String> {
    let root = settings::default_models_root();
    std::fs::create_dir_all(&root)
        .map_err(|e| format!("creating model cache dir: {e}"))?;
    #[cfg(target_os = "macos")]
    std::process::Command::new("open")
        .arg(&root)
        .spawn()
        .map_err(|e| format!("open: {e}"))?;
    #[cfg(target_os = "windows")]
    std::process::Command::new("explorer")
        .arg(&root)
        .spawn()
        .map_err(|e| format!("explorer: {e}"))?;
    #[cfg(target_os = "linux")]
    std::process::Command::new("xdg-open")
        .arg(&root)
        .spawn()
        .map_err(|e| format!("xdg-open: {e}"))?;
    Ok(())
}

#[tauri::command]
pub fn delete_model_assets(asset_ids: Vec<String>) -> Result<ModelCacheStatus, String> {
    let root = settings::default_models_root();
    let catalog = settings::default_model_assets();
    // Track parent dirs we touched so we can also wipe sibling
    // CoreML caches on macOS. The Whisper backend writes compiled
    // `.mlmodelc` bundles to `<model_dir>/.coreml-cache/` and CoreML
    // does not key its bundles on source-ONNX content hash by
    // default — replacing the underlying ONNX without clearing the
    // cache risks loading a stale `.mlmodelc` against new weights.
    let mut touched_parents: std::collections::HashSet<std::path::PathBuf> =
        std::collections::HashSet::new();
    for id in &asset_ids {
        let asset = catalog
            .iter()
            .find(|a| a.id == id.as_str())
            .ok_or_else(|| format!("unknown asset id: {id}"))?;
        let path = root.join(&asset.path);
        if let Some(parent) = path.parent() {
            touched_parents.insert(parent.to_path_buf());
        }
        if path.is_file() {
            std::fs::remove_file(&path)
                .map_err(|e| format!("deleting {}: {e}", asset.path))?;
        }
        // Zip-bundle assets: the on-disk artifact is the extracted
        // directory (zip itself is removed post-extract). Strip the
        // `.zip` suffix and remove that directory if present.
        if asset.path.ends_with(".zip") {
            let unpacked = root.join(asset.path.trim_end_matches(".zip"));
            if unpacked.is_dir() {
                std::fs::remove_dir_all(&unpacked).map_err(|e| {
                    format!("deleting unpacked bundle {unpacked:?}: {e}")
                })?;
            }
        }
    }
    for parent in &touched_parents {
        let coreml_cache = parent.join(".coreml-cache");
        if coreml_cache.is_dir() {
            if let Err(e) = std::fs::remove_dir_all(&coreml_cache) {
                log::warn!(
                    "delete_model_assets: failed to clear CoreML cache at {:?}: {e}",
                    coreml_cache,
                );
            } else {
                log::info!(
                    "delete_model_assets: cleared CoreML cache at {:?}",
                    coreml_cache,
                );
            }
        }
    }
    Ok(settings::model_cache_status())
}

async fn get_content_length(curl: &str, url: &str) -> Option<u64> {
    let out = tokio::process::Command::new(curl)
        .args(["-sSL", "--head", "--max-time", "15", url])
        .output()
        .await
        .ok()?;
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| {
            let lower = line.to_lowercase();
            if lower.starts_with("content-length:") {
                line.splitn(2, ':').nth(1)?.trim().parse::<u64>().ok()
            } else {
                None
            }
        })
        .last()
        .filter(|&n| n > 0)
}

async fn download_model_assets_inner<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
    asset_ids: Vec<String>,
) -> Result<ModelCacheStatus, String> {
    use tokio::process::Command;

    let root = settings::default_models_root();
    std::fs::create_dir_all(&root).map_err(|e| format!("creating model cache {root:?}: {e}"))?;
    let catalog = settings::default_model_assets();
    let assets: Vec<&settings::DefaultModelAsset> = asset_ids
        .iter()
        .map(|id| {
            catalog
                .iter()
                .find(|asset| asset.id == *id)
                .ok_or_else(|| format!("unknown model asset id: {id}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let total = assets.len();

    let curl = if cfg!(target_os = "windows") {
        "curl.exe"
    } else {
        "curl"
    };

    for (idx, asset) in assets.iter().enumerate() {
        let dest = root.join(&asset.path);
        let completed = idx + 1;
        if dest.is_file() && dest.metadata().map(|m| m.len() > 0).unwrap_or(false) {
            emit_progress(
                &app,
                asset,
                "skipped",
                completed,
                total,
                0,
                0,
                Some("already downloaded".to_string()),
            );
            continue;
        }

        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("creating model dir {parent:?}: {e}"))?;
        }

        let partial = partial_path(&dest);
        let _ = std::fs::remove_file(&partial);

        // Fetch content-length first so we can show byte progress.
        let bytes_total = get_content_length(curl, &asset.url).await.unwrap_or(0);

        emit_progress(&app, asset, "downloading", idx, total, 0, bytes_total, None);

        let mut child = Command::new(curl)
            .args(["-L", "--fail", "--show-error", "--silent", "--output"])
            .arg(&partial)
            .arg(&asset.url)
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("starting curl for {}: {e}", asset.label))?;

        // Take stderr handle before wait() so we can read it after.
        let mut stderr_handle = child.stderr.take();

        // Poll the partial file size every 400ms and emit byte progress.
        let poll_partial = partial.clone();
        let poll_app = app.clone();
        let poll_asset_id = asset.id.clone();
        let poll_asset_label = asset.label.clone();
        let poll_asset_path = asset.path.clone();
        let poll_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let poll_done2 = poll_done.clone();

        tokio::spawn(async move {
            loop {
                if poll_done2.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                let bytes_downloaded = std::fs::metadata(&poll_partial)
                    .map(|m| m.len())
                    .unwrap_or(0);
                let _ = poll_app.emit(
                    "voxtine:model-download",
                    ModelDownloadProgress {
                        id: poll_asset_id.clone(),
                        label: poll_asset_label.clone(),
                        path: poll_asset_path.clone(),
                        state: "downloading".to_string(),
                        completed: idx,
                        total,
                        message: None,
                        bytes_downloaded,
                        bytes_total,
                    },
                );
                tokio::time::sleep(tokio::time::Duration::from_millis(400)).await;
            }
        });

        let status = child
            .wait()
            .await
            .map_err(|e| format!("waiting for curl ({}) : {e}", asset.label))?;

        poll_done.store(true, std::sync::atomic::Ordering::Relaxed);

        if !status.success() {
            use tokio::io::AsyncReadExt;
            let mut stderr_bytes = Vec::new();
            if let Some(ref mut h) = stderr_handle {
                let _ = h.read_to_end(&mut stderr_bytes).await;
            }
            let detail = String::from_utf8_lossy(&stderr_bytes).trim().to_string();
            let message = if detail.is_empty() {
                format!("curl exited with {status}")
            } else {
                detail
            };
            emit_progress(
                &app,
                asset,
                "error",
                idx,
                total,
                0,
                bytes_total,
                Some(message.clone()),
            );
            return Err(format!("download failed for {}: {message}", asset.label));
        }

        std::fs::rename(&partial, &dest)
            .map_err(|e| format!("installing downloaded model {dest:?}: {e}"))?;

        let final_bytes = dest.metadata().map(|m| m.len()).unwrap_or(bytes_total);

        // Zip-bundle assets (asset path ends in `.zip`): extract
        // adjacent to the zip and remove the zip file. The asset's
        // present-check looks at the extracted directory, not the
        // zip — so leaving the zip on disk would only waste space.
        // whisper.cpp's CoreML support expects `.mlmodelc/`
        // directories, not zips.
        if asset.path.ends_with(".zip") {
            if let Err(e) = extract_zip_in_place(&dest) {
                emit_progress(
                    &app,
                    asset,
                    "error",
                    idx,
                    total,
                    final_bytes,
                    bytes_total,
                    Some(format!("zip extraction failed: {e}")),
                );
                return Err(format!("extracting {dest:?}: {e}"));
            }
        }

        emit_progress(
            &app,
            asset,
            "done",
            completed,
            total,
            final_bytes,
            final_bytes,
            None,
        );
    }

    Ok(settings::model_cache_status())
}

fn partial_path(dest: &std::path::Path) -> std::path::PathBuf {
    let mut os = dest.as_os_str().to_os_string();
    os.push(".partial");
    std::path::PathBuf::from(os)
}

/// Extract a zip file in place: writes contents to the zip's parent
/// directory, then removes the zip itself. Used for `.mlmodelc.zip`
/// model bundles (whisper.cpp's CoreML encoder format) where the
/// runtime expects an unpacked `.mlmodelc/` directory adjacent to
/// the GGML weights file.
///
/// Defensive against zip-slip (malicious archives that try to escape
/// the destination via `../` paths). Each entry's path is verified
/// to be under the parent directory before writing.
fn extract_zip_in_place(zip_path: &std::path::Path) -> Result<(), String> {
    use std::io::Read;

    let parent = zip_path
        .parent()
        .ok_or_else(|| format!("zip has no parent directory: {zip_path:?}"))?
        .to_path_buf();
    let canonical_parent = parent
        .canonicalize()
        .map_err(|e| format!("canonicalize parent {parent:?}: {e}"))?;

    let file = std::fs::File::open(zip_path)
        .map_err(|e| format!("open zip {zip_path:?}: {e}"))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| format!("read zip archive {zip_path:?}: {e}"))?;

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("zip entry {i}: {e}"))?;
        let rel = match entry.enclosed_name() {
            Some(p) => p.to_path_buf(),
            None => continue, // skip absolute / parent-traversing entries
        };
        let out_path = parent.join(&rel);

        // Zip-slip guard: ensure the resolved path stays under the
        // parent. We can't `canonicalize()` non-existent paths, so
        // walk the components and reject any `..`.
        if rel.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
            return Err(format!("zip entry escapes destination: {rel:?}"));
        }
        // Also verify the joined path's prefix (after canonicalising
        // the existing parent) — belt and suspenders for symlinked
        // parents.
        if !out_path.starts_with(&canonical_parent)
            && !out_path.starts_with(&parent)
        {
            return Err(format!("zip entry outside destination: {out_path:?}"));
        }

        if entry.is_dir() {
            std::fs::create_dir_all(&out_path)
                .map_err(|e| format!("mkdir {out_path:?}: {e}"))?;
        } else {
            if let Some(parent_dir) = out_path.parent() {
                std::fs::create_dir_all(parent_dir)
                    .map_err(|e| format!("mkdir {parent_dir:?}: {e}"))?;
            }
            let mut out_file = std::fs::File::create(&out_path)
                .map_err(|e| format!("create {out_path:?}: {e}"))?;
            let mut buf = Vec::with_capacity(entry.size() as usize);
            entry
                .read_to_end(&mut buf)
                .map_err(|e| format!("read zip entry {rel:?}: {e}"))?;
            std::io::Write::write_all(&mut out_file, &buf)
                .map_err(|e| format!("write {out_path:?}: {e}"))?;
        }
    }

    std::fs::remove_file(zip_path)
        .map_err(|e| format!("remove zip after extract {zip_path:?}: {e}"))?;
    log::info!(
        "extract_zip_in_place: {} entries extracted under {parent:?}",
        archive.len(),
    );
    Ok(())
}

fn emit_progress<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    asset: &settings::DefaultModelAsset,
    state: &str,
    completed: usize,
    total: usize,
    bytes_downloaded: u64,
    bytes_total: u64,
    message: Option<String>,
) {
    let _ = app.emit(
        "voxtine:model-download",
        ModelDownloadProgress {
            id: asset.id.to_string(),
            label: asset.label.to_string(),
            path: asset.path.to_string(),
            state: state.to_string(),
            completed,
            total,
            message,
            bytes_downloaded,
            bytes_total,
        },
    );
}

// ---- Voice library commands ------------------------------------
//
// All of these operate on `<voxtine_data_dir>/voices/`. The path is
// resolved per-call so we don't have to thread it through Tauri's
// State — it's cheap (a few `dirs::config_dir` lookups) and keeps the
// command bodies small.

/// List every voice in the local library, newest-first. Lazily
/// seeds the bundled default voices on first call when the voices
/// directory is empty — so a fresh install gets working Chatterbox
/// references without the user having to upload anything. The seed
/// is a no-op once any voice exists on disk, so the cost is one
/// `read_dir` per call after that.
///
/// Also runs `purge_deprecated_bundled_voices` first so installs
/// that seeded an older bundled set (LJ Speech / JFK in the
/// pre-2026-05 release) drop those automatically. The purge is
/// scoped by id + `source: Bundled` so user-imported voices are
/// untouched. If the active voice id pointed at a purged entry, we
/// also clear it from settings — otherwise the engine driver would
/// log a "voice id no longer exists" warning on every reinit and
/// the UI's Active badge would never quiet down.
#[tauri::command]
pub fn list_voices() -> Result<Vec<VoiceManifest>, String> {
    let root = settings::voices_dir().map_err(|e| format!("{e:#}"))?;
    let purged = voices::purge_deprecated_bundled_voices(&root);
    if !purged.is_empty() {
        if let Err(e) = settings::modify(|s| {
            if let Some(active) = s.active_voice_id.as_deref() {
                if purged.removed.iter().any(|id| id == active) {
                    log::info!(
                        "list_voices: clearing active_voice_id={:?} — \
                         pointed at a deprecated bundled voice that was just purged",
                        active
                    );
                    s.active_voice_id = None;
                }
            }
            Ok(())
        }) {
            log::warn!("list_voices: failed to clear active_voice_id after purge: {e:#}");
        }
    }
    voices::seed_default_voices(&root);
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
    Ok(voices::import_voicebox_profiles(
        &root,
        &profile_ids,
        engine,
    ))
}

/// Set (or clear) the active voice id. Persists through `AppSettings`
/// so it survives an app restart. Engine reinit picks it up on the
/// next call — this command does NOT trigger reinit on its own;
/// the frontend chains a `engine_reinitialize` after when the user
/// wants the change applied immediately.
#[tauri::command]
pub fn set_active_voice(id: Option<String>) -> Result<(), String> {
    settings::modify(|s| {
        s.active_voice_id = id;
        Ok(())
    })
    .map(|_| ())
    .map_err(|e| format!("{e:#}"))
}

/// Atomic engine-and-voice activation. Sets `models.tts_engine`
/// and `active_voice_id` together under a single `settings::modify`
/// critical section so two concurrent activations (rapid
/// double-click) can't drop one of the writes.
///
/// Use this from voice rows — both fields change as a single
/// observable transition. For engine cards that should NOT touch
/// the active voice (cloning engines, where the user picked a
/// voice earlier and we just want to switch which engine reads
/// it), use [`activate_engine`] instead.
///
/// The previous flow was `update_settings → set_active_voice` from
/// the frontend, two separate Tauri calls each doing their own
/// load+save. Last-write-wins on the second `save` could clobber
/// the first call's `tts_engine` write whenever a fresh activation
/// arrived mid-flight.
#[tauri::command]
pub fn activate_voice(
    tts_engine: settings::TtsEngine,
    voice_id: Option<String>,
) -> Result<(), String> {
    settings::modify(|s| {
        s.models.tts_engine = tts_engine;
        s.active_voice_id = voice_id;
        Ok(())
    })
    .map(|_| ())
    .map_err(|e| format!("{e:#}"))
}

/// Atomic engine-only activation. Sets `models.tts_engine` and
/// optionally clears `active_voice_id` (for non-cloning engines,
/// where a stale active voice would just confuse the UI).
///
/// `clear_voice = true` for Kokoro / Piper (the active voice is
/// irrelevant; clearing prevents a "ghost" Active badge against an
/// unrelated cloning voice). `clear_voice = false` for cloning
/// engines, where the user's previously-picked voice should
/// persist as the active one.
#[tauri::command]
pub fn activate_engine(
    tts_engine: settings::TtsEngine,
    clear_voice: bool,
) -> Result<(), String> {
    settings::modify(|s| {
        s.models.tts_engine = tts_engine;
        if clear_voice {
            s.active_voice_id = None;
        }
        Ok(())
    })
    .map(|_| ())
    .map_err(|e| format!("{e:#}"))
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
