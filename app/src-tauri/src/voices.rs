//! Voice library — file-backed store of cloned / imported reference
//! voices the user can pick for the active TTS engine.
//!
//! Layout under `<app_data>/voxtine/voices/`:
//!
//! ```text
//! voices/
//! ├── <voice-id>/
//! │   ├── audio.wav         ← the reference clip (always WAV)
//! │   └── manifest.json     ← name, transcript, engine, source, created_at
//! └── …
//! ```
//!
//! We deliberately don't re-encode the WAV — we copy whatever the user
//! supplied (after a magic-bytes sanity check). The cloning architecture
//! (e.g. Chatterbox) handles resampling + mono-downmix at load time via
//! `VoiceReference::load_wav` + `VoiceReference::resampled`.
//!
//! Source-of-truth for the manifest schema lives here. The `Recorded`
//! variant is intentionally NOT defined — recording is out of scope for
//! v1 (file upload + Voicebox import only). When recording lands, add a
//! new `VoiceSource::Recorded` arm and a migration path for old
//! manifests (serde's untagged-enum-with-fallback pattern).

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Filename for the voice's reference WAV inside its directory.
pub const AUDIO_FILENAME: &str = "audio.wav";
/// Filename for the JSON manifest inside the voice directory.
pub const MANIFEST_FILENAME: &str = "manifest.json";

/// Subdirectory under the app-data root that holds every voice.
pub const VOICES_SUBDIR: &str = "voices";

/// Persisted descriptor for one voice. Round-trips via `serde_json`
/// to `<voice_dir>/manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VoiceManifest {
    /// Stable identifier — also the on-disk directory name.
    pub id: String,
    pub name: String,
    /// Reference transcript. Required when `engine == Chatterbox` (the
    /// cloning architecture needs (audio, transcript) pairs); empty
    /// strings are tolerated for non-cloning engines (e.g. Kokoro,
    /// where we only use `name` to pick a built-in voice id).
    pub transcript: String,
    pub engine: VoiceEngineKind,
    /// BCP-47 language tag if the user set one (e.g. `"en"`, `"en-US"`).
    pub language: Option<String>,
    pub source: VoiceSource,
    /// ISO-8601 / RFC-3339 UTC timestamp when this manifest was first
    /// written. Used for sort order in `list_voices()`.
    pub created_at: String,
}

/// Which TTS architecture this voice targets. Determines how the
/// engine driver wires the voice into `TtsSettings`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VoiceEngineKind {
    /// Chatterbox-Turbo voice cloning. Uses the WAV directly via
    /// `VoiceReference::load_wav`.
    Chatterbox,
    /// Chatterbox **Multilingual** voice cloning — the 23-language
    /// sibling of Turbo. Uses the WAV directly via
    /// `VoiceReference::load_wav`; the `language` field on the
    /// manifest selects the synthesis language.
    ChatterboxMultilingual,
    /// Qwen3-TTS multilingual voice cloning. Uses the WAV directly
    /// via `VoiceReference::load_wav`; the `language` field on the
    /// manifest selects the synthesis language.
    Qwen3Tts,
    /// Kokoro preset voice. The `name` field is interpreted as the
    /// voice id (e.g. `"af_bella"`); WAV is ignored at synth time but
    /// retained on disk for symmetry with cloning entries.
    Kokoro,
    /// Sine-tone smoke test. No model. Useful when validating the UI
    /// without loading a real architecture.
    Sine,
}

/// Where the voice came from. Kept narrow — we only track sources we
/// know how to reproduce (e.g. for re-importing after a wipe).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VoiceSource {
    /// User uploaded a WAV from disk.
    Uploaded,
    /// Imported from a local Voicebox install. `profile_id` lets the
    /// UI flag duplicates if the user re-imports the same voice.
    ImportedVoicebox { profile_id: String },
    /// Bundled with the app — written to disk on first launch from
    /// `app/src-tauri/resources/default_voices/`. Lets users try
    /// cloning engines (Chatterbox, etc.) without first having to
    /// upload their own reference recording. Deleted bundled voices
    /// stay deleted; re-seeding only happens when the voices
    /// directory is completely empty.
    Bundled,
}

/// Frontend-friendly summary of a Voicebox profile that's available
/// to import. Built by [`list_voicebox_profiles`].
#[derive(Debug, Clone, Serialize)]
pub struct VoiceboxProfileSummary {
    pub id: String,
    pub name: String,
    pub language: Option<String>,
    pub sample_count: usize,
    /// True if `voicebox::import()` would succeed — i.e. it's a
    /// `cloned` profile with at least one transcribed sample. Preset
    /// / designed / unknown profiles surface with `false` so the UI
    /// can show them but disable their checkbox.
    pub can_import: bool,
}

/// Resolve `<voices_root>/<voice_id>/`. Doesn't create — caller is
/// responsible for `create_dir_all` when writing.
pub fn voice_dir(voices_root: &Path, voice_id: &str) -> PathBuf {
    voices_root.join(voice_id)
}

/// List every readable manifest under `voices_root`, sorted newest
/// first by `created_at`. Returns `Ok(vec![])` when the directory
/// doesn't exist (clean install, never imported a voice yet).
///
/// Best-effort: a single corrupt manifest is logged and skipped, not
/// fatal — the rest of the library should still surface.
/// Default voice references bundled with the app, embedded into the
/// binary at compile time so first-launch doesn't depend on network
/// or external file paths. The first time `voices_root` exists but
/// is empty, [`seed_default_voices`] writes one directory per entry
/// so the user has a working cloning reference for every cloning
/// engine out of the box.
///
/// The audio files live at `app/src-tauri/resources/default_voices/`
/// and are committed to the repo (~5 MB total). All entries today
/// are upstream demo references from the model author repos
/// (`onnx-community/chatterbox-onnx`,
/// `onnx-community/chatterbox-multilingual-onnx`,
/// `pltobing/Qwen3-TTS-Streaming-ONNX`); the older CC0 LJ Speech /
/// JFK references were dropped because their voice quality through
/// the modern cloning engines was clearly worse than the upstream
/// demos. Existing installs that seeded those three are cleaned up
/// by [`purge_deprecated_bundled_voices`]. See `NOTICE.md` for
/// license attributions.
const BUNDLED_VOICES: &[BundledVoice] = &[
    // ---- Mochi (project default) — Chatterbox-Turbo with transcript.
    // First entry so a fresh install with `tts_engine = chatterbox`
    // and no `active_voice_id` set has something obvious to pick at
    // the top of the Voices page list. Carries a real transcript so
    // it works on Turbo without any extra setup.
    BundledVoice {
        id: "default-mochi",
        name: "Mochi",
        transcript:
            "Hi! My name is Mochi, and I'm a friendly, kind-hearted girl who \
             loves making people smile. I'm super passionate about the things \
             I care about, and I always give my whole heart, whether it's \
             helping a friend or chasing a dream. Some people say I'm really \
             kawaii, but I think it's just because I enjoy the little happy \
             moments in life and try to share that warmth with everyone \
             around me. I can be a bit shy at first, but once we're friends, \
             I'll always be there for you!",
        engine: VoiceEngineKind::Chatterbox,
        language: "en",
        audio: include_bytes!("../resources/default_voices/mochi.wav"),
    },

    // ---- Chatterbox default reference (from `onnx-community/chatterbox-onnx`)
    // and its multilingual sibling (`onnx-community/chatterbox-multilingual-onnx`).
    // Tagged for the multilingual engine because the upstream repos ship
    // them as audio-only references — no transcript documented. They're
    // still cross-engine reusable on Qwen3-TTS via the compatibility
    // predicate; users who want to use them on Turbo can add a
    // transcript via Add Voice.
    BundledVoice {
        id: "default-chatterbox-onnx",
        name: "Default — Chatterbox (onnx-community)",
        transcript: "",
        engine: VoiceEngineKind::ChatterboxMultilingual,
        language: "en",
        audio: include_bytes!("../resources/default_voices/chatterbox_default.wav"),
    },
    BundledVoice {
        id: "default-chatterbox-mtl-onnx",
        name: "Default — Chatterbox MTL (onnx-community)",
        transcript: "",
        engine: VoiceEngineKind::ChatterboxMultilingual,
        language: "en",
        audio: include_bytes!("../resources/default_voices/chatterbox_mtl_default.wav"),
    },

    // ---- Qwen3-TTS demo references (from `pltobing/Qwen3-TTS-Streaming-ONNX/audio_ref`).
    // These are the cloning demos shipped with the upstream model.
    // Audio-only — no transcripts upstream — so tagged Qwen3Tts and
    // cross-engine reusable on Chatterbox MTL via the compatibility
    // predicate. Names preserve the upstream filenames so anyone
    // following the model card can match them up. Some are clearly
    // character / public-figure clones — see `NOTICE.md` for the
    // licensing posture.
    BundledVoice {
        id: "default-qwen3-david-attenborough",
        name: "Default — David Attenborough (Qwen3-TTS demo)",
        transcript: "",
        engine: VoiceEngineKind::Qwen3Tts,
        language: "en",
        audio: include_bytes!("../resources/default_voices/david-attenborough.wav"),
    },
    BundledVoice {
        id: "default-qwen3-female-shadowheart",
        name: "Default — Shadowheart (Qwen3-TTS demo)",
        transcript: "",
        engine: VoiceEngineKind::Qwen3Tts,
        language: "en",
        audio: include_bytes!("../resources/default_voices/female_shadowheart.wav"),
    },
    BundledVoice {
        id: "default-qwen3-male-old-movie",
        name: "Default — Old Movie (Qwen3-TTS demo)",
        transcript: "",
        engine: VoiceEngineKind::Qwen3Tts,
        language: "en",
        audio: include_bytes!("../resources/default_voices/male_old_movie.wav"),
    },
    BundledVoice {
        id: "default-qwen3-male-petergriffin",
        name: "Default — Peter Griffin (Qwen3-TTS demo)",
        transcript: "",
        engine: VoiceEngineKind::Qwen3Tts,
        language: "en",
        audio: include_bytes!("../resources/default_voices/male_petergriffin.wav"),
    },
    BundledVoice {
        id: "default-qwen3-male-stewie",
        name: "Default — Stewie (Qwen3-TTS demo)",
        transcript: "",
        engine: VoiceEngineKind::Qwen3Tts,
        language: "en",
        audio: include_bytes!("../resources/default_voices/male_stewie.wav"),
    },
    BundledVoice {
        id: "default-qwen3-rick-sanchez",
        name: "Default — Rick Sanchez (Qwen3-TTS demo)",
        transcript: "",
        engine: VoiceEngineKind::Qwen3Tts,
        language: "en",
        audio: include_bytes!("../resources/default_voices/rick-sanchez.wav"),
    },
];

struct BundledVoice {
    id: &'static str,
    name: &'static str,
    /// Empty string for audio-only voices (cloning engines that
    /// ignore the transcript at synth time). Non-empty for voices
    /// usable on Chatterbox Turbo, which cross-attends on it.
    transcript: &'static str,
    /// Manifest engine kind. Cross-engine compatibility means a
    /// voice tagged for one cloning engine still surfaces under the
    /// other compatible ones (modulo Turbo's transcript guard); the
    /// tag is the "primary" home + what the Voices page filter
    /// uses as a default sort.
    engine: VoiceEngineKind,
    /// BCP-47 language tag for the speaker's language. Used by the
    /// multilingual engines (MTL / Qwen3) to pick the synthesis
    /// language at engine build.
    language: &'static str,
    audio: &'static [u8],
}

/// Ensure every entry in [`BUNDLED_VOICES`] is present in
/// `voices_root`. Writes any missing manifest+audio pair; leaves
/// existing entries untouched (so a user who renamed a bundled
/// voice in place keeps that customisation).
///
/// Bundled voices are treated as a fixed read-only catalog that
/// always coexists with the user's imported voices. The trash
/// button on a Bundled row is hidden in the UI; if a user manages
/// to delete a bundled voice via the filesystem, this function
/// re-creates it on the next `list_voices` call. Users wanting to
/// permanently remove a bundled voice should rebuild the app with
/// the matching `BundledVoice` entry stripped from the const (the
/// `NOTICE.md` deployment-strip path).
///
/// Errors writing individual voices are logged but not propagated:
/// a missing default is annoying but shouldn't refuse to launch the
/// app. The caller (`commands::list_voices`) calls this lazily on
/// every list — cheap because the per-id existence check is a few
/// `Path::exists` calls in the steady state.
pub fn seed_default_voices(voices_root: &Path) {
    if let Err(e) = std::fs::create_dir_all(voices_root) {
        log::warn!("seed_default_voices: mkdir {voices_root:?} failed: {e}");
        return;
    }
    let mut written = 0usize;
    for bv in BUNDLED_VOICES {
        let manifest_path = voice_dir(voices_root, bv.id).join(MANIFEST_FILENAME);
        if manifest_path.exists() {
            continue;
        }
        match write_bundled_voice(voices_root, bv) {
            Ok(()) => written += 1,
            Err(e) => log::warn!(
                "seed_default_voices: failed to write {} ({}): {e:#}",
                bv.id,
                bv.name
            ),
        }
    }
    if written > 0 {
        log::info!(
            "seed_default_voices: wrote {written} of {} bundled voice(s) ({} already on disk)",
            BUNDLED_VOICES.len(),
            BUNDLED_VOICES.len() - written,
        );
    }
}

/// Voice ids that previous versions of the app seeded into the
/// bundled set but that we no longer ship. Sweep on every launch
/// so existing installs catch up automatically — without this, a
/// user who installed before the bundle change would carry the
/// stale voices forever, since `seed_default_voices` only fires on
/// an empty directory.
///
/// We restrict the sweep to manifests that still claim
/// `source: Bundled`. The id is a string and could in theory be
/// reused by an unrelated user-created voice; checking the source
/// stops us from deleting anyone's customisation that happens to
/// collide.
const DEPRECATED_BUNDLED_IDS: &[&str] = &[
    "default-ljspeech-female-1",
    "default-ljspeech-female-2",
    "default-jfk-male",
];

/// Outcome of [`purge_deprecated_bundled_voices`] — the voice ids
/// that were actually removed. Empty in steady state. The caller
/// uses it to clear `active_voice_id` if it pointed at one of the
/// purged voices, so the next engine reinit doesn't try to load a
/// reference whose audio file was just deleted.
#[derive(Debug, Default, Clone)]
pub struct PurgeResult {
    pub removed: Vec<String>,
}

impl PurgeResult {
    pub fn is_empty(&self) -> bool {
        self.removed.is_empty()
    }
}

/// One-shot cleanup that removes any leftover bundled voices in
/// `DEPRECATED_BUNDLED_IDS`. Idempotent: a directory that has
/// already been swept stays swept (the function reads `read_dir`
/// once and skips ids whose manifest path doesn't exist), so the
/// hot path on every `list_voices` call costs three `Path::exists`
/// checks plus one tiny manifest read per match.
pub fn purge_deprecated_bundled_voices(voices_root: &Path) -> PurgeResult {
    let mut result = PurgeResult::default();
    for id in DEPRECATED_BUNDLED_IDS {
        let dir = voice_dir(voices_root, id);
        let manifest_path = dir.join(MANIFEST_FILENAME);
        if !manifest_path.exists() {
            continue;
        }
        // Only remove if the manifest still claims this is a
        // Bundled voice. Skip if a user customised the entry by
        // hand (extremely unlikely; the UI doesn't expose that).
        let manifest = match read_manifest(&manifest_path) {
            Ok(m) => m,
            Err(e) => {
                log::warn!(
                    "purge_deprecated_bundled_voices: skipping {id}, \
                     manifest unreadable: {e:#}"
                );
                continue;
            }
        };
        if !matches!(manifest.source, VoiceSource::Bundled) {
            log::info!(
                "purge_deprecated_bundled_voices: keeping {id} — \
                 source is {:?}, not Bundled",
                manifest.source
            );
            continue;
        }
        match std::fs::remove_dir_all(&dir) {
            Ok(()) => {
                log::info!("purge_deprecated_bundled_voices: removed {id}");
                result.removed.push(id.to_string());
            }
            Err(e) => {
                log::warn!(
                    "purge_deprecated_bundled_voices: failed to remove {id} at {dir:?}: {e}"
                );
            }
        }
    }
    result
}

fn write_bundled_voice(voices_root: &Path, bv: &BundledVoice) -> Result<()> {
    if !looks_like_wav(bv.audio) {
        return Err(anyhow!(
            "bundled voice {} is not a WAV (build-time bug — fix the bytes at \
             resources/default_voices/)",
            bv.id
        ));
    }
    let dir = voice_dir(voices_root, bv.id);
    // Half-write rollback: if any step after `mkdir` fails, remove
    // the directory we just created. Without this, a partial write
    // would leave an orphan dir without a valid manifest — the next
    // `seed_default_voices` call's per-id `manifest.exists()` check
    // would correctly retry the write, but `list_voices` would
    // briefly surface the broken directory as a manifest-read error.
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("voices: mkdir {dir:?}"))?;
    let result = (|| {
        std::fs::write(dir.join(AUDIO_FILENAME), bv.audio)
            .with_context(|| format!("voices: write bundled audio under {dir:?}"))?;
        let manifest = VoiceManifest {
            id: bv.id.to_string(),
            name: bv.name.to_string(),
            transcript: bv.transcript.to_string(),
            engine: bv.engine,
            language: Some(bv.language.to_string()),
            source: VoiceSource::Bundled,
            created_at: now_iso8601(),
        };
        write_manifest(&dir.join(MANIFEST_FILENAME), &manifest)?;
        Ok(())
    })();
    if result.is_err() {
        if let Err(rm_err) = std::fs::remove_dir_all(&dir) {
            log::warn!(
                "write_bundled_voice: rollback of partial dir {dir:?} failed: {rm_err}; \
                 next seed may skip due to orphan directory"
            );
        }
    }
    result
}

pub fn list_voices(voices_root: &Path) -> Result<Vec<VoiceManifest>> {
    if !voices_root.exists() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in std::fs::read_dir(voices_root)
        .with_context(|| format!("voices: read_dir {voices_root:?}"))?
    {
        let entry = match entry {
            Ok(e) => e,
            Err(e) => {
                log::warn!("voices: skipping unreadable entry: {e}");
                continue;
            }
        };
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let manifest_path = path.join(MANIFEST_FILENAME);
        if !manifest_path.exists() {
            continue;
        }
        match read_manifest(&manifest_path) {
            Ok(m) => out.push(m),
            Err(e) => {
                log::warn!(
                    "voices: skipping {path:?} — manifest unreadable: {e:#}"
                );
            }
        }
    }
    // Newest first. `created_at` is RFC-3339, so lexicographic order
    // matches chronological order; descending = newest first.
    out.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    Ok(out)
}

/// Read a single manifest from disk.
pub fn read_manifest(manifest_path: &Path) -> Result<VoiceManifest> {
    let body = std::fs::read_to_string(manifest_path)
        .with_context(|| format!("voices: read {manifest_path:?}"))?;
    let m: VoiceManifest = serde_json::from_str(&body)
        .with_context(|| format!("voices: parse JSON {manifest_path:?}"))?;
    Ok(m)
}

/// Write a manifest atomically-ish: write to `manifest.json.tmp`,
/// rename over the destination. Survives a crash mid-write without
/// leaving the manifest truncated.
pub fn write_manifest(manifest_path: &Path, manifest: &VoiceManifest) -> Result<()> {
    let dir = manifest_path.parent().ok_or_else(|| {
        anyhow!("voices: manifest path has no parent: {manifest_path:?}")
    })?;
    std::fs::create_dir_all(dir)
        .with_context(|| format!("voices: mkdir {dir:?}"))?;
    let tmp = manifest_path.with_extension("json.tmp");
    let body = serde_json::to_string_pretty(manifest)
        .context("voices: serialize manifest")?;
    std::fs::write(&tmp, body)
        .with_context(|| format!("voices: write {tmp:?}"))?;
    std::fs::rename(&tmp, manifest_path)
        .with_context(|| format!("voices: rename {tmp:?} -> {manifest_path:?}"))?;
    Ok(())
}

/// Quick magic-bytes sniff: WAV files start with `RIFF…WAVE`. We
/// don't try to parse — the cloning architecture's loader does that
/// at runtime with `hound`, and a malformed-but-RIFF WAV will fail
/// there with a clear error rather than at upload time.
pub fn looks_like_wav(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
}

/// Validate fields the on-disk manifest will eventually carry.
fn validate_inputs(name: &str, transcript: &str, engine: VoiceEngineKind) -> Result<()> {
    if name.trim().is_empty() {
        return Err(anyhow!("voice name must not be empty"));
    }
    if matches!(engine, VoiceEngineKind::Chatterbox) && transcript.trim().is_empty() {
        return Err(anyhow!(
            "Chatterbox voices require a transcript of the reference audio — \
             leave it empty only for Kokoro / Sine"
        ));
    }
    Ok(())
}

/// Materialise a new voice from in-memory WAV bytes (typical when the
/// frontend reads a file the user picked via `<input type=file>` and
/// hands the bytes to Tauri). Writes audio + manifest, returns the
/// fresh manifest.
pub fn add_voice_from_bytes(
    voices_root: &Path,
    name: &str,
    audio_bytes: &[u8],
    transcript: &str,
    engine: VoiceEngineKind,
    language: Option<String>,
) -> Result<VoiceManifest> {
    validate_inputs(name, transcript, engine)?;
    // Guard against runaway uploads — voice references are typically
    // 100KB–1MB. 50 MB is generous (a 5-minute 24-bit 48kHz stereo WAV
    // is ~100 MB; we cap below that and tell the user to trim). The
    // frontend should pre-flight too, but this is the authoritative
    // limit and protects against IPC abuse.
    const MAX_UPLOAD_BYTES: usize = 50 * 1024 * 1024;
    if audio_bytes.len() > MAX_UPLOAD_BYTES {
        return Err(anyhow!(
            "uploaded WAV is {} bytes — the limit is {} bytes (~50 MB). \
             Trim the reference clip; voice references should be under 30 s.",
            audio_bytes.len(),
            MAX_UPLOAD_BYTES,
        ));
    }
    if !looks_like_wav(audio_bytes) {
        return Err(anyhow!(
            "uploaded audio is not a WAV file (magic bytes don't match RIFF/WAVE)"
        ));
    }

    let id = uuid::Uuid::new_v4().to_string();
    let dir = voice_dir(voices_root, &id);
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("voices: mkdir {dir:?}"))?;
    let audio_path = dir.join(AUDIO_FILENAME);
    std::fs::write(&audio_path, audio_bytes)
        .with_context(|| format!("voices: write audio {audio_path:?}"))?;

    let manifest = VoiceManifest {
        id: id.clone(),
        name: name.trim().to_string(),
        transcript: transcript.trim().to_string(),
        engine,
        language: language.filter(|s| !s.trim().is_empty()),
        source: VoiceSource::Uploaded,
        created_at: now_iso8601(),
    };
    write_manifest(&dir.join(MANIFEST_FILENAME), &manifest)?;
    Ok(manifest)
}

/// Like [`add_voice_from_bytes`] but for a path to a WAV already on
/// disk. Used by the Voicebox importer (the source WAV lives inside
/// voicebox's data dir; we copy it into our own tree so the voice
/// works even after voicebox is uninstalled).
pub fn add_voice_from_file(
    voices_root: &Path,
    name: &str,
    audio_src: &Path,
    transcript: &str,
    engine: VoiceEngineKind,
    language: Option<String>,
    source: VoiceSource,
) -> Result<VoiceManifest> {
    validate_inputs(name, transcript, engine)?;
    if !audio_src.exists() {
        return Err(anyhow!("audio source not found: {audio_src:?}"));
    }
    let bytes = std::fs::read(audio_src)
        .with_context(|| format!("voices: read source WAV {audio_src:?}"))?;
    if !looks_like_wav(&bytes) {
        return Err(anyhow!(
            "source file is not a WAV: {audio_src:?}"
        ));
    }
    let id = uuid::Uuid::new_v4().to_string();
    let dir = voice_dir(voices_root, &id);
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("voices: mkdir {dir:?}"))?;
    std::fs::write(dir.join(AUDIO_FILENAME), &bytes)
        .with_context(|| format!("voices: write audio under {dir:?}"))?;

    let manifest = VoiceManifest {
        id: id.clone(),
        name: name.trim().to_string(),
        transcript: transcript.trim().to_string(),
        engine,
        language: language.filter(|s| !s.trim().is_empty()),
        source,
        created_at: now_iso8601(),
    };
    write_manifest(&dir.join(MANIFEST_FILENAME), &manifest)?;
    Ok(manifest)
}

/// Remove a voice's directory. Idempotent: deleting a voice that's
/// already gone is `Ok(())`. Returns an error only if the directory
/// exists and the OS refuses to remove it (permissions, etc.).
pub fn delete_voice(voices_root: &Path, voice_id: &str) -> Result<()> {
    let dir = voice_dir(voices_root, voice_id);
    if !dir.exists() {
        return Ok(());
    }
    std::fs::remove_dir_all(&dir)
        .with_context(|| format!("voices: rmdir {dir:?}"))?;
    Ok(())
}

/// Look up a single voice by id. `Ok(None)` when no manifest exists
/// (already deleted, or a leftover from a partial write).
pub fn get_voice(voices_root: &Path, voice_id: &str) -> Result<Option<VoiceManifest>> {
    let manifest = voice_dir(voices_root, voice_id).join(MANIFEST_FILENAME);
    if !manifest.exists() {
        return Ok(None);
    }
    Ok(Some(read_manifest(&manifest)?))
}

/// Resolve the absolute path to a voice's reference WAV.
pub fn audio_path(voices_root: &Path, voice_id: &str) -> PathBuf {
    voice_dir(voices_root, voice_id).join(AUDIO_FILENAME)
}

/// Format `chrono::Utc::now()` as RFC-3339, the standard
/// machine-readable subset of ISO-8601.
fn now_iso8601() -> String {
    chrono::Utc::now().to_rfc3339()
}

// ---------------------------------------------------------------------
// Voicebox bridge
// ---------------------------------------------------------------------

/// Discover Voicebox profiles via core's `voicebox::discover_profiles`
/// and fold them into the frontend-friendly summary shape.
///
/// Returns `Ok(vec![])` when Voicebox isn't installed — that's the
/// "show the user a friendly empty state" signal, not an error.
pub fn list_voicebox_profiles() -> Result<Vec<VoiceboxProfileSummary>> {
    use voxtine_core::inference::voice::voicebox::{discover_profiles, VoiceType};
    let profiles = discover_profiles()
        .map_err(|e| anyhow!("voicebox discover failed: {e:#}"))?;
    let mut out = Vec::with_capacity(profiles.len());
    for p in profiles {
        let has_transcript = p.samples.iter().any(|s| {
            s.transcript
                .as_deref()
                .map(|t| !t.trim().is_empty())
                .unwrap_or(false)
        });
        let can_import = matches!(p.voice_type, VoiceType::Cloned)
            && !p.samples.is_empty()
            && has_transcript;
        out.push(VoiceboxProfileSummary {
            id: p.id,
            name: p.name,
            language: p.language,
            sample_count: p.samples.len(),
            can_import,
        });
    }
    Ok(out)
}

/// Import a list of Voicebox profiles into the local voice library.
/// Returns the manifests that succeeded — failed ids are logged but
/// not surfaced as a hard error (one bad profile shouldn't kill the
/// whole batch).
pub fn import_voicebox_profiles(
    voices_root: &Path,
    profile_ids: &[String],
    engine: VoiceEngineKind,
) -> Vec<VoiceManifest> {
    use voxtine_core::inference::voice::voicebox::{discover_profiles, import};
    let profiles = match discover_profiles() {
        Ok(p) => p,
        Err(e) => {
            log::warn!("voicebox import: discover failed: {e:#}");
            return Vec::new();
        }
    };
    let mut out = Vec::new();
    for pid in profile_ids {
        let Some(p) = profiles.iter().find(|p| &p.id == pid) else {
            log::warn!("voicebox import: profile {pid} not found in voicebox DB");
            continue;
        };
        let vref = match import(p) {
            Ok(v) => v,
            Err(e) => {
                log::warn!(
                    "voicebox import: {pid} ({name:?}): {e:#}",
                    name = p.name
                );
                continue;
            }
        };
        // The reference's `source` field is the absolute path inside
        // voicebox's data dir. Copy that file into our own tree so the
        // voice survives a voicebox uninstall.
        let Some(src) = vref.source.as_deref() else {
            log::warn!(
                "voicebox import: {pid}: imported VoiceReference has no source path"
            );
            continue;
        };
        let manifest = add_voice_from_file(
            voices_root,
            &p.name,
            src,
            &vref.transcript,
            engine,
            p.language.clone(),
            VoiceSource::ImportedVoicebox {
                profile_id: p.id.clone(),
            },
        );
        match manifest {
            Ok(m) => out.push(m),
            Err(e) => {
                log::warn!("voicebox import: {pid}: write failed: {e:#}");
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Build the minimum WAV we can get away with: a 16-bit mono
    /// header with zero samples. Enough to satisfy `looks_like_wav`
    /// + the test assertions; we don't actually decode it here.
    fn minimal_wav_bytes() -> Vec<u8> {
        let mut v = Vec::new();
        // RIFF chunk
        v.extend_from_slice(b"RIFF");
        v.extend_from_slice(&36u32.to_le_bytes()); // chunk size
        v.extend_from_slice(b"WAVE");
        // fmt chunk
        v.extend_from_slice(b"fmt ");
        v.extend_from_slice(&16u32.to_le_bytes()); // subchunk1 size
        v.extend_from_slice(&1u16.to_le_bytes()); // PCM
        v.extend_from_slice(&1u16.to_le_bytes()); // mono
        v.extend_from_slice(&16_000u32.to_le_bytes()); // sample rate
        v.extend_from_slice(&32_000u32.to_le_bytes()); // byte rate
        v.extend_from_slice(&2u16.to_le_bytes()); // block align
        v.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
        // data chunk
        v.extend_from_slice(b"data");
        v.extend_from_slice(&0u32.to_le_bytes());
        v
    }

    #[test]
    fn list_returns_empty_when_dir_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("nope");
        let v = list_voices(&root).unwrap();
        assert!(v.is_empty());
    }

    #[test]
    fn write_then_read_round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let m = VoiceManifest {
            id: "abc".into(),
            name: "Morgan".into(),
            transcript: "hello world".into(),
            engine: VoiceEngineKind::Chatterbox,
            language: Some("en".into()),
            source: VoiceSource::Uploaded,
            created_at: now_iso8601(),
        };
        std::fs::create_dir_all(root.join("abc")).unwrap();
        let mp = root.join("abc").join(MANIFEST_FILENAME);
        write_manifest(&mp, &m).unwrap();
        let back = read_manifest(&mp).unwrap();
        assert_eq!(back, m);
    }

    #[test]
    fn add_voice_happy_path_creates_audio_and_manifest() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let bytes = minimal_wav_bytes();
        let m = add_voice_from_bytes(
            root,
            "Test Voice",
            &bytes,
            "the rain in spain",
            VoiceEngineKind::Chatterbox,
            Some("en".into()),
        )
        .unwrap();

        // Manifest fields
        assert_eq!(m.name, "Test Voice");
        assert_eq!(m.transcript, "the rain in spain");
        assert_eq!(m.engine, VoiceEngineKind::Chatterbox);
        assert_eq!(m.language.as_deref(), Some("en"));
        assert!(matches!(m.source, VoiceSource::Uploaded));
        assert!(!m.id.is_empty());

        // Files on disk
        let dir = voice_dir(root, &m.id);
        assert!(dir.join(AUDIO_FILENAME).exists());
        assert!(dir.join(MANIFEST_FILENAME).exists());

        // list_voices sees it
        let listed = list_voices(root).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, m.id);
    }

    #[test]
    fn add_voice_rejects_non_wav() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let err = add_voice_from_bytes(
            root,
            "x",
            b"not a wav",
            "transcript",
            VoiceEngineKind::Chatterbox,
            None,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("WAV"));
    }

    #[test]
    fn add_voice_rejects_empty_name() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let err = add_voice_from_bytes(
            root,
            "   ",
            &minimal_wav_bytes(),
            "x",
            VoiceEngineKind::Chatterbox,
            None,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("name"));
    }

    #[test]
    fn add_voice_chatterbox_requires_transcript() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let err = add_voice_from_bytes(
            root,
            "Test",
            &minimal_wav_bytes(),
            "   ",
            VoiceEngineKind::Chatterbox,
            None,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("transcript"));
    }

    #[test]
    fn add_voice_kokoro_allows_empty_transcript() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let m = add_voice_from_bytes(
            root,
            "af_bella",
            &minimal_wav_bytes(),
            "",
            VoiceEngineKind::Kokoro,
            None,
        )
        .unwrap();
        assert_eq!(m.engine, VoiceEngineKind::Kokoro);
    }

    #[test]
    fn add_voice_from_file_copies_source() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        // Source WAV outside the voices tree.
        let src = tmp.path().join("source.wav");
        let mut f = std::fs::File::create(&src).unwrap();
        f.write_all(&minimal_wav_bytes()).unwrap();

        let m = add_voice_from_file(
            &root.join(VOICES_SUBDIR),
            "Imported",
            &src,
            "transcript",
            VoiceEngineKind::Chatterbox,
            None,
            VoiceSource::ImportedVoicebox {
                profile_id: "p1".into(),
            },
        )
        .unwrap();
        let copied = root.join(VOICES_SUBDIR).join(&m.id).join(AUDIO_FILENAME);
        assert!(copied.exists());
    }

    #[test]
    fn add_voice_from_file_errors_on_missing_source() {
        let tmp = tempfile::tempdir().unwrap();
        let err = add_voice_from_file(
            tmp.path(),
            "x",
            Path::new("definitely-not-a-real-path.wav"),
            "t",
            VoiceEngineKind::Chatterbox,
            None,
            VoiceSource::Uploaded,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("not found"));
    }

    #[test]
    fn delete_voice_is_idempotent() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        // Delete on missing dir doesn't error.
        delete_voice(root, "ghost").unwrap();
        // Add + delete + re-delete also fine.
        let m = add_voice_from_bytes(
            root,
            "doomed",
            &minimal_wav_bytes(),
            "x",
            VoiceEngineKind::Chatterbox,
            None,
        )
        .unwrap();
        assert!(voice_dir(root, &m.id).exists());
        delete_voice(root, &m.id).unwrap();
        assert!(!voice_dir(root, &m.id).exists());
        delete_voice(root, &m.id).unwrap();
    }

    #[test]
    fn list_voices_sorts_newest_first() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        // Write three manifests with monotonic timestamps so the
        // sort order is deterministic regardless of FS read_dir order.
        for (idx, t) in ["2026-04-25T00:00:00Z", "2026-04-26T00:00:00Z", "2026-04-27T00:00:00Z"]
            .iter()
            .enumerate()
        {
            let id = format!("v{idx}");
            let dir = root.join(&id);
            std::fs::create_dir_all(&dir).unwrap();
            let m = VoiceManifest {
                id: id.clone(),
                name: format!("v{idx}"),
                transcript: "x".into(),
                engine: VoiceEngineKind::Chatterbox,
                language: None,
                source: VoiceSource::Uploaded,
                created_at: (*t).into(),
            };
            write_manifest(&dir.join(MANIFEST_FILENAME), &m).unwrap();
        }
        let listed = list_voices(root).unwrap();
        assert_eq!(listed.len(), 3);
        assert_eq!(listed[0].id, "v2"); // newest
        assert_eq!(listed[2].id, "v0"); // oldest
    }

    #[test]
    fn list_voices_skips_unreadable_manifests() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        // One good voice
        let _ = add_voice_from_bytes(
            root,
            "good",
            &minimal_wav_bytes(),
            "x",
            VoiceEngineKind::Chatterbox,
            None,
        )
        .unwrap();
        // One broken voice (unparseable JSON)
        let bad = root.join("broken");
        std::fs::create_dir_all(&bad).unwrap();
        std::fs::write(bad.join(MANIFEST_FILENAME), "{ not json").unwrap();

        let listed = list_voices(root).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "good");
    }

    #[test]
    fn looks_like_wav_basic() {
        assert!(looks_like_wav(&minimal_wav_bytes()));
        assert!(!looks_like_wav(b"RIFF???"));
        assert!(!looks_like_wav(b"NOPE"));
        assert!(!looks_like_wav(b""));
    }

    #[test]
    fn get_voice_returns_none_when_missing() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(get_voice(tmp.path(), "ghost").unwrap().is_none());
    }

    /// purge_deprecated_bundled_voices removes a Bundled manifest
    /// matching DEPRECATED_BUNDLED_IDS, leaves user-imported voices
    /// alone (even if their id collides with a deprecated one), and
    /// is idempotent — running twice removes the same set as
    /// running once.
    #[test]
    fn purge_deprecated_bundled_removes_only_bundled_collisions() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        // Plant one Bundled voice that LOOKS like an old default
        // (id matches DEPRECATED_BUNDLED_IDS) and one user-uploaded
        // voice with a colliding id (defensively — shouldn't happen
        // in practice, but the source check should still protect it).
        let bundled_id = "default-jfk-male";
        let bundled_dir = root.join(bundled_id);
        std::fs::create_dir_all(&bundled_dir).unwrap();
        std::fs::write(bundled_dir.join(AUDIO_FILENAME), &minimal_wav_bytes()).unwrap();
        write_manifest(
            &bundled_dir.join(MANIFEST_FILENAME),
            &VoiceManifest {
                id: bundled_id.into(),
                name: "JFK".into(),
                transcript: "x".into(),
                engine: VoiceEngineKind::Chatterbox,
                language: Some("en".into()),
                source: VoiceSource::Bundled,
                created_at: now_iso8601(),
            },
        )
        .unwrap();

        let kept_id = "default-ljspeech-female-1";
        let kept_dir = root.join(kept_id);
        std::fs::create_dir_all(&kept_dir).unwrap();
        std::fs::write(kept_dir.join(AUDIO_FILENAME), &minimal_wav_bytes()).unwrap();
        write_manifest(
            &kept_dir.join(MANIFEST_FILENAME),
            &VoiceManifest {
                id: kept_id.into(),
                name: "user collision".into(),
                transcript: "x".into(),
                engine: VoiceEngineKind::Chatterbox,
                language: Some("en".into()),
                source: VoiceSource::Uploaded, // <-- not Bundled, must survive
                created_at: now_iso8601(),
            },
        )
        .unwrap();

        let result = purge_deprecated_bundled_voices(root);
        assert_eq!(result.removed, vec![bundled_id.to_string()]);
        assert!(!bundled_dir.exists(), "bundled jfk should be gone");
        assert!(kept_dir.exists(), "user-source collision must survive the sweep");

        // Idempotent: second sweep finds nothing left to do.
        let again = purge_deprecated_bundled_voices(root);
        assert!(again.is_empty());
        assert!(kept_dir.exists());
    }

    /// Smoke test for the bundled-voices seeder. After seeding into
    /// an empty directory, every entry in `BUNDLED_VOICES` should
    /// produce a readable manifest + audio file pair, with the
    /// engine kind and transcript fields routed correctly. This
    /// catches `include_bytes!` build mismatches (file renamed but
    /// const not updated) and the cross-engine reuse invariant
    /// (Chatterbox-tagged voices ship with non-empty transcripts;
    /// MTL/Qwen3-tagged voices may have empty transcripts).
    #[test]
    fn seed_default_voices_produces_readable_manifests() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        seed_default_voices(root);

        let listed = list_voices(root).unwrap();
        assert_eq!(
            listed.len(),
            BUNDLED_VOICES.len(),
            "seed should produce one voice per BUNDLED_VOICES entry; \
             a mismatch means a const drift or write_bundled_voice \
             rolled back silently"
        );

        for bv in BUNDLED_VOICES {
            let m = listed
                .iter()
                .find(|v| v.id == bv.id)
                .unwrap_or_else(|| panic!("missing seeded manifest for {}", bv.id));
            assert_eq!(m.name, bv.name);
            assert_eq!(m.engine, bv.engine, "engine mismatch on {}", bv.id);
            assert_eq!(m.transcript, bv.transcript, "transcript drift on {}", bv.id);
            assert_eq!(
                m.language.as_deref(),
                Some(bv.language),
                "language drift on {}",
                bv.id
            );
            assert!(matches!(m.source, VoiceSource::Bundled));

            // Audio file must exist + be a real WAV. include_bytes!
            // is checked at compile time, but the post-seed file
            // round-trip is what catches the case where the const
            // points at a different filename than what's on disk.
            let audio = audio_path(root, &m.id);
            assert!(audio.exists(), "missing audio for {}", bv.id);
            let bytes = std::fs::read(&audio).unwrap();
            assert!(looks_like_wav(&bytes), "non-WAV audio at {audio:?}");

            // Cross-engine reuse invariant: voices tagged Chatterbox
            // MUST have a non-empty transcript (Turbo's T3 LM
            // requires one); voices tagged MTL/Qwen3 may have
            // either, but if they have one it's used by Turbo too
            // via the compatibility predicate.
            if matches!(bv.engine, VoiceEngineKind::Chatterbox) {
                assert!(
                    !bv.transcript.trim().is_empty(),
                    "Chatterbox-tagged bundled voice {} must have a transcript",
                    bv.id
                );
            }
        }

        // Calling seed again on a populated dir must be a no-op
        // (idempotency).
        seed_default_voices(root);
        let again = list_voices(root).unwrap();
        assert_eq!(
            again.len(),
            BUNDLED_VOICES.len(),
            "second seed call should be a no-op when bundled voices exist"
        );
    }

    /// Defaults coexist with user voices: a user-imported voice
    /// already in the dir does NOT block the bundled set from
    /// appearing. This is the "always show defaults" contract —
    /// the older "seed only on empty" gate would have skipped here.
    #[test]
    fn seed_default_voices_writes_alongside_user_voices() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        let _user = add_voice_from_bytes(
            root,
            "my voice",
            &minimal_wav_bytes(),
            "x",
            VoiceEngineKind::Chatterbox,
            None,
        )
        .unwrap();

        seed_default_voices(root);
        let listed = list_voices(root).unwrap();
        assert_eq!(
            listed.len(),
            BUNDLED_VOICES.len() + 1,
            "user voice must coexist with the full bundled set"
        );
    }

    /// A bundled voice that the user removed (via filesystem or a
    /// future force-delete path) is restored on the next seed
    /// call — the "always show defaults" contract.
    #[test]
    fn seed_default_voices_restores_removed_bundled_entry() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        seed_default_voices(root);
        let bv = &BUNDLED_VOICES[0];
        let dir = voice_dir(root, bv.id);
        assert!(dir.exists());
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(!dir.exists());

        seed_default_voices(root);
        assert!(dir.exists(), "removed bundled voice must come back on next seed");
        let listed = list_voices(root).unwrap();
        assert_eq!(listed.len(), BUNDLED_VOICES.len());
    }
}
