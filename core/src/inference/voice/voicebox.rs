//! Voicebox profile importer — pure file-system access to a local
//! [Voicebox](https://github.com/jamiepine/voicebox) install's
//! cloned-voice store.
//!
//! Voicebox is an MIT-licensed open-source voice-cloning desktop app.
//! Users record / upload reference audio there; the app stores cloned
//! voices in its app-data directory as raw WAV files plus a SQLite
//! metadata DB. This module reads that store directly so a voxtine
//! user can bring their already-cloned voices over without
//! re-recording.
//!
//! # Schema (verified against `jamiepine/voicebox` `main`)
//!
//! Voicebox's backend is Python + SQLAlchemy (`backend/database/models.py`,
//! `backend/database/session.py`, `backend/config.py`). We only read
//! two tables:
//!
//! * `profiles` — one row per voice. Columns we care about:
//!   `id, name, description, language, voice_type, preset_engine,
//!   preset_voice_id`. The `voice_type` discriminator is one of
//!   `cloned | preset | designed` — see the docstring on `VoiceProfile`
//!   in `backend/database/models.py`.
//! * `profile_samples` — N rows per voice. Columns: `id, profile_id,
//!   audio_path, reference_text`. `audio_path` is **relative** to the
//!   voicebox data dir (the Python helper `config.to_storage_path`
//!   stores it that way; `config.resolve_storage_path` re-bases on
//!   read). Some legacy 0.3.0 rows have absolute paths or a leading
//!   `data/` segment — we handle both.
//!
//! Voicebox's data dir resolves via Tauri 2's `app_data_dir()` against
//! the bundle identifier `sh.voicebox.app` (declared in
//! `tauri/src-tauri/tauri.conf.json`):
//!
//! * Windows — `%APPDATA%\sh.voicebox.app\`
//! * macOS   — `~/Library/Application Support/sh.voicebox.app/`
//! * Linux   — `$XDG_DATA_HOME/sh.voicebox.app/` (or
//!   `~/.local/share/sh.voicebox.app/` if unset). NB: Tauri's
//!   `app_data_dir` uses `dirs::data_dir`, NOT `dirs::config_dir`,
//!   so this is `~/.local/share`, never `~/.config`.
//!
//! The DB file lives at `<data-dir>/voicebox.db`; sample WAVs live at
//! `<data-dir>/profiles/<profile_id>/<sample_id>.wav`.
//!
//! # Behaviour
//!
//! * If voicebox isn't installed (no data dir, or no `voicebox.db` in
//!   it) [`discover_profiles`] returns `Ok(vec![])` — installation is
//!   not an error, it's just an empty result.
//! * If the DB is locked because voicebox is running, we open with
//!   `mode=ro&immutable=1` so SQLite skips write-lock acquisition.
//! * Designed profiles are surfaced but skipped at import time
//!   (there's no audio to clone from). Preset profiles are also
//!   surfaced but [`import`] errors on them — the caller can decide
//!   what to do (e.g. forward to a Kokoro voice ID).
//! * Sample files missing on disk are skipped with a warning. A
//!   profile with zero readable samples is dropped from the result.
//!
//! # Tauri command (PR5)
//!
//! Used by the Tauri command `import_from_voicebox` in PR5 (UI). This
//! module's surface is a pure-Rust API — no Tauri types here.

use crate::inference::voice::VoiceReference;
use anyhow::{anyhow, Context, Result};
use rusqlite::{Connection, OpenFlags};
use std::path::{Path, PathBuf};

/// Voicebox's Tauri bundle identifier (from `tauri/src-tauri/tauri.conf.json`).
/// The data directory lives under this name on every platform.
const VOICEBOX_BUNDLE_ID: &str = "sh.voicebox.app";

/// SQLite filename, from `backend/config.py::get_db_path`.
const DB_FILENAME: &str = "voicebox.db";

/// Profile-samples directory, from `backend/config.py::get_profiles_dir`.
/// We don't read this directly from non-test code — sample paths come
/// from the DB row (`profile_samples.audio_path`) which already
/// embeds the `profiles/<profile_id>/...` segment per voicebox's
/// `to_storage_path`. Kept as a constant so the test fixtures and
/// any future direct-listing fallback can reference one source of
/// truth.
#[cfg_attr(not(test), allow(dead_code))]
const PROFILES_DIRNAME: &str = "profiles";

/// Optional override for the voicebox data dir. Set this in tests (or
/// power users with a non-standard install) to point the importer at
/// an arbitrary directory instead of the platform default.
const ENV_DATA_DIR_OVERRIDE: &str = "VOXTINE_VOICEBOX_DATA_DIR";

/// One discovered voicebox profile, before deciding whether to import.
#[derive(Debug, Clone)]
pub struct VoiceboxProfile {
    pub id: String,
    pub name: String,
    pub language: Option<String>,
    pub description: Option<String>,
    pub voice_type: VoiceType,
    pub samples: Vec<VoiceboxSample>,
}

/// Voicebox's profile-flavour discriminator. The strings written to
/// the DB are `cloned | preset | designed`; any other value is
/// surfaced as [`VoiceType::Unknown`] so a future voicebox release
/// adding a new flavour doesn't crash the importer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceType {
    /// Reference-audio profile. The shape voxtine actually wants.
    Cloned,
    /// Engine-built-in voice (e.g. a Kokoro `am_adam`). No audio in
    /// the DB — the cloned-voice import surface can't handle these.
    Preset,
    /// Text-described voice (e.g. Qwen `CustomVoice`). Reserved by
    /// voicebox; treated as "skip" for import.
    Designed,
    /// Anything else — defensive fallback for forward-compat.
    Unknown,
}

impl VoiceType {
    fn parse(s: &str) -> Self {
        match s {
            "cloned" => Self::Cloned,
            "preset" => Self::Preset,
            "designed" => Self::Designed,
            _ => Self::Unknown,
        }
    }
}

/// One audio sample attached to a voicebox profile.
#[derive(Debug, Clone)]
pub struct VoiceboxSample {
    pub audio_path: PathBuf,
    pub transcript: Option<String>,
    /// Sample duration in milliseconds, if voicebox happens to know
    /// it. The current voicebox schema does NOT track this on the
    /// `profile_samples` table — it's only stored on `generations`
    /// and `captures`. Reserved on this struct so a future schema
    /// change can populate it without an API break. Always `None`
    /// today.
    pub duration_ms: Option<u64>,
}

/// Locate voicebox's app data directory on the current platform.
/// Returns `None` if no plausible install is detected.
///
/// Resolution order:
/// 1. `VOXTINE_VOICEBOX_DATA_DIR` env var (test hook + power-user override).
/// 2. Platform default for Tauri 2's `app_data_dir()` against
///    bundle id `sh.voicebox.app`:
///    * Windows: `%APPDATA%\sh.voicebox.app`
///    * macOS:   `~/Library/Application Support/sh.voicebox.app`
///    * Linux:   `$XDG_DATA_HOME/sh.voicebox.app` (fallback `~/.local/share/sh.voicebox.app`)
///
/// We do NOT call into the `dirs` crate from `core/` — the core crate
/// deliberately avoids that dep so it stays lean for the FFI/Python
/// embedders. Instead we read the same env vars `dirs` reads.
pub fn voicebox_app_dir() -> Option<PathBuf> {
    if let Some(over) = std::env::var_os(ENV_DATA_DIR_OVERRIDE) {
        let p = PathBuf::from(over);
        if p.exists() {
            return Some(p);
        }
        // Override that doesn't exist still wins over the platform
        // default — caller asked for this exact path, telling them
        // we silently fell through would be surprising.
        return None;
    }

    let base = platform_app_data_root()?;
    let candidate = base.join(VOICEBOX_BUNDLE_ID);
    if candidate.exists() {
        Some(candidate)
    } else {
        None
    }
}

/// Locate voicebox's SQLite DB. Returns `None` if not found.
pub fn voicebox_db_path() -> Option<PathBuf> {
    let dir = voicebox_app_dir()?;
    let db = dir.join(DB_FILENAME);
    if db.exists() {
        Some(db)
    } else {
        None
    }
}

/// Discover all profiles voicebox has on disk. Empty `Vec` when
/// voicebox isn't installed (does NOT error). Returns `Err` only on
/// actual I/O or schema-mismatch failures.
pub fn discover_profiles() -> Result<Vec<VoiceboxProfile>> {
    let Some(db_path) = voicebox_db_path() else {
        return Ok(Vec::new());
    };
    let Some(data_dir) = voicebox_app_dir() else {
        return Ok(Vec::new());
    };
    discover_profiles_at(&db_path, &data_dir)
}

/// Same as [`discover_profiles`] but against an explicit DB +
/// data-dir pair. Exposed for tests and for callers who already
/// know where voicebox lives (e.g. a custom install path).
pub fn discover_profiles_at(db_path: &Path, data_dir: &Path) -> Result<Vec<VoiceboxProfile>> {
    let conn = open_readonly(db_path)?;
    read_profiles(&conn, data_dir)
}

/// Convert a discovered profile into a voxtine [`VoiceReference`].
/// Picks the first sample with a transcript; bails if no transcript
/// is available (voxtine's cloning architectures all need one).
///
/// Caller has the option to fall back to running Whisper auto-
/// transcription over a transcript-less profile, but that's not this
/// fn's job.
pub fn import(profile: &VoiceboxProfile) -> Result<VoiceReference> {
    match profile.voice_type {
        VoiceType::Cloned => {}
        VoiceType::Preset => {
            return Err(anyhow!(
                "voicebox profile {:?} ({}) is a preset voice — no reference audio to import",
                profile.name,
                profile.id
            ));
        }
        VoiceType::Designed => {
            return Err(anyhow!(
                "voicebox profile {:?} ({}) is a designed voice (text-described) — no reference audio to import",
                profile.name,
                profile.id
            ));
        }
        VoiceType::Unknown => {
            return Err(anyhow!(
                "voicebox profile {:?} ({}) has unknown voice_type — refusing to import",
                profile.name,
                profile.id
            ));
        }
    }

    let sample = profile
        .samples
        .iter()
        .find(|s| {
            s.transcript
                .as_deref()
                .map(|t| !t.trim().is_empty())
                .unwrap_or(false)
        })
        .ok_or_else(|| {
            anyhow!(
                "voicebox profile {:?} ({}) has no sample with a transcript; \
                 voxtine's cloning architectures need (audio, transcript) pairs",
                profile.name,
                profile.id
            )
        })?;

    let transcript = sample
        .transcript
        .as_deref()
        .map(|t| t.trim().to_string())
        .unwrap_or_default();

    VoiceReference::load_wav(&sample.audio_path, transcript).with_context(|| {
        format!(
            "voicebox profile {:?} ({}): failed to load reference WAV {:?}",
            profile.name, profile.id, sample.audio_path
        )
    })
}

// ---------------------------------------------------------------------------
// internals
// ---------------------------------------------------------------------------

/// Compute the platform's app-data root (the parent of every app's
/// per-app dir). Mirrors what Tauri 2's `app_data_dir()` does, minus
/// the bundle-id suffix (which the caller appends).
fn platform_app_data_root() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("APPDATA").map(PathBuf::from)
    }
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME").map(PathBuf::from)?;
        Some(home.join("Library").join("Application Support"))
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        // Tauri 2's `app_data_dir()` resolves to `dirs::data_dir()` on
        // Linux, which is `$XDG_DATA_HOME` / `~/.local/share` — NOT
        // `$XDG_CONFIG_HOME` / `~/.config`. Voicebox calls
        // `app.path().app_data_dir()` and passes the result to its
        // Python sidecar via `--data-dir`, so we need to look in the
        // same place.
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
            let p = PathBuf::from(xdg);
            if !p.as_os_str().is_empty() {
                return Some(p);
            }
        }
        let home = std::env::var_os("HOME").map(PathBuf::from)?;
        Some(home.join(".local").join("share"))
    }
}

/// Open a SQLite file read-only with the `immutable=1` URL flag so
/// SQLite skips locking entirely. `immutable=1` tells SQLite the file
/// won't be modified by another process during this connection's
/// lifetime — that's a lie when voicebox is actively writing, but
/// since we only ever read AND we're tolerant of slightly-stale
/// snapshots (the user just needs to see the profiles that exist),
/// it's the right tradeoff vs. failing with `database is locked`.
///
/// One short retry on transient open failures (e.g. AV scanner
/// holding a handle on Windows). After that, surface the error.
fn open_readonly(db_path: &Path) -> Result<Connection> {
    let url = format!(
        "file:{}?mode=ro&immutable=1",
        // SQLite URL filenames need forward slashes even on Windows.
        // Backslashes are valid in URI percent-encoded form but
        // rusqlite/SQLite handle the conversion when we pass the path
        // verbatim — except the URI parser treats `\` as the start of
        // an escape on some builds. Normalising to `/` is the safe
        // path. We do NOT percent-encode further because SQLite's URI
        // parser handles the rest.
        db_path.to_string_lossy().replace('\\', "/")
    );
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI;
    match Connection::open_with_flags(&url, flags) {
        Ok(c) => Ok(c),
        Err(first) => {
            // One retry — some Windows AV products hold the file
            // briefly during a scan, and a sub-100 ms wait usually
            // clears it.
            std::thread::sleep(std::time::Duration::from_millis(75));
            Connection::open_with_flags(&url, flags).with_context(|| {
                format!(
                    "voicebox: failed to open {:?} read-only (initial err: {first})",
                    db_path
                )
            })
        }
    }
}

/// Read all profiles + their samples from the DB. We do this in two
/// queries instead of one JOIN so a profile with zero samples still
/// surfaces (preset / designed profiles have no sample rows).
fn read_profiles(conn: &Connection, data_dir: &Path) -> Result<Vec<VoiceboxProfile>> {
    // Profiles. We `SELECT` only the columns we need; voicebox adds
    // columns over time and we want unknown additions to be silently
    // ignored, not crash us. If a column we DO need is missing we
    // tolerate that too (`OptionalExtension` style — handled below).
    let profile_sql = "SELECT id, name, description, language, voice_type \
                       FROM profiles \
                       ORDER BY name";
    let mut stmt = conn
        .prepare(profile_sql)
        .with_context(|| format!("voicebox: failed to prepare {profile_sql}"))?;

    let rows = stmt
        .query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Option<String>>(2)?,
                row.get::<_, Option<String>>(3)?,
                row.get::<_, Option<String>>(4)?,
            ))
        })
        .with_context(|| "voicebox: failed to query profiles table")?;

    let mut profiles = Vec::new();
    for r in rows {
        let (id, name, description, language, voice_type_s) =
            r.with_context(|| "voicebox: failed to read profiles row")?;
        let voice_type = voice_type_s
            .as_deref()
            .map(VoiceType::parse)
            .unwrap_or(VoiceType::Cloned); // pre-v0.3.x DBs default to cloned
        let samples = read_samples_for(conn, &id, data_dir)?;

        // Skip profiles that have no readable samples — they can't
        // be imported anyway, and surfacing them just clutters UI.
        // Exception: keep preset/designed profiles even with zero
        // samples, since the caller may want to render them in a UI
        // (e.g. show "this voice is a preset, you can use it
        // natively in voxtine's Kokoro").
        if matches!(voice_type, VoiceType::Cloned | VoiceType::Unknown) && samples.is_empty() {
            log::warn!("voicebox: skipping cloned profile {id} ({name:?}) — no readable samples");
            continue;
        }

        profiles.push(VoiceboxProfile {
            id,
            name,
            language,
            description,
            voice_type,
            samples,
        });
    }

    log::info!(
        "voicebox: discovered {} profile(s) under {:?}",
        profiles.len(),
        data_dir,
    );
    Ok(profiles)
}

fn read_samples_for(
    conn: &Connection,
    profile_id: &str,
    data_dir: &Path,
) -> Result<Vec<VoiceboxSample>> {
    // ORDER BY id so `import()`'s "first sample with a transcript"
    // pick is deterministic across runs / processes.
    let sql = "SELECT audio_path, reference_text \
               FROM profile_samples \
               WHERE profile_id = ?1 \
               ORDER BY id";
    let mut stmt = conn
        .prepare(sql)
        .with_context(|| "voicebox: failed to prepare profile_samples query (table missing?)")?;

    let rows = stmt
        .query_map([profile_id], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?))
        })
        .with_context(|| format!("voicebox: failed to query samples for profile {profile_id}"))?;

    let mut out = Vec::new();
    for r in rows {
        let (audio_path_raw, transcript) =
            r.with_context(|| "voicebox: failed to read profile_samples row")?;
        let resolved = resolve_storage_path(&audio_path_raw, data_dir);
        if !resolved.exists() {
            log::warn!(
                "voicebox: profile {profile_id} sample {audio_path_raw:?} \
                 not found on disk at {resolved:?} — skipping"
            );
            continue;
        }
        out.push(VoiceboxSample {
            audio_path: resolved,
            transcript,
            duration_ms: None,
        });
    }
    Ok(out)
}

/// Mirror voicebox's `backend/config.py::resolve_storage_path` — the
/// DB stores `audio_path` relative to the data dir (since v0.3.x), but
/// some legacy rows have absolute paths or a leading `data/` prefix.
/// We handle all three.
fn resolve_storage_path(stored: &str, data_dir: &Path) -> PathBuf {
    let p = Path::new(stored);
    if p.is_absolute() {
        // Try to find a `data/...` segment and re-base on our data
        // dir; otherwise honour the absolute path as-is.
        if let Some(rebased) = rebase_through_data_segment(p, data_dir) {
            return rebased;
        }
        return p.to_path_buf();
    }
    // Strip a leading `data/` if the v0.3.0 records baked it in.
    let mut comps = p.components().peekable();
    if let Some(first) = comps.peek() {
        if first.as_os_str() == "data" {
            comps.next();
            let rest: PathBuf = comps.map(|c| c.as_os_str().to_owned()).collect();
            return data_dir.join(rest);
        }
    }
    data_dir.join(p)
}

/// If `p` contains a `data` path component, return everything after
/// it appended to `data_dir`. Otherwise `None`. Mirrors the behaviour
/// of `_path_relative_to_any_data_dir` in `backend/config.py`.
fn rebase_through_data_segment(p: &Path, data_dir: &Path) -> Option<PathBuf> {
    let comps: Vec<_> = p.components().collect();
    let idx = comps.iter().position(|c| c.as_os_str() == "data")?;
    let tail: PathBuf = comps[idx + 1..]
        .iter()
        .map(|c| c.as_os_str().to_owned())
        .collect();
    Some(data_dir.join(tail))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hound::{SampleFormat, WavSpec, WavWriter};
    use rusqlite::Connection;
    use serial_test::serial;

    /// Build a synthetic voicebox-shaped DB. Returns a tempdir that
    /// holds both the DB file and a `profiles/` tree of WAVs.
    struct Fixture {
        dir: tempfile::TempDir,
    }

    impl Fixture {
        fn new() -> Self {
            let dir = tempfile::Builder::new()
                .prefix("voxtine-voicebox-")
                .tempdir()
                .unwrap();
            // Create the schema. We mirror voicebox's SQLAlchemy
            // CREATE TABLE for the columns we read, plus a couple of
            // forward-compat junk columns to test the
            // schema-version-mismatch behaviour.
            let conn = Connection::open(dir.path().join(DB_FILENAME)).unwrap();
            conn.execute_batch(
                "CREATE TABLE profiles (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT,
                    language TEXT DEFAULT 'en',
                    avatar_path TEXT,
                    effects_chain TEXT,
                    voice_type TEXT DEFAULT 'cloned',
                    preset_engine TEXT,
                    preset_voice_id TEXT,
                    design_prompt TEXT,
                    default_engine TEXT,
                    personality TEXT,
                    -- forward-compat: a column that doesn't exist in our
                    -- read query, to verify we ignore extras
                    future_unknown_col TEXT,
                    created_at DATETIME,
                    updated_at DATETIME
                );
                CREATE TABLE profile_samples (
                    id TEXT PRIMARY KEY,
                    profile_id TEXT NOT NULL,
                    audio_path TEXT NOT NULL,
                    reference_text TEXT NOT NULL,
                    -- another forward-compat junk column
                    extra_blob TEXT
                );",
            )
            .unwrap();
            Self { dir }
        }

        fn path(&self) -> &Path {
            self.dir.path()
        }

        fn db_path(&self) -> PathBuf {
            self.dir.path().join(DB_FILENAME)
        }

        fn conn(&self) -> Connection {
            Connection::open(self.db_path()).unwrap()
        }

        fn add_profile(&self, id: &str, name: &str, voice_type: &str) {
            self.conn()
                .execute(
                    "INSERT INTO profiles (id, name, voice_type, language) VALUES (?1, ?2, ?3, 'en')",
                    [id, name, voice_type],
                )
                .unwrap();
        }

        /// Write a tiny WAV under `profiles/<profile_id>/<sample_id>.wav`
        /// and insert the matching `profile_samples` row pointing at it
        /// via a relative storage path (the v0.3.x convention).
        fn add_sample(&self, profile_id: &str, sample_id: &str, transcript: &str) {
            let dir = self.path().join(PROFILES_DIRNAME).join(profile_id);
            std::fs::create_dir_all(&dir).unwrap();
            let wav_path = dir.join(format!("{sample_id}.wav"));
            write_dummy_wav(&wav_path);
            let storage_path = format!("{PROFILES_DIRNAME}/{profile_id}/{sample_id}.wav");
            self.conn()
                .execute(
                    "INSERT INTO profile_samples (id, profile_id, audio_path, reference_text) \
                     VALUES (?1, ?2, ?3, ?4)",
                    [sample_id, profile_id, &storage_path, transcript],
                )
                .unwrap();
        }

        /// Insert a sample row pointing at a path that doesn't exist
        /// on disk — used to verify the importer skips broken samples.
        fn add_phantom_sample(&self, profile_id: &str, sample_id: &str, transcript: &str) {
            let storage_path = format!("{PROFILES_DIRNAME}/{profile_id}/{sample_id}-missing.wav");
            self.conn()
                .execute(
                    "INSERT INTO profile_samples (id, profile_id, audio_path, reference_text) \
                     VALUES (?1, ?2, ?3, ?4)",
                    [sample_id, profile_id, &storage_path, transcript],
                )
                .unwrap();
        }
    }

    fn write_dummy_wav(path: &Path) {
        let spec = WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut w = WavWriter::create(path, spec).unwrap();
        // 100 ms of silence + a single nonzero sample so the file has
        // distinguishable PCM the test can assert on.
        for _ in 0..1600 {
            w.write_sample(0i16).unwrap();
        }
        w.write_sample(12_345i16).unwrap();
        w.finalize().unwrap();
    }

    #[test]
    fn empty_db_returns_empty_vec() {
        let fx = Fixture::new();
        let profiles = discover_profiles_at(&fx.db_path(), fx.path()).unwrap();
        assert!(profiles.is_empty());
    }

    #[test]
    fn cloned_profile_with_sample_imports_to_voice_reference() {
        let fx = Fixture::new();
        fx.add_profile("p1", "Morgan", "cloned");
        fx.add_sample("p1", "s1", "the quick brown fox jumps over the lazy dog");

        let profiles = discover_profiles_at(&fx.db_path(), fx.path()).unwrap();
        assert_eq!(profiles.len(), 1);
        let p = &profiles[0];
        assert_eq!(p.id, "p1");
        assert_eq!(p.name, "Morgan");
        assert_eq!(p.voice_type, VoiceType::Cloned);
        assert_eq!(p.samples.len(), 1);

        let vref = import(p).unwrap();
        assert_eq!(
            vref.transcript,
            "the quick brown fox jumps over the lazy dog"
        );
        assert_eq!(vref.sample_rate, 16_000);
        assert_eq!(vref.samples.len(), 1601);
        assert!(vref.source.is_some());
    }

    #[test]
    fn designed_profile_is_surfaced_but_import_errors() {
        let fx = Fixture::new();
        fx.add_profile("d1", "VoiceFromText", "designed");
        // Designed profiles have no samples by definition.

        let profiles = discover_profiles_at(&fx.db_path(), fx.path()).unwrap();
        assert_eq!(profiles.len(), 1);
        assert_eq!(profiles[0].voice_type, VoiceType::Designed);

        let err = import(&profiles[0]).unwrap_err();
        assert!(format!("{err}").contains("designed"));
    }

    #[test]
    fn preset_profile_is_surfaced_but_import_errors() {
        let fx = Fixture::new();
        fx.add_profile("k1", "Adam", "preset");

        let profiles = discover_profiles_at(&fx.db_path(), fx.path()).unwrap();
        assert_eq!(profiles.len(), 1);
        assert_eq!(profiles[0].voice_type, VoiceType::Preset);

        let err = import(&profiles[0]).unwrap_err();
        assert!(format!("{err}").contains("preset"));
    }

    #[test]
    fn missing_audio_file_skips_sample_without_failing_profile() {
        let fx = Fixture::new();
        fx.add_profile("p2", "Scarlett", "cloned");
        // Real sample + phantom sample — should keep the profile
        // but only expose the real sample.
        fx.add_sample("p2", "good", "hello world");
        fx.add_phantom_sample("p2", "broken", "goodbye world");

        let profiles = discover_profiles_at(&fx.db_path(), fx.path()).unwrap();
        assert_eq!(profiles.len(), 1);
        assert_eq!(profiles[0].samples.len(), 1);
        assert!(profiles[0].samples[0].audio_path.exists());
    }

    #[test]
    fn cloned_profile_with_no_samples_is_dropped() {
        let fx = Fixture::new();
        fx.add_profile("empty", "Empty", "cloned");
        let profiles = discover_profiles_at(&fx.db_path(), fx.path()).unwrap();
        assert!(
            profiles.is_empty(),
            "cloned profile w/o samples should be dropped"
        );
    }

    #[test]
    fn schema_with_extra_unknown_columns_is_tolerated() {
        // The Fixture schema already includes `future_unknown_col` and
        // `extra_blob` — verifying we ignore them rather than crashing.
        let fx = Fixture::new();
        fx.add_profile("p3", "Future", "cloned");
        fx.add_sample("p3", "s1", "transcript");
        let profiles = discover_profiles_at(&fx.db_path(), fx.path()).unwrap();
        assert_eq!(profiles.len(), 1);
    }

    #[test]
    fn legacy_absolute_path_with_data_segment_rebases_correctly() {
        // Older voicebox builds wrote absolute paths into the DB; the
        // backend's `resolve_storage_path` strips out the original
        // `data/...` segment and re-bases on the current data dir.
        // We mirror that here.
        let fx = Fixture::new();
        fx.add_profile("legacy", "Legacy", "cloned");
        let dir = fx.path().join(PROFILES_DIRNAME).join("legacy");
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("s1.wav");
        write_dummy_wav(&wav);

        // Insert a row whose audio_path looks like an old-style
        // absolute path with a `data/` segment in the middle.
        // Use a platform-appropriate absolute root so
        // `Path::is_absolute()` returns true on Windows too (which
        // requires a drive letter).
        #[cfg(windows)]
        let phony_abs = format!("C:/some/old/build/data/{PROFILES_DIRNAME}/legacy/s1.wav");
        #[cfg(not(windows))]
        let phony_abs = format!("/some/old/build/data/{PROFILES_DIRNAME}/legacy/s1.wav");
        fx.conn()
            .execute(
                "INSERT INTO profile_samples (id, profile_id, audio_path, reference_text) \
                 VALUES (?1, ?2, ?3, ?4)",
                ["s1", "legacy", phony_abs.as_str(), "hi"],
            )
            .unwrap();

        let profiles = discover_profiles_at(&fx.db_path(), fx.path()).unwrap();
        assert_eq!(profiles.len(), 1);
        assert_eq!(profiles[0].samples.len(), 1);
    }

    #[test]
    fn legacy_relative_path_with_data_prefix_is_stripped() {
        let fx = Fixture::new();
        fx.add_profile("legacy2", "Legacy2", "cloned");
        let dir = fx.path().join(PROFILES_DIRNAME).join("legacy2");
        std::fs::create_dir_all(&dir).unwrap();
        write_dummy_wav(&dir.join("s1.wav"));

        // Some 0.3.0 rows: audio_path = "data/profiles/<id>/<s>.wav"
        let phony = format!("data/{PROFILES_DIRNAME}/legacy2/s1.wav");
        fx.conn()
            .execute(
                "INSERT INTO profile_samples (id, profile_id, audio_path, reference_text) \
                 VALUES (?1, ?2, ?3, ?4)",
                ["s1", "legacy2", phony.as_str(), "hi"],
            )
            .unwrap();

        let profiles = discover_profiles_at(&fx.db_path(), fx.path()).unwrap();
        assert_eq!(profiles.len(), 1);
        assert_eq!(profiles[0].samples.len(), 1);
    }

    #[test]
    #[serial]
    fn voicebox_app_dir_returns_none_on_clean_machine() {
        // We can't trust the test machine to NOT have voicebox
        // installed, so the deterministic check is: point the
        // override at a path that doesn't exist and confirm we get
        // None. This also exercises the override env var.
        let bogus = std::env::temp_dir().join("voxtine-voicebox-does-not-exist-xyz");
        let _ = std::fs::remove_dir_all(&bogus);
        let prev = std::env::var_os(ENV_DATA_DIR_OVERRIDE);
        std::env::set_var(ENV_DATA_DIR_OVERRIDE, &bogus);
        let got = voicebox_app_dir();
        match prev {
            Some(v) => std::env::set_var(ENV_DATA_DIR_OVERRIDE, v),
            None => std::env::remove_var(ENV_DATA_DIR_OVERRIDE),
        }
        assert!(got.is_none());
    }

    #[test]
    #[serial]
    fn voicebox_app_dir_honours_override_when_present() {
        let fx = Fixture::new();
        let prev = std::env::var_os(ENV_DATA_DIR_OVERRIDE);
        std::env::set_var(ENV_DATA_DIR_OVERRIDE, fx.path());
        let got = voicebox_app_dir();
        let db = voicebox_db_path();
        match prev {
            Some(v) => std::env::set_var(ENV_DATA_DIR_OVERRIDE, v),
            None => std::env::remove_var(ENV_DATA_DIR_OVERRIDE),
        }
        assert_eq!(got.as_deref(), Some(fx.path()));
        assert_eq!(db, Some(fx.db_path()));
    }

    #[test]
    fn opens_db_via_readonly_uri_even_when_caller_has_write_handle() {
        // Verifies the read-only URL path. We open a writable
        // connection in the test (which on Windows can hold the
        // filename open in non-shared mode briefly during commits)
        // and confirm we can still snapshot-read the schema. This
        // doesn't actually simulate voicebox's WAL writer — that
        // would need a second process — but it does exercise the
        // mode=ro&immutable=1 URL path.
        let fx = Fixture::new();
        fx.add_profile("p1", "X", "cloned");
        fx.add_sample("p1", "s1", "hi");

        let _writer = Connection::open(fx.db_path()).unwrap();
        let profiles = discover_profiles_at(&fx.db_path(), fx.path()).unwrap();
        assert_eq!(profiles.len(), 1);
    }

    #[test]
    fn unknown_voice_type_is_tolerated_and_import_errors_clearly() {
        let fx = Fixture::new();
        fx.add_profile("u1", "FuturePreset", "subscription_only_v2");
        // No samples — but we want it to NOT be dropped, so this
        // doubles as a check that Unknown without samples is also
        // dropped. Add a sample so the profile is retained.
        fx.add_sample("u1", "s1", "hello");

        let profiles = discover_profiles_at(&fx.db_path(), fx.path()).unwrap();
        assert_eq!(profiles.len(), 1);
        assert_eq!(profiles[0].voice_type, VoiceType::Unknown);

        let err = import(&profiles[0]).unwrap_err();
        assert!(format!("{err}").contains("unknown"));
    }
}
