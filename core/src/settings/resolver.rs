//! Model-path resolution.
//!
//! Every real backend (Whisper, Silero, llama.cpp, MLX, Piper,
//! Kokoro, …) needs to open a file on disk. This module centralises
//! the "where is the file" decision so backends don't each reinvent
//! search paths and users have one mental model for "where does
//! voxtine look for models."
//!
//! Search order (first hit wins):
//!   1. Absolute path passed verbatim.
//!   2. Directories listed in `VOXTINE_MODEL_PATH` (`;` separated on
//!      Windows, `:` on Unix).
//!   3. `./models/` relative to CWD (legacy / dev-tree fallback).
//!   4. Platform cache dir — see [`platform_cache_dir`]. This is the
//!      *default* install location for downloaded models:
//!      * Linux:   `~/.cache/voxtine/models/`
//!      * macOS:   `~/Library/Caches/voxtine/models/`
//!      * Windows: `%LOCALAPPDATA%\voxtine\Cache\models\`
//!   5. Any paths the caller added via `with_path`.
//!
//! V1 only resolves existing files. Downloading-on-first-run (via
//! `hf-hub` or similar) is a separate concern tracked in the roadmap.

use anyhow::Result;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct ModelResolver {
    search_paths: Vec<PathBuf>,
}

impl ModelResolver {
    /// Construct with the default search order (env var + ./models +
    /// platform cache dir).
    pub fn new() -> Self {
        let mut paths: Vec<PathBuf> = Vec::new();

        if let Ok(env_paths) = std::env::var("VOXTINE_MODEL_PATH") {
            #[cfg(windows)]
            let separator = ';';
            #[cfg(not(windows))]
            let separator = ':';
            for p in env_paths.split(separator) {
                if !p.is_empty() {
                    paths.push(PathBuf::from(p));
                }
            }
        }

        paths.push(PathBuf::from("./models"));

        if let Some(cache) = platform_cache_dir() {
            paths.push(cache);
        }

        Self {
            search_paths: paths,
        }
    }

    /// An empty resolver — only resolves absolute paths and paths
    /// added via `with_path`. Useful for tests that want deterministic
    /// behaviour without environment leakage.
    pub fn empty() -> Self {
        Self {
            search_paths: Vec::new(),
        }
    }

    /// Add a search path at the end of the list (lowest priority).
    pub fn with_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.search_paths.push(path.into());
        self
    }

    /// Insert a search path at the front (highest priority).
    pub fn with_priority_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.search_paths.insert(0, path.into());
        self
    }

    /// Search for a model file or directory by name.
    pub fn resolve(&self, name: &str) -> Result<PathBuf> {
        let candidate = Path::new(name);
        if candidate.is_absolute() {
            if candidate.exists() {
                return Ok(candidate.to_path_buf());
            }
            anyhow::bail!("model not found at absolute path: {}", candidate.display());
        }

        for base in &self.search_paths {
            let full = base.join(candidate);
            if full.exists() {
                return Ok(full);
            }
        }

        anyhow::bail!(
            "model {:?} not found in any of {} search path(s): {:?}",
            name,
            self.search_paths.len(),
            self.search_paths
        );
    }

    /// Get the effective search paths (for diagnostics).
    pub fn search_paths(&self) -> &[PathBuf] {
        &self.search_paths
    }
}

impl Default for ModelResolver {
    fn default() -> Self {
        Self::new()
    }
}

/// The platform-conventional location for cached model files.
///
/// * Linux:   `~/.cache/voxtine/models/` (XDG basedir convention)
/// * macOS:   `~/Library/Caches/voxtine/models/` (Apple convention)
/// * Windows: `%LOCALAPPDATA%\voxtine\Cache\models\`
///
/// Returns `None` only if the relevant env var (`HOME` /
/// `LOCALAPPDATA`) is unset — vanishingly rare on a normal
/// desktop install. The path is *not* created here; callers that
/// want an existing directory should `fs::create_dir_all` it.
pub fn platform_cache_dir() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Caches/voxtine/models"))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/voxtine/models"))
    }
    #[cfg(windows)]
    {
        std::env::var_os("LOCALAPPDATA").map(|base| {
            PathBuf::from(base)
                .join("voxtine")
                .join("Cache")
                .join("models")
        })
    }
    #[cfg(not(any(unix, windows)))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn tempdir() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("voxtine-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn absolute_path_is_returned_as_is_when_exists() {
        let dir = tempdir();
        let file = dir.join("model.bin");
        fs::write(&file, b"x").unwrap();

        let r = ModelResolver::empty();
        let resolved = r.resolve(file.to_str().unwrap()).unwrap();
        assert_eq!(resolved, file);
    }

    #[test]
    fn absolute_path_errors_when_missing() {
        // Construct a platform-absolute path that definitely doesn't
        // exist. `/nonexistent/…` isn't absolute on Windows (no drive
        // letter), so build a path under the temp dir.
        let bogus = tempdir().join("nonexistent").join("model.bin");
        assert!(
            bogus.is_absolute(),
            "test invariant: {bogus:?} must be absolute"
        );
        let r = ModelResolver::empty();
        let err = r.resolve(bogus.to_str().unwrap()).unwrap_err();
        assert!(format!("{err}").contains("absolute path"));
    }

    #[test]
    fn finds_relative_name_in_search_path() {
        let dir = tempdir();
        let file_name = "discovery.bin";
        let file = dir.join(file_name);
        fs::write(&file, b"x").unwrap();

        let r = ModelResolver::empty().with_path(&dir);
        let resolved = r.resolve(file_name).unwrap();
        assert_eq!(resolved, file);
    }

    #[test]
    fn priority_path_wins() {
        let low = tempdir();
        let high = tempdir();
        let name = "priority.bin";
        fs::write(low.join(name), b"low").unwrap();
        fs::write(high.join(name), b"high").unwrap();

        let r = ModelResolver::empty()
            .with_path(&low)
            .with_priority_path(&high);
        let resolved = r.resolve(name).unwrap();
        assert_eq!(resolved, high.join(name));
    }

    #[test]
    fn errors_when_missing_everywhere() {
        let r = ModelResolver::empty().with_path(tempdir());
        let err = r.resolve("missing.bin").unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("not found"), "got: {msg}");
    }
}
