//! Curated catalog of downloadable model assets the engine knows
//! about — single source of truth for "what models can voxtine run,
//! and where do their files come from."
//!
//! The data lives in `core/model_catalog.toml` (sibling to
//! `Cargo.toml`) and is embedded into the binary via `include_str!`.
//! Add or change entries by editing that TOML file; nothing in Rust
//! needs to change for new entries. Each entry describes one
//! downloadable file:
//!
//! ```toml
//! [[asset]]
//! id    = "qwen3_4b_gguf"
//! label = "Qwen3 4B Instruct GGUF"
//! path  = "llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
//! url   = "https://huggingface.co/.../resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
//! kind  = "llm"
//! ```
//!
//! ## Why this lives in `voxtine-core`
//!
//! Any consumer of the engine — the Tauri desktop app, a CLI demo,
//! integration tests, a future web frontend — needs to know which
//! models the engine can load and where their files come from. The
//! catalog is engine knowledge, not app knowledge: the Tauri app is
//! merely the most-fully-featured downloader-and-UI combination, but
//! a CLI script that runs `cargo run --example bench` should be able
//! to call `voxtine_core::catalog::assets()` and discover the same
//! list.
//!
//! ## Lifecycle
//!
//! Parsed lazily on first call to [`assets`] and cached in a
//! `OnceLock` for the rest of the process. The returned slice has
//! `'static` lifetime so callers can hold borrows freely.

use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// One downloadable file. Owned-`String` fields rather than
/// `&'static str` because the data comes from runtime TOML parsing
/// rather than const literals; the slice this lives in is cached
/// for the process lifetime so iteration borrows still feel
/// `'static` to callers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelAsset {
    /// Stable short identifier. Referenced from the app's
    /// `STT_CHOICES` / `LLM_CHOICES` / `TTS_CHOICES` bundle
    /// definitions and from `required_asset_ids`. Renaming is a
    /// breaking change.
    pub id: String,
    /// Human-readable label shown in the UI.
    pub label: String,
    /// Path relative to the models cache root (e.g.
    /// `"llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"`). The downloader
    /// places the fetched file at `<root>/<path>`. A `.zip`
    /// extension triggers post-download unpack into the matching
    /// directory (used for whisper.cpp's `.mlmodelc.zip` ANE
    /// bundles).
    pub path: String,
    /// Direct file URL. HuggingFace `/resolve/main/...` URLs
    /// stream the real bytes (no LFS pointer dance).
    pub url: String,
    /// Best-guess capability/category — drives icon + section
    /// routing in the UI's cached-models picker. Keep in sync with
    /// the matching enum in the Tauri layer.
    pub kind: ModelKind,
}

/// Capability category. Matches the Tauri-side `ModelKind` enum
/// shape so the catalog can be deserialised once and the value
/// passed through. Serialises as snake_case strings in TOML
/// (`llm`, `stt_whisper`, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Llm,
    SttWhisper,
    TtsKokoro,
    TtsPiper,
    TtsChatterbox,
    Vad,
    Other,
}

#[derive(Debug, Deserialize)]
struct CatalogFile {
    #[serde(rename = "asset")]
    assets: Vec<ModelAsset>,
}

/// Embedded copy of the catalog. `include_str!` bakes the bytes
/// into the binary at build time so a stale on-disk catalog can't
/// ship against newer code.
const CATALOG_TOML: &str = include_str!("../model_catalog.toml");

/// All known model assets. Parsed once on first call; subsequent
/// calls return the same cached slice. A parse failure means the
/// embedded TOML is malformed, which is a build-time bug — we
/// panic loudly rather than carry a dummy empty list that would
/// silently break model downloads.
pub fn assets() -> &'static [ModelAsset] {
    static CATALOG: OnceLock<Vec<ModelAsset>> = OnceLock::new();
    CATALOG
        .get_or_init(|| {
            let parsed: CatalogFile = toml::from_str(CATALOG_TOML)
                .expect("model_catalog.toml: parse failed (build-time bug)");
            parsed.assets
        })
        .as_slice()
}

/// Look up an asset by id. `None` if not found.
pub fn find(id: &str) -> Option<&'static ModelAsset> {
    assets().iter().find(|a| a.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_parses_and_is_non_empty() {
        let a = assets();
        assert!(!a.is_empty(), "embedded catalog should not be empty");
    }

    #[test]
    fn ids_are_unique() {
        // Duplicate ids would break the bundle → asset lookup.
        // Catch it at test-time, not in production.
        let mut seen = std::collections::HashSet::new();
        for a in assets() {
            assert!(seen.insert(&a.id), "duplicate asset id: {}", a.id);
        }
    }

    #[test]
    fn find_returns_existing_and_missing() {
        let any = assets()
            .first()
            .expect("catalog should have at least one entry");
        assert!(find(&any.id).is_some());
        assert!(find("definitely-not-a-real-id-xyz").is_none());
    }
}
