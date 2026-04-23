//! LLM provider trait + concrete backends.
//!
//! `provider.rs` holds the runtime-agnostic trait, message/event/sampling
//! types, and the in-process mock implementations used by tests. Each
//! real runtime gets its own file gated behind a Cargo feature:
//!
//! * `llama_cpp.rs` — `llm-llama-cpp`. CPU/GGUF via llama-cpp-2.
//!
//! Future backends slot in here without disturbing the public API:
//!
//! * `mlx.rs` — Apple-Silicon-only path through MLX, planned alongside
//!   the macOS port. Will share the same `LlmProvider` trait.
//!
//! All trait + type names are re-exported at the `inference::llm`
//! level so call sites like `crate::inference::llm::LlmProvider`
//! continue to work after the file lives in a sub-module.

mod provider;

pub use provider::*;

#[cfg(feature = "llm-llama-cpp")]
pub mod llama_cpp;
