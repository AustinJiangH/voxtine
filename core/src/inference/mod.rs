//! Inference backends — STT, TTS, LLM, and the high-level Brain.
//!
//! Each capability has its own subdirectory with a `provider.rs`
//! defining the trait + shared types and one file per concrete
//! backend. The `mod.rs` for each capability re-exports the trait
//! types so callers can write `crate::inference::llm::LlmProvider`
//! without caring whether the implementation lives in `llm/provider.rs`
//! or `llm/llama_cpp.rs`.
//!
//! Adding a new backend: drop a file in the appropriate subdir,
//! gate it behind a Cargo feature, register it in the subdir's
//! `mod.rs`. No changes here required.

pub mod brain;
pub mod denoise;
pub mod llm;
pub mod ort_ep;
pub mod stt;
pub mod tts;
