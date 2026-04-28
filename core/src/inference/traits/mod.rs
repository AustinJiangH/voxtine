//! Runtime-agnostic provider contracts the engine consumes.
//!
//! Each capability defines a trait plus the shared value/config types
//! used at the engine boundary. Concrete implementations live under
//! [`super::runtimes`] (universal-loader runtimes, e.g. llama.cpp) or
//! [`super::architectures`] (per-architecture adapters, e.g. Kokoro,
//! Piper, Whisper).
//!
//! These modules are always compiled — gating them behind feature
//! flags would force every call site to add matching `#[cfg]`s.
//! Concrete backends are gated; the traits themselves stay stable.

pub mod llm;
pub mod stt;
pub mod tts;

pub use llm::*;
pub use stt::*;
pub use tts::*;
