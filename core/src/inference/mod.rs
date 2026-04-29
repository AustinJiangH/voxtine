//! Inference layer — STT, TTS, LLM, and the high-level Brain.
//!
//! Organised in three layers:
//!
//! * [`traits`] — the runtime-agnostic provider contracts the engine
//!   consumes (`TtsProvider`, `SttProvider`, `LlmProvider`) plus the
//!   shared value/config types (`Transcript`, `SttConfig`, `TtsConfig`,
//!   message/event/sampling types). Always compiled.
//! * [`runtimes`] — model-agnostic runtime wrappers reused across
//!   architectures. Today: `llama_cpp` (handles any GGUF). Future:
//!   `onnx` (extracted ORT session boilerplate), `mlx`.
//! * [`architectures`] — per-architecture adapters that compose a
//!   runtime with architecture-specific preprocessing (vocab, G2P,
//!   mel spectrogram, etc.) and implement one of the provider traits.
//!   Today: `kokoro`, `piper`, `whisper`.
//!
//! Plus [`workers`] for the long-running async wrappers (currently
//! the STT worker that runs any `SttProvider` on the blocking pool),
//! [`brain`] for the high-level orchestrator, and [`denoise`] for the
//! audio-denoise pipeline.
//!
//! Adding a new architecture: drop a file in `architectures/`, gate it
//! behind an `arch-*` Cargo feature, register it in
//! `architectures/mod.rs`. No changes here required.

pub mod architectures;
pub mod brain;
pub mod denoise;
pub mod runtimes;
pub mod traits;
#[cfg(feature = "voice-reference")]
pub mod voice;
pub mod workers;
