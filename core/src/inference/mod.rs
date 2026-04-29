//! Inference layer — STT, TTS, LLM, and the high-level Brain.
//!
//! Organised in three layers:
//!
//! * [`traits`] — the runtime-agnostic provider contracts the engine
//!   consumes (`TtsProvider`, `SttProvider`, `LlmProvider`) plus the
//!   shared value/config types (`Transcript`, `SttConfig`, `TtsConfig`,
//!   message/event/sampling types). Always compiled.
//! * [`runtimes`] — model-agnostic runtime wrappers reused across
//!   architectures. Today: `llama_cpp` (handles any GGUF) and `onnx`
//!   (shared ORT session helpers used by every ONNX architecture).
//!   Future: `mlx`.
//! * [`architectures`] — per-architecture adapters that compose a
//!   runtime with architecture-specific preprocessing (vocab, G2P,
//!   mel spectrogram, etc.) and implement one of the provider traits.
//!   Today: `kokoro`, `piper`, `whisper`, `chatterbox` (English
//!   voice-cloning), `chatterbox_mtl` (23-language voice-cloning),
//!   `qwen3_tts` (10-language voice-cloning, hierarchical Talker
//!   + Local Talker + streaming codec decoder).
//!
//! Plus [`workers`] for the long-running async wrappers (currently
//! the STT worker that runs any `SttProvider` on the blocking pool),
//! [`brain`] for the high-level orchestrator, [`denoise`] for the
//! audio-denoise pipeline, and [`voice`] (gated behind the
//! `voice-reference` feature) for the generic
//! `(reference_audio, transcript)` type that voice-cloning
//! architectures share — plus the Voicebox profile importer.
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
