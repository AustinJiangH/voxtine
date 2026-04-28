//! Whisper STT architecture — runtime-agnostic.
//!
//! Two runtime variants are shipped today:
//!
//! * [`runtime_onnx`] — `arch-whisper-onnx` (default). ORT-backed
//!   Whisper. No ggml; composes cleanly with `arch-llama-cpp`.
//! * [`runtime_cpp`] — `arch-whisper-cpp` (opt-in). whisper.cpp via
//!   `whisper-rs`. Statically links ggml, so it cannot coexist with
//!   `arch-llama-cpp` in the same binary.
//!
//! Shared Whisper-specific code (mel spectrogram, tokeniser, decode
//! loop) is currently duplicated across the two runtime files; the
//! plan is to factor it out into this module once the ORT/whisper.cpp
//! split stabilises.

#[cfg(feature = "arch-whisper-cpp")]
pub mod runtime_cpp;

#[cfg(feature = "arch-whisper-onnx")]
pub mod runtime_onnx;
