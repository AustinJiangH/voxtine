//! Model-agnostic runtime wrappers reused across architectures.
//!
//! A runtime owns the per-call lifecycle of an inference engine
//! (session creation, EP/device config, tensor I/O) but knows
//! nothing about the model architecture loaded into it. Today:
//!
//! * [`llama_cpp`] — `arch-llama-cpp`. Loader + runtime in one;
//!   eats any GGUF without per-architecture code.
//! * [`onnx`] — shared ORT session helpers used by every ONNX
//!   architecture (Kokoro, Piper, Whisper-ONNX). Always compiled
//!   when any of those features is on; `ort` is in the dep tree
//!   unconditionally for Silero VAD anyway.
//!
//! Future sibling `mlx` will live here when the MLX backend lands.

#[cfg(feature = "arch-llama-cpp")]
pub mod llama_cpp;

#[cfg(any(
    feature = "arch-kokoro",
    feature = "arch-piper",
    feature = "arch-whisper-onnx"
))]
pub mod onnx;
