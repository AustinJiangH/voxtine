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
//! * [`mlx`] — `llm-mlx`. Apple Silicon LLM runtime. Today a scaffold;
//!   real mlx-rs wiring is the work tracked in
//!   `2026-04-30 MLX LLM Backend Implementation.md`.
//!
//! Cross-cutting LLM helpers (Hermes/Qwen-style prompt rendering, KV-
//! cache prefix matching, the `<tool_call>` streaming parser) live
//! in [`llm_common`]. Compiled when any real LLM runtime is on so a
//! second runtime doesn't have to re-implement them.

#[cfg(feature = "arch-llama-cpp")]
pub mod llama_cpp;

#[cfg(any(
    feature = "arch-kokoro",
    feature = "arch-piper",
    feature = "arch-whisper-onnx"
))]
pub mod onnx;

#[cfg(any(feature = "arch-llama-cpp", feature = "llm-mlx"))]
pub mod llm_common;

#[cfg(feature = "llm-mlx")]
pub mod mlx;
