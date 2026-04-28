//! Model-agnostic runtime wrappers reused across architectures.
//!
//! A runtime owns the per-call lifecycle of an inference engine
//! (session creation, EP/device config, tensor I/O) but knows
//! nothing about the model architecture loaded into it. Today:
//!
//! * [`llama_cpp`] — `arch-llama-cpp`. Loader + runtime in one;
//!   eats any GGUF without per-architecture code.
//!
//! Future siblings (`onnx`, `mlx`) will live here when ORT session
//! boilerplate is extracted out of the per-architecture files and
//! when the MLX backend lands.

#[cfg(feature = "arch-llama-cpp")]
pub mod llama_cpp;
