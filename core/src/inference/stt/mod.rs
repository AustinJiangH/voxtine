//! STT provider trait, async worker, and concrete backends.
//!
//! * `provider.rs` — the runtime-agnostic `SttProvider` trait, the
//!   `Transcript` value type, the `SttConfig` shared by backends.
//! * `worker.rs` — the `SttCommand` / `SttResult` async worker that
//!   wraps any `SttProvider` and runs inference on the blocking pool.
//! * `whisper_onnx.rs` — `stt-whisper-onnx`. ORT-backed Whisper.
//! * `whisper_cpp.rs` — `stt-whisper-cpp`. whisper.cpp backend
//!   (incompatible with `llm-llama-cpp` due to ggml link collision).
//!
//! The worker is exposed as `inference::stt::worker` so existing
//! call sites that did `use crate::inference::stt_worker::{...}`
//! become `use crate::inference::stt::worker::{...}`.

mod provider;

pub use provider::*;

pub mod worker;

#[cfg(feature = "stt-whisper-cpp")]
pub mod whisper_cpp;

#[cfg(feature = "stt-whisper-onnx")]
pub mod whisper_onnx;
