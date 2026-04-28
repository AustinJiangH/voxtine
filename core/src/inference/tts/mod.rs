//! TTS provider trait + concrete backends.
//!
//! * `provider.rs` — the `TtsProvider` trait, the streaming-callback
//!   pattern, and the `SineToneTts` / `ChunkedSineTts` test fakes.
//! * `kokoro.rs`   — `tts-kokoro`. ONNX VITS-family English voice.
//! * `piper.rs`    — `tts-piper`. ONNX Piper voices
//!   (`phoneme_type:"text"` only — espeak-phonemized voices are a
//!   follow-up).
//!
//! ## Per-target accelerated paths (planned)
//!
//! When real CUDA / MLX backends land they go in their own
//! sub-directories — `cuda/` and `mlx/` siblings to the modules
//! above — gated on the matching cargo feature. The cross-vendor
//! ORT-EP abstraction was tried and dropped; see the cleanup PR
//! for context.

mod provider;

pub use provider::*;

#[cfg(feature = "tts-kokoro")]
pub mod kokoro;

#[cfg(feature = "tts-piper")]
pub mod piper;
