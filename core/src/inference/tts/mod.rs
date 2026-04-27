//! TTS provider trait + concrete backends.
//!
//! * `provider.rs` — the `TtsProvider` trait, the streaming-callback
//!   pattern, and the `SineToneTts` / `ChunkedSineTts` test fakes.
//! * `kokoro.rs`     — `tts-kokoro`. ONNX VITS-family English voice.
//! * `kokoro_mlx.rs` — `tts-kokoro-mlx`. macOS-only MLX-backed
//!   Kokoro. Stub today — see the module's doc-comment for the
//!   contributor entry-point.
//! * `piper.rs`      — `tts-piper`. ONNX Piper voices
//!   (`phoneme_type:"text"` only — espeak-phonemized voices are a
//!   follow-up).

mod provider;

pub use provider::*;

#[cfg(feature = "tts-kokoro")]
pub mod kokoro;

/// Stub MLX-backed Kokoro for macOS native acceleration. Gated on the
/// `tts-kokoro-mlx` feature AND `target_os = "macos"` so cross-compiles
/// that happen to flip the feature flag still build — they just don't
/// expose the variant. Stub today; see `kokoro_mlx.rs` for the
/// contributor entry-point.
#[cfg(all(feature = "tts-kokoro-mlx", target_os = "macos"))]
pub mod kokoro_mlx;

#[cfg(feature = "tts-piper")]
pub mod piper;
