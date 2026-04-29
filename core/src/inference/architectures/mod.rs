//! Per-architecture adapters.
//!
//! Each architecture file/sub-module implements one of the provider
//! traits in [`super::traits`] by composing a runtime from
//! [`super::runtimes`] with architecture-specific preprocessing
//! (phoneme vocab, G2P, mel spectrogram, tokeniser, decode loop).
//!
//! Today:
//!
//! * [`kokoro`]     — `arch-kokoro`. ONNX VITS-family English voice TTS.
//! * [`piper`]      — `arch-piper`. ONNX Piper voices TTS.
//! * [`whisper`]    — `arch-whisper-onnx` / `arch-whisper-cpp`. Whisper
//!   STT with two runtime variants (ORT and whisper.cpp).
//! * [`chatterbox`] — `arch-chatterbox`. Resemble AI Chatterbox-Turbo
//!   voice-cloning TTS via four-ONNX-file split (embed/speech-encoder/
//!   autoregressive LM/decoder).
//! * [`qwen3_tts`]  — `arch-qwen3-tts`. Apache-2.0 multilingual cloning
//!   TTS via the nine-ONNX-file `pltobing/Qwen3-TTS-Streaming-ONNX`
//!   bundle (talker / local-talker / codec-decoder split + speaker
//!   encoder + text/codec embedding projections).
//!
//! Adding a new architecture: drop a file or sub-module here, gate it
//! behind an `arch-*` Cargo feature, and register it below.

#[cfg(feature = "arch-chatterbox")]
pub mod chatterbox;

#[cfg(feature = "arch-kokoro")]
pub mod kokoro;

#[cfg(feature = "arch-piper")]
pub mod piper;

#[cfg(feature = "arch-qwen3-tts")]
pub mod qwen3_tts;

#[cfg(any(feature = "arch-whisper-onnx", feature = "arch-whisper-cpp"))]
pub mod whisper;
