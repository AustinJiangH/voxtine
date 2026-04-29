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
//! * [`chatterbox_mtl`] — `arch-chatterbox-mtl`. Resemble AI
//!   Chatterbox **Multilingual** voice-cloning TTS — the 23-language
//!   sibling of Turbo. Same four-file split *shape* but the wire
//!   format differs in 8+ ways (ONNX in `onnx/` subfolder, 30 LM
//!   layers, 4-output speech encoder, language-tag tokenizer, etc.),
//!   so it lives in a separate parent module rather than under
//!   `chatterbox`. Pure-Rust helpers (text-prep, repetition penalty,
//!   sentence-split) are shared via `chatterbox::common`.
//! * [`qwen3_tts`]  — `arch-qwen3-tts`. Apache-2.0 multilingual cloning
//!   TTS via the nine-ONNX-file `pltobing/Qwen3-TTS-Streaming-ONNX`
//!   bundle (talker / local-talker / codec-decoder split + speaker
//!   encoder + text/codec embedding projections).
//!
//! Adding a new architecture: drop a file or sub-module here, gate it
//! behind an `arch-*` Cargo feature, and register it below.

// The `chatterbox` parent module also hosts the shared `common.rs`
// helpers used by the multilingual sibling, so it gates on either
// feature being on. The Turbo engine itself remains
// `arch-chatterbox`-only inside the module.
#[cfg(any(feature = "arch-chatterbox", feature = "arch-chatterbox-mtl"))]
pub mod chatterbox;

#[cfg(feature = "arch-chatterbox-mtl")]
pub mod chatterbox_mtl;

#[cfg(feature = "arch-kokoro")]
pub mod kokoro;

#[cfg(feature = "arch-piper")]
pub mod piper;

#[cfg(feature = "arch-qwen3-tts")]
pub mod qwen3_tts;

#[cfg(any(feature = "arch-whisper-onnx", feature = "arch-whisper-cpp"))]
pub mod whisper;
