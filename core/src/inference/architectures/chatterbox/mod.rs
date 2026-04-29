//! Chatterbox-family TTS backends.
//!
//! This parent module hosts two sibling engines under the same roof:
//!
//! * [`turbo`] — gated behind `arch-chatterbox`. The original
//!   English-only Chatterbox-Turbo voice-cloning TTS via the four-
//!   ONNX-file split (`embed_tokens` / `speech_encoder` /
//!   `language_model` / `conditional_decoder`). For backwards compat
//!   the contents of `turbo` are re-exported at the parent level so
//!   downstream code can keep doing
//!   `inference::architectures::chatterbox::ChatterboxTts`.
//!
//! * The multilingual sibling lives in a *separate* parent module
//!   [`super::chatterbox_mtl`] (gated behind `arch-chatterbox-mtl`)
//!   because its wire format differs in 8+ ways — different ONNX
//!   layout (`onnx/` subfolder), 30 LM layers (vs Turbo's 24), four-
//!   output speech encoder, language-tag tokenizer, and so on. We
//!   chose two parent modules over one umbrella because the
//!   architectures are sufficiently different that a single trait
//!   would mean either lots of `match` statements or lots of `dyn`
//!   indirection — both of which we wanted to avoid. Shared pure-Rust
//!   helpers live in [`common`] so neither engine has to re-state
//!   `punc_norm` / repetition-penalty / sentence-split semantics.
//!
//! # Why Chatterbox at all
//!
//! Chatterbox-Turbo was the first MIT-licensed cloning TTS that
//! worked reasonably on CPU. We get speaker-conditioning ("clone a
//! voice from a 10-second WAV") without a hundred-MB NeuCodec
//! checkpoint or the espeak-ng native dep. The Multilingual variant
//! extends that to 23 languages while keeping the same CPU-friendly
//! profile — same toolchain, same `ort` runtime, same
//! `voice-reference` capability.
//!
//! # Model layout (Turbo)
//!
//! `model_dir` for the Turbo engine must point at a directory
//! containing:
//!
//! ```text
//! embed_tokens.onnx          (+ embed_tokens.onnx_data)
//! speech_encoder.onnx        (+ ...)
//! language_model.onnx        (+ ...)
//! conditional_decoder.onnx   (+ ...)
//! tokenizer.json
//! ```
//!
//! All five precision variants (`fp32`, `fp16`, `q4`, `q4f16`,
//! `quantized`) ship from `ResembleAI/chatterbox-turbo-ONNX`; we
//! accept any of them transparently. The Multilingual layout is
//! similar but ONNX files live in an `onnx/` subfolder — see
//! [`super::chatterbox_mtl`] for the full delta.

#![cfg(any(feature = "arch-chatterbox", feature = "arch-chatterbox-mtl"))]

pub(crate) mod common;

#[cfg(feature = "arch-chatterbox")]
pub mod turbo;

// Re-export Turbo's surface at the parent level so existing call
// sites — `crate::inference::architectures::chatterbox::ChatterboxTts`,
// `…::ChatterboxConfig`, the `DEFAULT_*` constants, etc. — keep
// compiling. New code preferring an explicit Turbo path can use
// `…::chatterbox::turbo::*` directly.
#[cfg(feature = "arch-chatterbox")]
pub use turbo::*;
