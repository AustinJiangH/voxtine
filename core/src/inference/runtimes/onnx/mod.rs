//! Shared ORT runtime helpers — used by every ONNX architecture
//! adapter so per-architecture files stay focused on their actual
//! preprocessing (vocab, mel spectrogram, decode loop) instead of
//! re-implementing the same `Session::builder` dance.
//!
//! Today this is session construction + input validation. When the
//! `cuda` feature wires ORT-CUDA EP, the entry point lives here and
//! every architecture using these helpers gets it for free.

pub mod session;
pub mod tensor;

pub use session::{build_session, session_factory, validate_inputs};
#[cfg(target_os = "macos")]
pub(crate) use session::{build_session_with_coreml, CoreMlOptions};
pub use tensor::empty_or_filled_f32;
// `session_factory_with_coreml` is reserved for future
// multi-architecture CoreML support — kept on the public(crate)
// surface but referenced via its full path when needed so we don't
// trigger unused-import warnings before a second caller lands.
