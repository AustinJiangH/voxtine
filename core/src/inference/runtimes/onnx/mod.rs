//! Shared ORT runtime helpers — used by every ONNX architecture
//! adapter so per-architecture files stay focused on their actual
//! preprocessing (vocab, mel spectrogram, decode loop) instead of
//! re-implementing the same `Session::builder` dance.
//!
//! Today this is session construction + input validation. When the
//! `cuda` feature wires ORT-CUDA EP, the entry point lives here and
//! every architecture using these helpers gets it for free.

pub mod session;

pub use session::{build_session, session_factory, validate_inputs};
