//! Long-running async wrappers around the inference providers.
//!
//! Currently:
//!
//! * [`stt`] — `SttCommand` / `SttResult` async worker that wraps
//!   any [`SttProvider`](super::traits::SttProvider) and runs
//!   inference on the blocking pool.

pub mod stt;
