//! Voice Processing I/O (VPIO) — macOS hardware AEC backend.
//!
//! Implements [`AudioSource`](super::AudioSource) +
//! [`AudioSink`](super::AudioSink) on top of `AVAudioEngine` with the
//! input node's `setVoiceProcessingEnabled_` flag set. That engages
//! the same Voice Processing I/O Audio Unit FaceTime, Siri, and Zoom
//! use, delivering hardware AEC + noise suppression + AGC. The bot's
//! output audio is automatically taken as the far-end reference for
//! cancellation, so real barge-in works without headphones and
//! without any software DSP on our side.
//!
//! Build gating: the implementation is compiled only on
//! `cfg(all(target_os = "macos", feature = "vpio"))`. Building this
//! feature on Windows / Linux compiles to a no-op (this module
//! re-exports nothing) so feature flags can be set globally without
//! per-target plumbing.
//!
//! Reference implementation: the sibling Python project's
//! `voixful::audio::vpio` (see `src/voixful/audio/vpio.py`). Notable
//! constraints mirrored here:
//!
//! * Tap callback runs on a CoreAudio real-time thread — copy samples
//!   to an mpsc::Sender via `try_send`, no inference calls, no locks.
//! * Enable VPIO on the input node BEFORE querying the format —
//!   enabling changes the natural format.
//! * VPIO ducks all other system audio while engaged. The
//!   implementation explicitly disables VPIO on Drop to release the
//!   duck.
//! * Adaptive filter takes ~1–3 s to converge; callers that gate
//!   barge-in on confidence may want to suppress the first second of
//!   detections.
//!
//! Architectural note: voixtin's engine builders expose
//! `vpio_defaults()` (mac-only) alongside `cpal_defaults()`. The
//! `auto_audio_io()` convenience picks VPIO automatically on macOS
//! when the `vpio` feature is on, falling back to cpal otherwise.

#[cfg(all(target_os = "macos", feature = "vpio"))]
mod imp;

#[cfg(all(target_os = "macos", feature = "vpio"))]
pub use imp::{VpioAudioIo, VpioAudioSource, VpioPlaybackHandle};
