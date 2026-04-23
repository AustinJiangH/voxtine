//! cpal-backed audio I/O — the cross-platform default backend.
//!
//! Implements both [`AudioSource`](super::AudioSource) and
//! [`AudioSink`](super::AudioSink) by binding to whichever native
//! audio API cpal selects per-platform: WASAPI on Windows, ALSA on
//! Linux, CoreAudio on macOS.
//!
//! What this backend does NOT provide:
//!
//! * Hardware echo cancellation (AEC). The mic stream is whatever the
//!   OS exposes — on Windows that's typically already AGC-processed
//!   by the driver; on macOS it's raw. Software AEC against the known
//!   playback signal is a separate concern, tracked under audio
//!   processing rather than the I/O layer.
//! * Noise suppression / AGC beyond what the OS does on its own.
//!
//! For per-platform hardware DSP (notably hardware AEC on macOS),
//! see the `vpio/` sibling backend.

pub mod sink;
pub mod source;

pub use sink::{CpalPlaybackSink, PlaybackHandle};
pub use source::CpalAudioSource;
