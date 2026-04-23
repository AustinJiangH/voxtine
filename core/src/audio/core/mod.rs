//! Platform-independent audio building blocks.
//!
//! Everything here is pure DSP / data-structure code with no
//! dependency on cpal, AVFoundation, WASAPI, or any audio backend:
//!
//! * [`buffer`] — `AudioBuffer` (typed PCM container) + `RingBuffer`
//!   used by the playback sink and various tests.
//! * [`resampler`] — Polyphase FIR resampler with Slaney anti-alias
//!   filter; bridges sample-rate mismatches between TTS output and
//!   the playback sink.
//! * [`processor`] — `AudioProcessor` (gain + mix utilities).
//! * [`barge_in`] — `BargeInController` + `Flushable` trait used to
//!   wire VAD-detected speech-onset to sink flushes.
//!
//! Backends in `audio/io/` and engines in `audio/vad/` consume these
//! pieces but never the other way around — kept here so future
//! platforms can pick and choose without dragging an audio-driver
//! dep into pure DSP code.

pub mod barge_in;
pub mod buffer;
pub mod processor;
pub mod resampler;
