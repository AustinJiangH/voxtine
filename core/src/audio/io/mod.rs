//! Platform-abstracted audio I/O — the unified protocol layer.
//!
//! Two traits define the contract any audio backend must implement:
//!
//! * [`AudioSource`] — anything that produces `AudioFrame`s (a mic via
//!   cpal, a WebSocket stream, a WAV file, a test generator).
//! * [`AudioSink`] — anything that consumes them (speakers via cpal,
//!   a WebSocket write end, a capture buffer for tests).
//!
//! Backends live in subdirectories below this one and are gated by
//! Cargo features or `target_os` cfg as appropriate. The current set:
//!
//! * `cpal/` — cross-platform capture + playback via cpal/WASAPI/
//!   ALSA/CoreAudio. The Windows + Linux default. Works on macOS too
//!   but without echo cancellation, so cpal there only makes sense as
//!   a fallback when the `vpio` feature is off.
//! * `vpio/` — macOS Voice Processing I/O backend. Provides hardware
//!   AEC + noise suppression + AGC by routing both capture and
//!   playback through a single AVAudioEngine with the input node's
//!   `setVoiceProcessingEnabled` flag set. Compiled only on
//!   `cfg(all(target_os = "macos", feature = "vpio"))`. Engine
//!   builders' `auto_audio_io()` selects this automatically when
//!   available.
//!
//! New backends slot in here without touching the engine: implement
//! the two traits, add a module under `io/`, re-export the source +
//! sink types in `audio/mod.rs`. The engine builder accepts
//! `Box<dyn AudioSource>` + `Arc<dyn AudioSink>`, so any backend
//! plugs in at the `EngineBuilder::with_source` / `with_sink` boundary.

use crate::audio::core::barge_in::Flushable;
use crate::media::AudioFrame;
use anyhow::Result;
use tokio::sync::mpsc;

// cpal is a hard dep today (cross-platform: WASAPI on Windows, ALSA
// on Linux, CoreAudio on macOS without echo cancellation). When we
// add hardware-AEC backends per platform (vpio on macOS, raw WASAPI
// + WebRTC AEC on Windows) the engine will pick at runtime; cpal
// remains the universal fallback.
pub mod cpal;
pub mod vpio;

// ---------------------------------------------------------------------
// Traits
// ---------------------------------------------------------------------

/// Anything that produces `AudioFrame`s and can be started / stopped.
///
/// `AudioSource` is not `Send`-bounded at the trait level because some
/// concrete implementations (notably cpal's `Stream` on Windows) are
/// `!Send`. The engine holds sources on one thread.
pub trait AudioSource: 'static {
    /// Begin producing frames. The source takes ownership of the
    /// sender; frames are `try_send`'d until `stop()` is called, the
    /// receiver is dropped, or the source naturally ends.
    fn start(&mut self, tx: mpsc::Sender<AudioFrame>) -> Result<()>;
    fn stop(&mut self) -> Result<()>;
    fn is_capturing(&self) -> bool;
    /// Native sample rate the source produces at.
    fn sample_rate(&self) -> u32;
}

/// Generic audio sink. Plug-point for any egress: speakers via cpal, a
/// Twilio WebSocket write end, a WAV file, a test-only capture buffer.
///
/// Must be cheaply shareable (`Send + Sync`) because the engine hands
/// the same sink to multiple tasks — the event consumer (which pushes
/// synthesised audio) and the `BargeInController` (which flushes on
/// interruption).
pub trait AudioSink: Flushable + Send + Sync + 'static {
    fn push_frame(&self, frame: &AudioFrame) -> Result<()>;
    fn sample_rate(&self) -> u32;
    fn channels(&self) -> u16;
}

// ---------------------------------------------------------------------
// Shared configs
// ---------------------------------------------------------------------

/// Capture-side hint config. The actual format is determined by the
/// backend (cpal honours the device's default; future backends may
/// honour this more strictly).
#[derive(Debug, Clone)]
pub struct AudioDriverConfig {
    pub sample_rate: u32,
    pub channels: u16,
    pub buffer_size: usize,
    /// Linear gain applied to every captured sample before it leaves
    /// the source. `1.0` is unity (default). Useful when the OS-level
    /// mic level is already maxed but the device still delivers
    /// quiet PCM (common on Surface laptops, far-field arrays, USB
    /// conference mics with built-in AGC). Values above ~6.0 risk
    /// clipping; the source clamps to `[-1.0, 1.0]` after gain.
    pub gain: f32,
}

impl Default for AudioDriverConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            channels: 1,
            buffer_size: 1024,
            gain: 1.0,
        }
    }
}

/// Playback-side hint config. Same caveat as [`AudioDriverConfig`] —
/// cpal/WASAPI in shared mode will reject any config that doesn't
/// match the device's mix format, so backends typically fall back to
/// the device default and report the actual rate via `sample_rate()`.
#[derive(Debug, Clone)]
pub struct PlaybackConfig {
    pub sample_rate: u32,
    pub channels: u16,
}

impl Default for PlaybackConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            channels: 1,
        }
    }
}
