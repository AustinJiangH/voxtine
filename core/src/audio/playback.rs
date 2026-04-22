//! Audio playback sink (mirror of `driver.rs` on the output side).
//!
//! A CPAL output stream drains an internal ring buffer that TTS — or any
//! other audio producer — pushes into. `CpalPlaybackSink` owns the
//! `cpal::Stream`, which is `!Send` on Windows, so the sink itself stays
//! on one thread. Callers interact via `PlaybackHandle`, a cloneable
//! `Send + Sync` handle that also implements `Flushable` so it can be
//! registered on a `BargeInController` — triggering a barge-in clears the
//! queued audio in one atomic swap.
//!
//! The sink uses the device's default output config (sample rate,
//! channel count, sample format). Requesting a specific rate via
//! `PlaybackConfig` is a hint only — WASAPI shared mode rejects any
//! stream config that doesn't match the device's mix format, so forcing
//! 16 kHz mono on a 48 kHz stereo device always fails. Callers can read
//! `sample_rate()` / `channels()` after construction to learn what the
//! sink is actually running at.

use crate::audio::barge_in::Flushable;
use crate::media::AudioFrame;
use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, Stream, StreamConfig};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

/// Generic audio sink. Plug-point for any egress: speakers via CPAL, a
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

#[derive(Clone)]
pub struct PlaybackHandle {
    buf: Arc<Mutex<VecDeque<f32>>>,
    sample_rate: u32,
    channels: u16,
}

impl PlaybackHandle {
    fn new(sample_rate: u32, channels: u16) -> Self {
        Self {
            buf: Arc::new(Mutex::new(VecDeque::with_capacity(48_000))),
            sample_rate,
            channels: channels.max(1),
        }
    }

    /// Channel count the sink is running at. `push_mono` expands each
    /// mono sample to this many channels.
    pub fn channels(&self) -> u16 {
        self.channels
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Push already-interleaved samples matching the sink's channel
    /// count. Most callers want `push_mono` or `push_frame`.
    pub fn push(&self, samples: &[f32]) {
        if let Ok(mut buf) = self.buf.lock() {
            buf.extend(samples);
        }
    }

    /// Push mono samples, replicating each across the sink's channels.
    pub fn push_mono(&self, samples: &[f32]) {
        if let Ok(mut buf) = self.buf.lock() {
            if self.channels == 1 {
                buf.extend(samples);
            } else {
                for &s in samples {
                    for _ in 0..self.channels {
                        buf.push_back(s);
                    }
                }
            }
        }
    }

    /// Push an `AudioFrame`. Rejects with `Err` when the frame's sample
    /// rate doesn't match the sink — silently mixing rates is the kind
    /// of bug that turns into "the bot speaks in chipmunk voice" later.
    /// Mono frames get expanded to the sink's channel count via
    /// `push_mono`; multi-channel frames must already match.
    pub fn push_frame(&self, frame: &AudioFrame) -> Result<()> {
        if frame.sample_rate != self.sample_rate {
            anyhow::bail!(
                "playback handle is {} Hz but frame is {} Hz; resample before push_frame",
                self.sample_rate,
                frame.sample_rate
            );
        }
        if frame.channels == 1 {
            self.push_mono(&frame.samples);
        } else if frame.channels == self.channels {
            self.push(&frame.samples);
        } else {
            anyhow::bail!(
                "playback handle is {} channels but frame is {}; downmix before push_frame",
                self.channels,
                frame.channels
            );
        }
        Ok(())
    }

    /// Drop everything currently queued for playback.
    pub fn clear(&self) {
        if let Ok(mut buf) = self.buf.lock() {
            buf.clear();
        }
    }

    pub fn pending_samples(&self) -> usize {
        self.buf.lock().map(|b| b.len()).unwrap_or(0)
    }
}

impl Flushable for PlaybackHandle {
    fn flush(&self) {
        self.clear();
    }
}

impl AudioSink for PlaybackHandle {
    fn push_frame(&self, frame: &AudioFrame) -> Result<()> {
        // Inherent method handles the real work — this just exposes it
        // through the trait.
        PlaybackHandle::push_frame(self, frame)
    }
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
    fn channels(&self) -> u16 {
        self.channels
    }
}

pub struct CpalPlaybackSink {
    _device: Device,
    _stream: Stream,
    handle: PlaybackHandle,
    sample_rate: u32,
    channels: u16,
}

impl CpalPlaybackSink {
    /// The `config` argument is a hint. In practice the device's default
    /// output configuration is used so the stream build doesn't fail on
    /// devices (like most Windows WASAPI endpoints) that only accept
    /// their own mix format.
    pub fn new(_config: PlaybackConfig) -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .context("No output audio device available")?;
        log::info!(
            "Using playback device: {}",
            device.name().unwrap_or_default()
        );

        let supported = device
            .default_output_config()
            .context("Failed to get default output config")?;
        log::info!("Default output config: {:?}", supported);

        let sample_rate = supported.sample_rate().0;
        let channels = supported.channels();
        let sample_format = supported.sample_format();

        let stream_config = StreamConfig {
            channels,
            sample_rate: cpal::SampleRate(sample_rate),
            buffer_size: cpal::BufferSize::Default,
        };

        let handle = PlaybackHandle::new(sample_rate, channels);
        let err_fn = |err| log::error!("Playback stream error: {}", err);

        let stream = match sample_format {
            SampleFormat::F32 => {
                let buf = handle.buf.clone();
                device.build_output_stream(
                    &stream_config,
                    move |data: &mut [f32], _| fill_f32(data, &buf),
                    err_fn,
                    None,
                )
            }
            SampleFormat::I16 => {
                let buf = handle.buf.clone();
                device.build_output_stream(
                    &stream_config,
                    move |data: &mut [i16], _| fill_i16(data, &buf),
                    err_fn,
                    None,
                )
            }
            SampleFormat::U16 => {
                let buf = handle.buf.clone();
                device.build_output_stream(
                    &stream_config,
                    move |data: &mut [u16], _| fill_u16(data, &buf),
                    err_fn,
                    None,
                )
            }
            other => anyhow::bail!("Unsupported output sample format: {:?}", other),
        }
        .context("Failed to build output stream")?;

        stream.play()?;
        log::info!(
            "Audio playback started ({} Hz, {} channel(s))",
            sample_rate,
            channels
        );

        Ok(Self {
            _device: device,
            _stream: stream,
            handle,
            sample_rate,
            channels,
        })
    }

    pub fn handle(&self) -> PlaybackHandle {
        self.handle.clone()
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> u16 {
        self.channels
    }
}

fn fill_f32(data: &mut [f32], buf: &Arc<Mutex<VecDeque<f32>>>) {
    if let Ok(mut buf) = buf.lock() {
        for out in data.iter_mut() {
            *out = buf.pop_front().unwrap_or(0.0);
        }
    } else {
        data.fill(0.0);
    }
}

fn fill_i16(data: &mut [i16], buf: &Arc<Mutex<VecDeque<f32>>>) {
    if let Ok(mut buf) = buf.lock() {
        for out in data.iter_mut() {
            let s = buf.pop_front().unwrap_or(0.0).clamp(-1.0, 1.0);
            *out = (s * i16::MAX as f32) as i16;
        }
    } else {
        data.fill(0);
    }
}

fn fill_u16(data: &mut [u16], buf: &Arc<Mutex<VecDeque<f32>>>) {
    if let Ok(mut buf) = buf.lock() {
        for out in data.iter_mut() {
            let s = buf.pop_front().unwrap_or(0.0).clamp(-1.0, 1.0);
            *out = (((s + 1.0) * 0.5) * u16::MAX as f32) as u16;
        }
    } else {
        data.fill(u16::MAX / 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handle_push_clear_and_pending() {
        let h = PlaybackHandle::new(16_000, 1);
        h.push(&[0.1, 0.2, 0.3]);
        assert_eq!(h.pending_samples(), 3);
        h.clear();
        assert_eq!(h.pending_samples(), 0);
    }

    #[test]
    fn push_mono_expands_to_configured_channels() {
        let h = PlaybackHandle::new(16_000, 2);
        h.push_mono(&[0.5, -0.5]);
        assert_eq!(h.pending_samples(), 4);
        let snapshot: Vec<f32> = h.buf.lock().unwrap().iter().copied().collect();
        assert_eq!(snapshot, vec![0.5, 0.5, -0.5, -0.5]);
    }

    #[test]
    fn push_mono_is_passthrough_for_mono_sinks() {
        let h = PlaybackHandle::new(16_000, 1);
        h.push_mono(&[0.1, 0.2, 0.3]);
        assert_eq!(h.pending_samples(), 3);
    }

    #[test]
    fn push_frame_accepts_matching_rate() {
        let h = PlaybackHandle::new(48_000, 2);
        let frame = AudioFrame::new_mono(vec![0.1, -0.1], 48_000);
        h.push_frame(&frame).unwrap();
        assert_eq!(h.pending_samples(), 4); // mono -> stereo expansion
    }

    #[test]
    fn push_frame_rejects_rate_mismatch() {
        let h = PlaybackHandle::new(48_000, 2);
        let frame = AudioFrame::new_mono(vec![0.1, -0.1], 16_000);
        let err = h.push_frame(&frame).unwrap_err();
        assert!(format!("{err}").contains("48000"));
        assert_eq!(h.pending_samples(), 0);
    }

    #[test]
    fn handle_implements_flushable_and_clears_via_barge_in() {
        use crate::audio::barge_in::BargeInController;
        let h = PlaybackHandle::new(16_000, 2);
        h.push(&[0.0; 128]);
        assert_eq!(h.pending_samples(), 128);

        let controller = BargeInController::new();
        controller.register_flushable(Arc::new(h.clone()));
        controller.trigger();

        assert!(controller.is_aborted());
        assert_eq!(h.pending_samples(), 0);
    }
}
