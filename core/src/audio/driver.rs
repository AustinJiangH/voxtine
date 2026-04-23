//! CPAL-backed audio capture and the generic `AudioSource` trait.
//!
//! `AudioSource` is the plug-point for any audio ingress: a microphone
//! via CPAL, a WebSocket stream from Twilio's `ConversationRelay`, a WAV
//! file replayed for tests, a synthetic generator. Implementations push
//! `AudioFrame`s into an mpsc sender that the engine owns.

use crate::media::AudioFrame;
use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, Stream, StreamConfig, SupportedStreamConfig};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

/// Anything that produces `AudioFrame`s and can be started / stopped.
///
/// `AudioSource` is not `Send`-bounded at the trait level because some
/// concrete implementations (notably CPAL's `Stream` on Windows) are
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

pub struct CpalAudioSource {
    device: Device,
    supported: SupportedStreamConfig,
    stream: Option<Stream>,
    is_capturing: Arc<AtomicBool>,
    frame_tx: Option<mpsc::Sender<AudioFrame>>,
    /// Linear capture gain (see [`AudioDriverConfig::gain`]).
    gain: f32,
}

impl CpalAudioSource {
    /// `config.sample_rate` / `channels` / `buffer_size` are hints —
    /// the device's default input configuration is used. Callers read
    /// `sample_rate()` for the actual capture rate. `config.gain` IS
    /// honoured (see [`AudioDriverConfig::gain`]).
    ///
    /// Device selection defers to cpal's default, which is typically
    /// the OS's chosen input. On Windows this picks up whichever
    /// endpoint Windows considers "default" — often a driver-managed
    /// one with built-in DSP (AEC, AGC, noise suppression). That DSP
    /// will duck the mic during simultaneous playback, which kills
    /// barge-in. See [`new_with_name`] to pick a specific device.
    pub fn new(config: AudioDriverConfig) -> Result<Self> {
        Self::new_with_name(config, None)
    }

    /// Like [`new`] but pick a device whose name contains
    /// `name_substring` (case-insensitive). Falls back to the default
    /// device if no match is found (with a warning). Useful for
    /// overriding Windows's default pick when its DSP is interfering
    /// with barge-in.
    pub fn new_with_name(
        config: AudioDriverConfig,
        name_substring: Option<&str>,
    ) -> Result<Self> {
        let host = cpal::default_host();

        // Enumerate every input device up front so the log shows what
        // the user could have picked. Makes diagnosing "wrong default
        // endpoint" issues a one-run affair.
        let available = Self::enumerate_inputs(&host);
        log::info!("Available input devices ({}):", available.len());
        for (idx, (name, cfg)) in available.iter().enumerate() {
            log::info!(
                "  [{idx}] {name} — default {} Hz, {} ch, {:?}",
                cfg.sample_rate().0,
                cfg.channels(),
                cfg.sample_format()
            );
        }

        let device = match name_substring {
            Some(wanted) => {
                let needle = wanted.to_lowercase();
                let mut chosen: Option<Device> = None;
                if let Ok(iter) = host.input_devices() {
                    for d in iter {
                        if let Ok(n) = d.name() {
                            if n.to_lowercase().contains(&needle) {
                                log::info!("Matched input device by name substring: {n}");
                                chosen = Some(d);
                                break;
                            }
                        }
                    }
                }
                match chosen {
                    Some(d) => d,
                    None => {
                        log::warn!(
                            "No input device name contains {wanted:?}; falling back to default"
                        );
                        host.default_input_device()
                            .context("No input audio device available")?
                    }
                }
            }
            None => host
                .default_input_device()
                .context("No input audio device available")?,
        };

        log::info!("Using audio device: {}", device.name().unwrap_or_default());

        let supported = device
            .default_input_config()
            .context("Failed to get default input config")?;
        log::info!("Default input config: {supported:?}");
        if (config.gain - 1.0).abs() > f32::EPSILON {
            log::info!("Capture gain: {:.2}×", config.gain);
        }

        Ok(Self {
            device,
            supported,
            stream: None,
            is_capturing: Arc::new(AtomicBool::new(false)),
            frame_tx: None,
            gain: config.gain,
        })
    }

    pub fn list_devices() -> Result<Vec<String>> {
        let host = cpal::default_host();
        let mut devices = Vec::new();

        for device in host.input_devices()? {
            if let Ok(name) = device.name() {
                devices.push(name);
            }
        }

        Ok(devices)
    }

    fn enumerate_inputs(host: &cpal::Host) -> Vec<(String, SupportedStreamConfig)> {
        let mut out: Vec<(String, SupportedStreamConfig)> = Vec::new();
        let Ok(iter) = host.input_devices() else {
            return out;
        };
        for d in iter {
            let name = d.name().unwrap_or_else(|_| "<unnamed>".into());
            match d.default_input_config() {
                Ok(cfg) => out.push((name, cfg)),
                Err(e) => log::debug!("skipping {name}: {e}"),
            }
        }
        out
    }

    /// Channel count the underlying device is producing. Samples sent
    /// over the mpsc channel are always downmixed to mono.
    pub fn device_channels(&self) -> u16 {
        self.supported.channels()
    }

    fn build_stream(&self) -> Result<Stream> {
        let stream_config = StreamConfig {
            channels: self.supported.channels(),
            sample_rate: self.supported.sample_rate(),
            buffer_size: cpal::BufferSize::Default,
        };

        let is_capturing = self.is_capturing.clone();
        let tx = self
            .frame_tx
            .clone()
            .context("frame_tx must be set before building stream")?;
        let sample_rate = self.supported.sample_rate().0;
        let channels = self.supported.channels() as usize;
        let gain = self.gain;
        let err_fn = |err| log::error!("Audio stream error: {err}");

        let stream = match self.supported.sample_format() {
            SampleFormat::I16 => self.device.build_input_stream(
                &stream_config,
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    if is_capturing.load(Ordering::Relaxed) {
                        let samples = downmix_to_mono(data, channels, gain, |s| {
                            f32::from(s) / f32::from(i16::MAX)
                        });
                        let _ = tx.try_send(AudioFrame::new_mono(samples, sample_rate));
                    }
                },
                err_fn,
                None,
            ),
            SampleFormat::F32 => self.device.build_input_stream(
                &stream_config,
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    if is_capturing.load(Ordering::Relaxed) {
                        let samples = downmix_to_mono(data, channels, gain, |s| s);
                        let _ = tx.try_send(AudioFrame::new_mono(samples, sample_rate));
                    }
                },
                err_fn,
                None,
            ),
            SampleFormat::U16 => self.device.build_input_stream(
                &stream_config,
                move |data: &[u16], _: &cpal::InputCallbackInfo| {
                    if is_capturing.load(Ordering::Relaxed) {
                        let samples = downmix_to_mono(data, channels, gain, |s| {
                            (i32::from(s) - 32_768) as f32 / 32_768.0
                        });
                        let _ = tx.try_send(AudioFrame::new_mono(samples, sample_rate));
                    }
                },
                err_fn,
                None,
            ),
            other => anyhow::bail!("Unsupported sample format: {other:?}"),
        };

        stream.context("Failed to build audio stream")
    }
}

/// Downmix interleaved multi-channel PCM to mono and apply linear gain.
/// Output samples are clamped to `[-1.0, 1.0]` after gain so that
/// over-amplification produces hard clipping rather than wraparound /
/// invalid float values feeding into downstream models.
fn downmix_to_mono<S: Copy, F: Fn(S) -> f32>(
    data: &[S],
    channels: usize,
    gain: f32,
    to_f32: F,
) -> Vec<f32> {
    if channels <= 1 {
        return data.iter().map(|&s| (to_f32(s) * gain).clamp(-1.0, 1.0)).collect();
    }
    let frames = data.len() / channels;
    let mut out = Vec::with_capacity(frames);
    for frame in data.chunks_exact(channels) {
        let sum: f32 = frame.iter().map(|&s| to_f32(s)).sum();
        let avg = sum / channels as f32;
        out.push((avg * gain).clamp(-1.0, 1.0));
    }
    out
}

impl AudioSource for CpalAudioSource {
    fn start(&mut self, tx: mpsc::Sender<AudioFrame>) -> Result<()> {
        self.frame_tx = Some(tx);
        if self.is_capturing.load(Ordering::Relaxed) {
            return Ok(());
        }
        self.stream = Some(self.build_stream()?);
        self.stream.as_ref().unwrap().play()?;
        self.is_capturing.store(true, Ordering::Relaxed);
        log::info!(
            "Audio capture started ({} Hz, {} ch -> mono)",
            self.sample_rate(),
            self.device_channels()
        );
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        if !self.is_capturing.load(Ordering::Relaxed) {
            return Ok(());
        }
        self.is_capturing.store(false, Ordering::Relaxed);
        if let Some(stream) = self.stream.take() {
            drop(stream);
        }
        log::info!("Audio capture stopped");
        Ok(())
    }

    fn is_capturing(&self) -> bool {
        self.is_capturing.load(Ordering::Relaxed)
    }

    fn sample_rate(&self) -> u32 {
        self.supported.sample_rate().0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_list_devices() {
        let devices = CpalAudioSource::list_devices();
        match devices {
            Ok(list) => log::info!("Found {} audio devices", list.len()),
            Err(e) => log::warn!("Failed to list audio devices: {e}"),
        }
    }

    #[test]
    fn test_default_config() {
        let config = AudioDriverConfig::default();
        assert_eq!(config.sample_rate, 16_000);
        assert_eq!(config.channels, 1);
        assert_eq!(config.buffer_size, 1024);
    }

    #[test]
    fn downmix_passthrough_for_mono() {
        let data = [0.1f32, 0.2, 0.3, 0.4];
        let out = downmix_to_mono(&data, 1, 1.0, |s| s);
        assert_eq!(out, vec![0.1, 0.2, 0.3, 0.4]);
    }

    #[test]
    fn downmix_averages_channels() {
        let data = [0.0f32, 1.0, -1.0, 1.0];
        let out = downmix_to_mono(&data, 2, 1.0, |s| s);
        assert_eq!(out, vec![0.5, 0.0]);
    }

    #[test]
    fn downmix_applies_gain_and_clamps() {
        // Gain 4× on a 0.2 input → 0.8 (still below 1.0, no clip).
        let data = [0.2f32, 0.2, 0.1, 0.1];
        let out = downmix_to_mono(&data, 1, 4.0, |s| s);
        for (a, b) in out.iter().zip([0.8, 0.8, 0.4, 0.4].iter()) {
            assert!((a - b).abs() < 1e-5, "got {a}, want {b}");
        }
        // Gain 10× on a 0.3 input → 3.0 → clamps to 1.0.
        let data = [0.3f32, -0.3];
        let out = downmix_to_mono(&data, 1, 10.0, |s| s);
        assert_eq!(out, vec![1.0, -1.0]);
    }
}
