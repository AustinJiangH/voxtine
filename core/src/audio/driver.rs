use crate::media::AudioFrame;
use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, Stream, StreamConfig, SupportedStreamConfig};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

/// `AudioSource` is not `Send` because the underlying `cpal::Stream` is
/// not `Send` on all platforms (notably Windows WASAPI). Keep the source
/// on one thread and communicate via the mpsc channel returned by
/// `create_audio_source`.
pub trait AudioSource {
    fn start_capture(&mut self) -> Result<()>;
    fn stop_capture(&mut self) -> Result<()>;
    fn is_capturing(&self) -> bool;
}

pub struct AudioDriverConfig {
    pub sample_rate: u32,
    pub channels: u16,
    pub buffer_size: usize,
}

impl Default for AudioDriverConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            channels: 1,
            buffer_size: 1024,
        }
    }
}

pub struct CpalAudioSource {
    device: Device,
    supported: SupportedStreamConfig,
    stream: Option<Stream>,
    is_capturing: Arc<AtomicBool>,
    frame_tx: Option<mpsc::Sender<AudioFrame>>,
}

impl CpalAudioSource {
    /// `_config` is a hint only — the device's default input
    /// configuration is used. WASAPI shared mode rejects any other
    /// stream config, so attempting to force a specific rate/channel
    /// count would fail on most Windows endpoints. Read `sample_rate()`
    /// after construction for the actual capture rate.
    pub fn new(_config: AudioDriverConfig) -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .context("No input audio device available")?;

        log::info!("Using audio device: {}", device.name().unwrap_or_default());

        let supported = device
            .default_input_config()
            .context("Failed to get default input config")?;
        log::info!("Default input config: {:?}", supported);

        Ok(Self {
            device,
            supported,
            stream: None,
            is_capturing: Arc::new(AtomicBool::new(false)),
            frame_tx: None,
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

    /// Sample rate (Hz) the source is actually capturing at.
    pub fn sample_rate(&self) -> u32 {
        self.supported.sample_rate().0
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
        let err_fn = |err| log::error!("Audio stream error: {}", err);

        let stream = match self.supported.sample_format() {
            SampleFormat::I16 => self.device.build_input_stream(
                &stream_config,
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    if is_capturing.load(Ordering::Relaxed) {
                        let samples = downmix_to_mono(data, channels, |s| {
                            s as f32 / i16::MAX as f32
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
                        let samples = downmix_to_mono(data, channels, |s| s);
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
                        let samples = downmix_to_mono(data, channels, |s| {
                            (s as i32 - 32_768) as f32 / 32_768.0
                        });
                        let _ = tx.try_send(AudioFrame::new_mono(samples, sample_rate));
                    }
                },
                err_fn,
                None,
            ),
            other => anyhow::bail!("Unsupported sample format: {:?}", other),
        };

        stream.context("Failed to build audio stream")
    }
}

fn downmix_to_mono<S: Copy, F: Fn(S) -> f32>(data: &[S], channels: usize, to_f32: F) -> Vec<f32> {
    if channels <= 1 {
        return data.iter().map(|&s| to_f32(s)).collect();
    }
    let frames = data.len() / channels;
    let mut out = Vec::with_capacity(frames);
    for frame in data.chunks_exact(channels) {
        let sum: f32 = frame.iter().map(|&s| to_f32(s)).sum();
        out.push(sum / channels as f32);
    }
    out
}

impl AudioSource for CpalAudioSource {
    fn start_capture(&mut self) -> Result<()> {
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

    fn stop_capture(&mut self) -> Result<()> {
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
}

/// Construct a CPAL source paired with a tokio receiver of
/// `AudioFrame`s (mono, at the device's native sample rate). The
/// receiver can be passed directly to `Pipeline::run_loop`.
pub fn create_audio_source(
    config: AudioDriverConfig,
) -> Result<(CpalAudioSource, mpsc::Receiver<AudioFrame>)> {
    let (tx, rx) = mpsc::channel(64);

    let mut source = CpalAudioSource::new(config)?;
    source.frame_tx = Some(tx);

    Ok((source, rx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_list_devices() {
        let devices = CpalAudioSource::list_devices();
        match devices {
            Ok(list) => {
                log::info!("Found {} audio devices", list.len());
                for name in &list {
                    log::info!("  - {}", name);
                }
            }
            Err(e) => {
                log::warn!("Failed to list audio devices: {}", e);
            }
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
        let out = downmix_to_mono(&data, 1, |s| s);
        assert_eq!(out, vec![0.1, 0.2, 0.3, 0.4]);
    }

    #[test]
    fn downmix_averages_channels() {
        // Stereo interleaved: L, R, L, R
        let data = [0.0f32, 1.0, -1.0, 1.0];
        let out = downmix_to_mono(&data, 2, |s| s);
        assert_eq!(out, vec![0.5, 0.0]);
    }
}
