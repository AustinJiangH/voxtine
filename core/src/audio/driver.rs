use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, Stream, StreamConfig};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

/// `AudioSource` is not `Send` because the underlying `cpal::Stream` is not
/// `Send` on all platforms (notably Windows WASAPI). Keep the source on one
/// thread and communicate via the mpsc channel returned by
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
    stream: Option<Stream>,
    config: AudioDriverConfig,
    is_capturing: Arc<AtomicBool>,
    sample_tx: Option<mpsc::Sender<Vec<f32>>>,
}

impl CpalAudioSource {
    pub fn new(config: AudioDriverConfig) -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .context("No input audio device available")?;

        log::info!("Using audio device: {}", device.name().unwrap_or_default());

        Ok(Self {
            device,
            stream: None,
            config,
            is_capturing: Arc::new(AtomicBool::new(false)),
            sample_tx: None,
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

    fn build_stream(&self) -> Result<Stream> {
        let supported_config = self.device.default_input_config()
            .context("Failed to get default input config")?;

        log::info!("Default input config: {:?}", supported_config);

        let stream_config = StreamConfig {
            channels: self.config.channels,
            sample_rate: cpal::SampleRate(self.config.sample_rate),
            buffer_size: cpal::BufferSize::Fixed(self.config.buffer_size as u32),
        };

        let is_capturing = self.is_capturing.clone();
        let tx = self.sample_tx.clone()
            .context("sample_tx must be set before building stream")?;

        let err_fn = |err| log::error!("Audio stream error: {}", err);

        let stream = match supported_config.sample_format() {
            SampleFormat::I16 => self.device.build_input_stream(
                &stream_config,
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    if is_capturing.load(Ordering::Relaxed) {
                        let samples: Vec<f32> = data.iter()
                            .map(|&s| s as f32 / i16::MAX as f32)
                            .collect();
                        let _ = tx.try_send(samples);
                    }
                },
                err_fn,
                None,
            ),
            SampleFormat::F32 => self.device.build_input_stream(
                &stream_config,
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    if is_capturing.load(Ordering::Relaxed) {
                        let _ = tx.try_send(data.to_vec());
                    }
                },
                err_fn,
                None,
            ),
            SampleFormat::U16 => self.device.build_input_stream(
                &stream_config,
                move |data: &[u16], _: &cpal::InputCallbackInfo| {
                    if is_capturing.load(Ordering::Relaxed) {
                        let samples: Vec<f32> = data.iter()
                            .map(|&s| (s as i32 - 32_768) as f32 / 32_768.0)
                            .collect();
                        let _ = tx.try_send(samples);
                    }
                },
                err_fn,
                None,
            ),
            _ => anyhow::bail!("Unsupported sample format"),
        };

        stream.context("Failed to build audio stream")
    }
}

impl AudioSource for CpalAudioSource {
    fn start_capture(&mut self) -> Result<()> {
        if self.is_capturing.load(Ordering::Relaxed) {
            return Ok(());
        }

        self.stream = Some(self.build_stream()?);
        self.stream.as_ref().unwrap().play()?;
        self.is_capturing.store(true, Ordering::Relaxed);

        log::info!("Audio capture started");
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

/// Construct a CPAL source paired with a tokio receiver of `Vec<f32>` chunks.
/// The returned receiver can be passed directly to `Pipeline::run_loop`.
pub fn create_audio_source(
    config: AudioDriverConfig,
) -> Result<(CpalAudioSource, mpsc::Receiver<Vec<f32>>)> {
    let (tx, rx) = mpsc::channel(64);

    let mut source = CpalAudioSource::new(config)?;
    source.sample_tx = Some(tx);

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
}
