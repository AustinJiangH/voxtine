//! Audio module for voixtin
//!
//! This module provides audio capture, processing, and streaming capabilities.

pub mod core;
pub mod io;
pub mod test_support;
pub mod vad;
pub mod voice_ux;

pub use core::barge_in::{BargeInController, Flushable};
pub use core::buffer::{AudioBuffer, RingBuffer};
pub use core::processor::{AudioProcessor, AudioProcessorConfig};
pub use core::resampler::{Resampler, ResamplingAudioSource};
pub use io::cpal::{CpalAudioSource, CpalPlaybackSink, PlaybackHandle};
pub use io::{AudioDriverConfig, AudioSink, AudioSource, PlaybackConfig};
#[cfg(all(target_os = "macos", feature = "vpio"))]
pub use io::vpio::{VpioAudioIo, VpioAudioSource, VpioPlaybackHandle};
pub use vad::{EnergyVad, VadConfig, VadDecision, VadEngine, VadProvider, VadState};
pub use voice_ux::{FillerConfig, FillerSource, GreetingConfig, GreetingSource};

/// Audio format specifications
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioFormat {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
}

impl Default for AudioFormat {
    fn default() -> Self {
        Self {
            sample_rate: 16000,
            channels: 1,
            bits_per_sample: 16,
        }
    }
}

impl AudioFormat {
    pub fn new(sample_rate: u32, channels: u16) -> Self {
        Self {
            sample_rate,
            channels,
            bits_per_sample: 16,
        }
    }

    pub fn bytes_per_sample(&self) -> usize {
        (self.bits_per_sample / 8) as usize * self.channels as usize
    }

    pub fn bytes_per_second(&self) -> usize {
        self.sample_rate as usize * self.bytes_per_sample()
    }
}

/// Audio level in decibels
#[derive(Debug, Clone, Copy)]
pub struct AudioLevel {
    pub rms: f32,
    pub peak: f32,
    pub db: f32,
}

impl AudioLevel {
    pub fn calculate(samples: &[f32]) -> Self {
        if samples.is_empty() {
            return Self {
                rms: 0.0,
                peak: 0.0,
                db: -96.0,
            };
        }

        let sum: f32 = samples.iter().map(|&s| s * s).sum();
        let rms = (sum / samples.len() as f32).sqrt();

        let peak = samples.iter().map(|&s| s.abs()).fold(0.0f32, f32::max);

        let db = if rms > 0.0 { 20.0 * rms.log10() } else { -96.0 };

        Self { rms, peak, db }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_audio_format_default() {
        let format = AudioFormat::default();
        assert_eq!(format.sample_rate, 16000);
        assert_eq!(format.channels, 1);
        assert_eq!(format.bits_per_sample, 16);
    }

    #[test]
    fn test_audio_format_bytes() {
        let format = AudioFormat::new(16000, 1);
        assert_eq!(format.bytes_per_sample(), 2);
        assert_eq!(format.bytes_per_second(), 32000);
    }

    #[test]
    fn test_audio_level() {
        let samples = vec![0.5f32, -0.5, 0.25, -0.25];
        let level = AudioLevel::calculate(&samples);

        assert!(level.rms > 0.0);
        assert!(level.peak > 0.0);
        assert!(level.db < 0.0);
    }

    #[test]
    fn test_audio_level_empty() {
        let samples: Vec<f32> = vec![];
        let level = AudioLevel::calculate(&samples);

        assert_eq!(level.rms, 0.0);
        assert_eq!(level.peak, 0.0);
        assert_eq!(level.db, -96.0);
    }
}
