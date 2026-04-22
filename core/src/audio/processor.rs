use crate::audio::buffer::RingBuffer;
use crate::audio::AudioLevel;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Configuration for audio processing
#[derive(Debug, Clone, Copy)]
pub struct AudioProcessorConfig {
    pub sample_rate: u32,
    pub channels: u16,
    pub buffer_size: usize,
    pub normalize: bool,
    pub enable_agc: bool,
    pub agc_target: f32,
}

impl Default for AudioProcessorConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16000,
            channels: 1,
            buffer_size: 4096,
            normalize: false,
            enable_agc: false,
            agc_target: 0.5,
        }
    }
}

/// Audio processor for applying transformations
pub struct AudioProcessor {
    config: AudioProcessorConfig,
    buffer: RingBuffer,
    running: Arc<AtomicBool>,
}

impl AudioProcessor {
    pub fn new(config: AudioProcessorConfig) -> Self {
        Self {
            buffer: RingBuffer::new(config.buffer_size),
            config,
            running: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Process incoming audio samples
    pub fn process(&self, samples: &[f32]) -> Vec<f32> {
        let mut processed = samples.to_vec();

        if self.config.normalize {
            self.normalize(&mut processed);
        }

        if self.config.enable_agc {
            self.apply_agc(&mut processed);
        }

        processed
    }

    /// Normalize audio to -1.0 to 1.0 range
    fn normalize(&self, samples: &mut [f32]) {
        if samples.is_empty() {
            return;
        }

        let max_abs = samples
            .iter()
            .map(|s| s.abs())
            .fold(0.0f32, |a, b| a.max(b));

        if max_abs > 1.0 {
            for sample in samples.iter_mut() {
                *sample /= max_abs;
            }
        }
    }

    /// Apply automatic gain control
    fn apply_agc(&self, samples: &mut [f32]) {
        if samples.is_empty() {
            return;
        }

        let level = AudioLevel::calculate(samples);
        if level.db < -30.0 {
            // Calculate gain
            let gain = self.config.agc_target / level.rms.max(0.001);
            let gain = gain.min(10.0); // Limit max gain

            for sample in samples.iter_mut() {
                *sample = (*sample * gain).clamp(-1.0, 1.0);
            }
        }
    }

    /// Add samples to the processing buffer
    pub fn push(&self, samples: &[f32]) {
        let processed = self.process(samples);
        self.buffer.push(&processed);
    }

    /// Read processed samples from the buffer
    pub fn read(&self, count: usize) -> Vec<f32> {
        self.buffer.pop(count)
    }

    /// Get the current audio level
    pub fn get_level(&self) -> AudioLevel {
        let samples = self.buffer.peek(1024);
        AudioLevel::calculate(&samples)
    }

    /// Start the processor
    pub fn start(&self) {
        self.running.store(true, Ordering::SeqCst);
    }

    /// Stop the processor
    pub fn stop(&self) {
        self.running.store(false, Ordering::SeqCst);
    }

    /// Check if running
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    /// Get the configuration
    pub fn config(&self) -> AudioProcessorConfig {
        self.config
    }
}

impl Default for AudioProcessor {
    fn default() -> Self {
        Self::new(AudioProcessorConfig::default())
    }
}

/// Audio filter trait
pub trait AudioFilter: Send {
    /// Apply the filter to samples (mutates internal state).
    fn filter(&self, samples: &mut [f32]);

    /// Reset filter state
    fn reset(&self);
}

/// High-pass filter to remove DC offset
pub struct HighPassFilter {
    alpha: f32,
    last_input: Cell<f32>,
    last_output: Cell<f32>,
}

impl HighPassFilter {
    pub fn new(cutoff_hz: f32, sample_rate: f32) -> Self {
        let rc = 1.0 / (2.0 * std::f32::consts::PI * cutoff_hz);
        let dt = 1.0 / sample_rate;
        let alpha = rc / (rc + dt);

        Self {
            alpha,
            last_input: Cell::new(0.0),
            last_output: Cell::new(0.0),
        }
    }
}

impl AudioFilter for HighPassFilter {
    fn filter(&self, samples: &mut [f32]) {
        let mut prev_in = self.last_input.get();
        let mut prev_out = self.last_output.get();
        for sample in samples.iter_mut() {
            let input = *sample;
            let output = self.alpha * (prev_out + input - prev_in);
            *sample = output;
            prev_in = input;
            prev_out = output;
        }
        self.last_input.set(prev_in);
        self.last_output.set(prev_out);
    }

    fn reset(&self) {
        self.last_input.set(0.0);
        self.last_output.set(0.0);
    }
}

/// Low-pass filter for smoothing
pub struct LowPassFilter {
    alpha: f32,
    last_output: Cell<f32>,
}

impl LowPassFilter {
    pub fn new(cutoff_hz: f32, sample_rate: f32) -> Self {
        let rc = 1.0 / (2.0 * std::f32::consts::PI * cutoff_hz);
        let dt = 1.0 / sample_rate;
        let alpha = dt / (rc + dt);

        Self {
            alpha,
            last_output: Cell::new(0.0),
        }
    }
}

impl AudioFilter for LowPassFilter {
    fn filter(&self, samples: &mut [f32]) {
        let mut prev = self.last_output.get();
        for sample in samples.iter_mut() {
            let output = prev + self.alpha * (*sample - prev);
            *sample = output;
            prev = output;
        }
        self.last_output.set(prev);
    }

    fn reset(&self) {
        self.last_output.set(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_processor_config_default() {
        let config = AudioProcessorConfig::default();
        assert_eq!(config.sample_rate, 16000);
        assert_eq!(config.channels, 1);
        assert_eq!(config.buffer_size, 4096);
    }

    #[test]
    fn test_audio_processor() {
        let processor = AudioProcessor::new(AudioProcessorConfig::default());
        processor.push(&[0.5, -0.5, 0.25, -0.25]);

        let samples = processor.read(4);
        assert_eq!(samples.len(), 4);
    }

    #[test]
    fn test_audio_processor_normalize() {
        let mut config = AudioProcessorConfig::default();
        config.normalize = true;

        let processor = AudioProcessor::new(config);
        processor.push(&[2.0, -2.0, 1.0, -1.0]);

        let samples = processor.read(4);
        assert!(samples.iter().all(|s| s.abs() <= 1.0));
    }
}
