use anyhow::{Context, Result};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};
use std::path::Path;

pub struct SttConfig {
    pub model_path: String,
    pub sample_rate: u32,
    pub use_gpu: bool,
}

#[derive(Debug, Clone)]
pub struct Transcript {
    pub text: String,
    pub is_final: bool,
    pub start_timestamp: u64,
    pub end_timestamp: u64,
}

pub trait SttProvider {
    fn push_audio(&mut self, samples: &[f32]);
    fn transcribe(&mut self, is_final: bool) -> Result<Transcript>;
    fn clear_buffer(&mut self);
    fn set_start_offset(&mut self);
}

pub struct WhisperEngine {
    ctx: WhisperContext,
    audio_buffer: Vec<f32>,
    config: SttConfig,
    start_idx: usize,
}

impl WhisperEngine {
    pub fn new(config: SttConfig) -> Result<Self> {
        let path = Path::new(&config.model_path);
        if !path.exists() {
            anyhow::bail!("Whisper model not found at {}", config.model_path);
        }

        let params = WhisperContextParameters::default();
        let ctx = WhisperContext::new_with_params(&config.model_path, params)
            .context("Failed to load Whisper model")?;

        Ok(Self {
            ctx,
            audio_buffer: Vec::with_capacity(config.sample_rate as usize * 30),
            config,
            start_idx: 0,
        })
    }
}

impl SttProvider for WhisperEngine {
    fn push_audio(&mut self, samples: &[f32]) {
        self.audio_buffer.extend_from_slice(samples);
        let max_samples = (self.config.sample_rate * 30) as usize;
        if self.audio_buffer.len() > max_samples {
            let drain_amount = self.audio_buffer.len() - max_samples;
            self.audio_buffer.drain(0..drain_amount);
            // Adjust start_idx if we drained past it
            self.start_idx = self.start_idx.saturating_sub(drain_amount);
        }
    }

    fn set_start_offset(&mut self) {
        self.start_idx = self.audio_buffer.len();
    }

    fn clear_buffer(&mut self) {
        self.audio_buffer.clear();
        self.start_idx = 0;
    }

    fn transcribe(&mut self, is_final: bool) -> Result<Transcript> {
        if self.start_idx >= self.audio_buffer.len() {
            return Ok(Transcript {
                text: "".to_string(),
                is_final,
                start_timestamp: 0,
                end_timestamp: 0,
            });
        }

        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_n_threads(if is_final { 4 } else { 2 });
        params.set_language(Some("en"));

        let mut state = self.ctx.create_state().context("Failed to create state")?;
        let slice = &self.audio_buffer[self.start_idx..];
        state.full(params, slice).context("Transcription failed")?;

        let num_segments = state.full_n_segments().context("Failed to get segments")?;
        let mut full_text = String::new();

        for i in 0..num_segments {
            if let Ok(segment) = state.full_get_segment_text(i) {
                full_text.push_str(&segment);
            }
        }

        Ok(Transcript {
            text: full_text.trim().to_string(),
            is_final,
            start_timestamp: 0, // TODO: Map to audio timeline
            end_timestamp: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockStt {
        buffer_size: usize,
    }

    impl SttProvider for MockStt {
        fn push_audio(&mut self, samples: &[f32]) {
            self.buffer_size += samples.len();
        }
        fn clear_buffer(&mut self) {
            self.buffer_size = 0;
        }
        fn set_start_offset(&mut self) {}
        fn transcribe(&mut self, is_final: bool) -> Result<Transcript> {
            Ok(Transcript {
                text: "Hello world".to_string(),
                is_final,
                start_timestamp: 0,
                end_timestamp: 0,
            })
        }
    }

    #[test]
    fn test_mock_stt() {
        let mut mock = MockStt { buffer_size: 0 };
        mock.push_audio(&[0.0; 16000]);
        assert_eq!(mock.buffer_size, 16000);
        
        let transcript = mock.transcribe(true).unwrap();
        assert_eq!(transcript.text, "Hello world");
        assert!(transcript.is_final);
    }
}
