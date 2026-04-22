use crate::media::AudioFrame;
use anyhow::{Context, Result};
use std::path::Path;
use std::time::Instant;
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
};

pub struct SttConfig {
    pub model_path: String,
    pub sample_rate: u32,
    pub use_gpu: bool,
    /// Initial prompt (a.k.a. context biasing) — improves spelling of niche words.
    pub initial_prompt: Option<String>,
}

impl Default for SttConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            sample_rate: 16_000,
            use_gpu: false,
            initial_prompt: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Transcript {
    pub text: String,
    pub is_final: bool,
    /// When the transcript was produced.
    pub emitted_at: Instant,
}

impl Transcript {
    pub fn now(text: String, is_final: bool) -> Self {
        Self {
            text,
            is_final,
            emitted_at: Instant::now(),
        }
    }
}

pub trait SttProvider {
    fn push_audio(&mut self, frame: &AudioFrame);
    fn transcribe(&mut self, is_final: bool) -> Result<Transcript>;
    fn clear_buffer(&mut self);
    /// Mark the current write position as the start of the active speech segment.
    fn set_start_offset(&mut self);
}

pub struct WhisperEngine {
    // The owned `WhisperState` borrows from `ctx`, so the safe move would be a
    // self-referential struct. We re-create state on demand (cheap relative to
    // inference) but cache it inside this struct to amortise allocation across
    // the same engine instance via `Option`.
    ctx: WhisperContext,
    state: Option<WhisperState>,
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
            state: None,
            audio_buffer: Vec::with_capacity(config.sample_rate as usize * 30),
            config,
            start_idx: 0,
        })
    }

    fn ensure_state(&mut self) -> Result<&mut WhisperState> {
        if self.state.is_none() {
            self.state = Some(
                self.ctx
                    .create_state()
                    .context("Failed to create whisper state")?,
            );
        }
        Ok(self.state.as_mut().unwrap())
    }
}

impl SttProvider for WhisperEngine {
    fn push_audio(&mut self, frame: &AudioFrame) {
        if frame.sample_rate != self.config.sample_rate {
            log::warn!(
                "WhisperEngine configured for {} Hz, received {} Hz frame — audio quality will degrade until a resampler is wired in",
                self.config.sample_rate,
                frame.sample_rate
            );
        }
        self.audio_buffer.extend_from_slice(&frame.samples);
        let max_samples = (self.config.sample_rate * 30) as usize;
        if self.audio_buffer.len() > max_samples {
            let drain_amount = self.audio_buffer.len() - max_samples;
            self.audio_buffer.drain(0..drain_amount);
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
            return Ok(Transcript::now(String::new(), is_final));
        }

        // Greedy for fast partial passes; beam search for the final, high-quality pass.
        let strategy = if is_final {
            SamplingStrategy::BeamSearch {
                beam_size: 5,
                patience: -1.0,
            }
        } else {
            SamplingStrategy::Greedy { best_of: 1 }
        };
        let mut params = FullParams::new(strategy);
        params.set_n_threads(if is_final { 4 } else { 2 });
        params.set_language(Some("en"));
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        if let Some(prompt) = self.config.initial_prompt.as_deref() {
            params.set_initial_prompt(prompt);
        }

        // Snapshot slice end so we can borrow state mutably below.
        let slice_start = self.start_idx;
        let slice_end = self.audio_buffer.len();
        let slice = self.audio_buffer[slice_start..slice_end].to_vec();

        let state = self.ensure_state()?;
        state.full(params, &slice).context("Transcription failed")?;

        let num_segments = state.full_n_segments();
        let mut full_text = String::new();
        for i in 0..num_segments {
            if let Some(segment) = state.get_segment(i) {
                full_text.push_str(&segment.to_string());
            }
        }

        Ok(Transcript::now(full_text.trim().to_string(), is_final))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockStt {
        buffer_size: usize,
    }

    impl SttProvider for MockStt {
        fn push_audio(&mut self, frame: &AudioFrame) {
            self.buffer_size += frame.samples.len();
        }
        fn clear_buffer(&mut self) {
            self.buffer_size = 0;
        }
        fn set_start_offset(&mut self) {}
        fn transcribe(&mut self, is_final: bool) -> Result<Transcript> {
            Ok(Transcript::now("Mock transcript".to_string(), is_final))
        }
    }

    #[test]
    fn test_mock_stt() {
        let mut mock = MockStt { buffer_size: 0 };
        let frame = AudioFrame::new_mono(vec![0.0; 16_000], 16_000);
        mock.push_audio(&frame);
        assert_eq!(mock.buffer_size, 16_000);

        let transcript = mock.transcribe(true).unwrap();
        assert_eq!(transcript.text, "Mock transcript");
        assert!(transcript.is_final);
    }
}
