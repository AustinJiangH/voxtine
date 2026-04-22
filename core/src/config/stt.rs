//! STT backend selection.

use crate::config::resolver::ModelResolver;
use crate::inference::stt::{SttConfig, SttProvider, Transcript, WhisperEngine};
use crate::media::AudioFrame;
use anyhow::Result;

pub enum SttBackend {
    /// Stub that returns a canned transcript. For smoke tests and
    /// CI without a model file.
    Mock { text: String },
    Whisper(WhisperEngine),
}

impl SttProvider for SttBackend {
    fn push_audio(&mut self, frame: &AudioFrame) {
        match self {
            SttBackend::Mock { .. } => {}
            SttBackend::Whisper(w) => w.push_audio(frame),
        }
    }
    fn clear_buffer(&mut self) {
        match self {
            SttBackend::Mock { .. } => {}
            SttBackend::Whisper(w) => w.clear_buffer(),
        }
    }
    fn set_start_offset(&mut self) {
        match self {
            SttBackend::Mock { .. } => {}
            SttBackend::Whisper(w) => w.set_start_offset(),
        }
    }
    fn transcribe(&mut self, is_final: bool) -> Result<Transcript> {
        match self {
            SttBackend::Mock { text } => Ok(Transcript::now(text.clone(), is_final)),
            SttBackend::Whisper(w) => w.transcribe(is_final),
        }
    }
}

#[derive(Debug, Clone)]
pub enum SttChoice {
    Mock {
        text: String,
    },
    Whisper {
        model: String,
        sample_rate: u32,
        use_gpu: bool,
        initial_prompt: Option<String>,
    },
}

impl SttChoice {
    pub fn build(&self, resolver: &ModelResolver) -> Result<SttBackend> {
        match self {
            SttChoice::Mock { text } => Ok(SttBackend::Mock { text: text.clone() }),
            SttChoice::Whisper {
                model,
                sample_rate,
                use_gpu,
                initial_prompt,
            } => {
                let path = resolver.resolve(model)?;
                let engine = WhisperEngine::new(SttConfig {
                    model_path: path.to_string_lossy().into_owned(),
                    sample_rate: *sample_rate,
                    use_gpu: *use_gpu,
                    initial_prompt: initial_prompt.clone(),
                })?;
                Ok(SttBackend::Whisper(engine))
            }
        }
    }
}

impl Default for SttChoice {
    fn default() -> Self {
        SttChoice::Mock {
            text: "hello".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_choice_builds_mock_backend() {
        let choice = SttChoice::Mock {
            text: "hi".into(),
        };
        let mut backend = choice.build(&ModelResolver::empty()).unwrap();
        let t = backend.transcribe(true).unwrap();
        assert_eq!(t.text, "hi");
    }

    #[test]
    fn whisper_choice_errors_without_model() {
        let choice = SttChoice::Whisper {
            model: "nonexistent.bin".into(),
            sample_rate: 16_000,
            use_gpu: false,
            initial_prompt: None,
        };
        assert!(choice.build(&ModelResolver::empty()).is_err());
    }
}
