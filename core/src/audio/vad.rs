use anyhow::{Context, Result};
use ort::session::Session;

pub struct VadConfig {
    pub model_path: String,
    pub sample_rate: u32,
    pub threshold: f32,
    pub min_silence_duration_ms: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VadState {
    Silence,
    Speech,
}

pub struct VadEngine {
    _session: Session,
    _config: VadConfig,
    state: VadState,
}

impl VadEngine {
    pub fn new(config: VadConfig) -> Result<Self> {
        let session = Session::builder()?
            .commit_from_file(&config.model_path)
            .context("Failed to load VAD model")?;

        Ok(Self {
            _session: session,
            _config: config,
            state: VadState::Silence,
        })
    }

    pub fn process(&mut self, _samples: &[f32]) -> Result<VadState> {
        Ok(self.state)
    }
}

pub trait VadProvider {
    fn process(&mut self, samples: &[f32]) -> Result<VadState>;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockVad {
        is_speech: bool,
    }

    impl VadProvider for MockVad {
        fn process(&mut self, _samples: &[f32]) -> Result<VadState> {
            Ok(if self.is_speech { VadState::Speech } else { VadState::Silence })
        }
    }

    #[test]
    fn test_mock_vad() {
        let mut vad = MockVad { is_speech: true };
        assert_eq!(vad.process(&[0.0; 512]).unwrap(), VadState::Speech);
    }
}
