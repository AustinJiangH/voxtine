//! TTS backend selection.

use crate::config::resolver::ModelResolver;
use crate::inference::tts::{SineToneTts, TtsProvider};
use crate::media::AudioFrame;
use anyhow::Result;

pub enum TtsBackend {
    /// Sine-tone dev placeholder.
    Sine(SineToneTts),
    // Future:
    //   #[cfg(feature = "tts-piper")]  Piper(PiperTts),
    //   #[cfg(feature = "tts-kokoro")] Kokoro(KokoroTts),
}

impl TtsProvider for TtsBackend {
    fn sample_rate(&self) -> u32 {
        match self {
            TtsBackend::Sine(t) => t.sample_rate(),
        }
    }
    fn synthesize(&mut self, text: &str) -> Result<AudioFrame> {
        match self {
            TtsBackend::Sine(t) => t.synthesize(text),
        }
    }
    fn synthesize_stream(
        &mut self,
        text: &str,
        emit: &mut dyn FnMut(AudioFrame) -> bool,
    ) -> Result<()> {
        match self {
            TtsBackend::Sine(t) => t.synthesize_stream(text, emit),
        }
    }
}

#[derive(Debug, Clone)]
pub enum TtsChoice {
    /// Sine tone. No model; useful for smoke tests.
    Sine {
        sample_rate: u32,
    },
    // Future:
    //   #[cfg(feature = "tts-piper")]  Piper  { model: String, voice: Option<String> },
    //   #[cfg(feature = "tts-kokoro")] Kokoro { model: String, voice: Option<String> },
}

impl TtsChoice {
    pub fn build(&self, _resolver: &ModelResolver) -> Result<TtsBackend> {
        match self {
            TtsChoice::Sine { sample_rate } => Ok(TtsBackend::Sine(SineToneTts::new(*sample_rate))),
        }
    }
}

impl Default for TtsChoice {
    fn default() -> Self {
        TtsChoice::Sine {
            sample_rate: 48_000,
        }
    }
}

pub fn default_tts_for_platform() -> TtsChoice {
    TtsChoice::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sine_choice_builds() {
        let choice = TtsChoice::Sine {
            sample_rate: 24_000,
        };
        let backend = choice.build(&ModelResolver::empty()).unwrap();
        assert_eq!(backend.sample_rate(), 24_000);
    }
}
