//! TTS backend selection.

use crate::config::resolver::ModelResolver;
use crate::inference::tts::{SineToneTts, TtsProvider};
use crate::media::AudioFrame;
use anyhow::Result;

#[cfg(feature = "tts-piper")]
use crate::inference::tts_piper::{PiperConfig, PiperTts};

pub enum TtsBackend {
    /// Sine-tone dev placeholder.
    Sine(SineToneTts),
    /// Piper-on-ONNX backend. Boxed because `PiperTts` holds an
    /// `ort::Session` + voice config + phoneme map, which makes the
    /// variant significantly larger than the sine tone and would
    /// otherwise inflate the enum's stack footprint for every caller.
    #[cfg(feature = "tts-piper")]
    Piper(Box<PiperTts>),
    // Future:
    //   #[cfg(feature = "tts-kokoro")] Kokoro(KokoroTts),
}

impl TtsProvider for TtsBackend {
    fn sample_rate(&self) -> u32 {
        match self {
            TtsBackend::Sine(t) => t.sample_rate(),
            #[cfg(feature = "tts-piper")]
            TtsBackend::Piper(t) => t.sample_rate(),
        }
    }
    fn synthesize(&mut self, text: &str) -> Result<AudioFrame> {
        match self {
            TtsBackend::Sine(t) => t.synthesize(text),
            #[cfg(feature = "tts-piper")]
            TtsBackend::Piper(t) => t.synthesize(text),
        }
    }
    fn synthesize_stream(
        &mut self,
        text: &str,
        emit: &mut dyn FnMut(AudioFrame) -> bool,
    ) -> Result<()> {
        match self {
            TtsBackend::Sine(t) => t.synthesize_stream(text, emit),
            #[cfg(feature = "tts-piper")]
            TtsBackend::Piper(t) => t.synthesize_stream(text, emit),
        }
    }
}

#[derive(Debug, Clone)]
pub enum TtsChoice {
    /// Sine tone. No model; useful for smoke tests.
    Sine {
        sample_rate: u32,
    },
    /// Piper voice. `model` is resolved through `ModelResolver` — pass
    /// either the `.onnx` file, the `.onnx.json`, or a directory
    /// containing the voice. `voice` is reserved for multi-voice
    /// packs; ignored today (Piper single-voice files have the voice
    /// baked in). Scales map directly to `PiperConfig`.
    #[cfg(feature = "tts-piper")]
    Piper {
        model: String,
        voice: Option<String>,
        length_scale: f32,
        noise_scale: f32,
        noise_w: f32,
    },
    // Future:
    //   #[cfg(feature = "tts-kokoro")] Kokoro { model: String, voice: Option<String> },
}

impl TtsChoice {
    pub fn build(&self, resolver: &ModelResolver) -> Result<TtsBackend> {
        // `resolver` is only consulted by feature-gated real backends;
        // silence the warning under builds that compile none of them.
        #[cfg(not(feature = "tts-piper"))]
        let _ = resolver;
        match self {
            TtsChoice::Sine { sample_rate } => Ok(TtsBackend::Sine(SineToneTts::new(*sample_rate))),
            #[cfg(feature = "tts-piper")]
            TtsChoice::Piper {
                model,
                voice: _voice,
                length_scale,
                noise_scale,
                noise_w,
            } => {
                let model_path = resolver.resolve(model)?;
                let cfg = PiperConfig {
                    model_path,
                    speaker_id: None,
                    length_scale: *length_scale,
                    noise_scale: *noise_scale,
                    noise_w: *noise_w,
                };
                let engine = PiperTts::new(cfg)?;
                Ok(TtsBackend::Piper(Box::new(engine)))
            }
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

    #[test]
    #[cfg(feature = "tts-piper")]
    fn piper_choice_fails_cleanly_when_model_is_missing() {
        // Empty resolver + a name that cannot resolve -> `resolve`
        // returns a "not found" error. We only care that the build
        // surfaces it; the exact wording comes from ModelResolver.
        let choice = TtsChoice::Piper {
            model: "definitely-not-a-real-voice.onnx".to_string(),
            voice: None,
            length_scale: 1.0,
            noise_scale: 0.667,
            noise_w: 0.8,
        };
        let err = choice
            .build(&ModelResolver::empty())
            .err()
            .expect("expected an error for a missing piper model");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("not found") || msg.contains("does not exist"),
            "unexpected error message: {msg}"
        );
    }
}
