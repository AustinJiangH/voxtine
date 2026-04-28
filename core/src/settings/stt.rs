//! STT settings — backend choice + tunables that affect transcription
//! quality independently of the model file.

use crate::config::stt::SttChoice;
use crate::settings::ModelsSettings;
use anyhow::{bail, Result};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum SttBackendKind {
    Mock,
    #[default]
    WhisperOnnx,
    WhisperCpp,
}

#[derive(Debug, Clone)]
pub struct SttSettings {
    pub backend: SttBackendKind,

    /// How many milliseconds of pre-speech audio to include in each
    /// utterance. Compensates for VAD hysteresis chopping the head
    /// off "Can you", "Tell me", etc.
    pub pre_roll_ms: u32,

    /// If true, common Whisper hallucinations on near-silent input
    /// (`[BLANK_AUDIO]`, `(Music)`, ♪…♪, "Thank you for watching",
    /// etc.) are stripped from final transcripts.
    pub hallucination_filter: bool,

    /// RMS amplitude floor below which transcribe() short-circuits to
    /// an empty result. Suppresses the bot talking to its own room
    /// noise.
    pub silence_rms_floor: f32,
}

impl Default for SttSettings {
    fn default() -> Self {
        Self {
            backend: SttBackendKind::default(),
            pre_roll_ms: 400,
            hallucination_filter: true,
            silence_rms_floor: 0.01,
        }
    }
}

pub(crate) fn build_choice(s: &SttSettings, models: &ModelsSettings) -> Result<SttChoice> {
    match s.backend {
        SttBackendKind::Mock => Ok(SttChoice::Mock {
            text: "hello".to_string(),
        }),
        SttBackendKind::WhisperOnnx => {
            #[cfg(feature = "stt-whisper-onnx")]
            {
                Ok(SttChoice::WhisperOnnx {
                    model: models.stt_whisper_dir.clone(),
                    sample_rate: 16_000,
                    use_gpu: false,
                    initial_prompt: None,
                    intra_op_threads: None, use_gpu_ep: false, // runtime allocator fills this
                })
            }
            #[cfg(not(feature = "stt-whisper-onnx"))]
            {
                let _ = models;
                bail!(
                    "SttBackendKind::WhisperOnnx selected but the \
                     `stt-whisper-onnx` feature is not enabled in this build"
                );
            }
        }
        SttBackendKind::WhisperCpp => {
            #[cfg(feature = "stt-whisper-cpp")]
            {
                Ok(SttChoice::WhisperCpp {
                    model: models.stt_whisper_dir.clone(),
                    sample_rate: 16_000,
                    use_gpu: false,
                    initial_prompt: None,
                })
            }
            #[cfg(not(feature = "stt-whisper-cpp"))]
            {
                let _ = models;
                bail!(
                    "SttBackendKind::WhisperCpp selected but the \
                     `stt-whisper-cpp` feature is not enabled in this build"
                );
            }
        }
    }
}
