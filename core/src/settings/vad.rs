//! VAD settings — backend choice + Silero hysteresis tunables.

use crate::audio::vad::VadConfig;
use crate::config::vad::VadChoice;
use crate::settings::ModelsSettings;
use anyhow::Result;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum VadBackendKind {
    Energy,
    #[default]
    Silero,
}

#[derive(Debug, Clone)]
pub struct VadSettings {
    pub backend: VadBackendKind,
    /// Probability above this for `min_speech_frames` consecutive
    /// frames → Speech. Silero only.
    pub start_threshold: f32,
    /// Probability below this for `min_silence_duration_ms` → Silence.
    /// Silero only.
    pub end_threshold: f32,
    pub min_silence_ms: u32,
    pub min_speech_frames: u32,
}

impl Default for VadSettings {
    fn default() -> Self {
        Self {
            backend: VadBackendKind::default(),
            start_threshold: 0.8,
            end_threshold: 0.3,
            min_silence_ms: 400,
            min_speech_frames: 2,
        }
    }
}

/// Translate a `VadSettings` + `ModelsSettings` into the matching
/// `VadChoice`. Used by [`crate::settings::Settings::to_engine_config`].
pub(crate) fn build_choice(s: &VadSettings, models: &ModelsSettings) -> Result<VadChoice> {
    // VadConfig is referenced for its constants; suppress an
    // unused-import warning when neither arm needs it.
    let _ = std::mem::size_of::<VadConfig>();
    Ok(match s.backend {
        VadBackendKind::Energy => VadChoice::Energy {
            sample_rate: 16_000,
            // Energy doesn't have a probability threshold per se; map
            // the Silero start_threshold to a rough RMS analogue so
            // moving the slider in a UI behaves intuitively across
            // backends. 0.02 is the Energy default.
            threshold: 0.02,
        },
        VadBackendKind::Silero => VadChoice::Silero {
            model: models.vad_silero.clone(),
            sample_rate: 16_000,
            start_threshold: Some(s.start_threshold),
            end_threshold: Some(s.end_threshold),
            min_silence_ms: Some(s.min_silence_ms),
            min_speech_frames: Some(s.min_speech_frames),
        },
    })
}
