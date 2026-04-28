//! TTS settings — backend choice + voice + chunking behaviour.

use crate::config::tts::TtsChoice;
use crate::settings::ModelsSettings;
use anyhow::Result;
// `bail!` is referenced only inside #[cfg(not(feature = …))] arms,
// which compile out when the relevant feature is on. Use the macro
// path inline below so the import doesn't go "unused" under
// --features arch-kokoro,arch-piper.

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum TtsBackendKind {
    /// 440 Hz sine. Audio-out smoke test, no model file needed.
    Sine,
    #[default]
    Kokoro,
    Piper,
}

#[derive(Debug, Clone)]
pub struct TtsSettings {
    pub backend: TtsBackendKind,

    /// Voice identifier. Backend-specific:
    /// * Kokoro: a voice name like `af_heart`, `am_michael`, …
    /// * Piper:  ignored (the voice is the model file itself).
    /// * Sine:   ignored.
    pub voice: String,

    /// Force-split a sentence at this length even if no punctuation
    /// has appeared. Trades sentence-level naturalness for lower
    /// time-to-first-audio on long monologues.
    pub max_phrase_chars: usize,
}

impl Default for TtsSettings {
    fn default() -> Self {
        Self {
            backend: TtsBackendKind::default(),
            voice: "af_heart".to_string(),
            // Mirror the Kokoro backend's own default so settings-
            // driven configs land where the direct API does. See
            // [`crate::inference::architectures::kokoro::DEFAULT_MAX_PHRASE_CHARS`].
            max_phrase_chars: 80,
        }
    }
}

pub(crate) fn build_choice(s: &TtsSettings, models: &ModelsSettings) -> Result<TtsChoice> {
    // Future MLX-backed Kokoro will land as its own
    // `TtsBackendKind` arm once the bridge is wired under
    // `inference/architectures/kokoro/` (per-runtime sub-files,
    // alongside the ONNX one). Until then settings exposes the
    // ONNX backends only.
    match s.backend {
        TtsBackendKind::Sine => Ok(TtsChoice::Sine { sample_rate: 48_000 }),
        TtsBackendKind::Kokoro => {
            #[cfg(feature = "arch-kokoro")]
            {
                Ok(TtsChoice::Kokoro {
                    model: models.tts_kokoro.clone(),
                    voices_dir: None,
                    voice: Some(s.voice.clone()),
                    speed: 1.0,
                    british_english: false,
                    max_phrase_chars: s.max_phrase_chars,
                    // Filled in by `EngineConfig::build_direct` after
                    // the runtime allocator decides — leave `None`
                    // here so the settings layer doesn't lock in a
                    // value the runtime might want to override.
                    intra_op_threads: None,
                })
            }
            #[cfg(not(feature = "arch-kokoro"))]
            {
                let _ = (models, s);
                anyhow::bail!(
                    "TtsBackendKind::Kokoro selected but the \
                     `arch-kokoro` feature is not enabled in this build"
                );
            }
        }
        TtsBackendKind::Piper => {
            #[cfg(feature = "arch-piper")]
            {
                Ok(TtsChoice::Piper {
                    model: models.tts_piper_voice.clone(),
                    voice: Some(s.voice.clone()),
                    length_scale: 1.0,
                    noise_scale: 0.667,
                    noise_w: 0.8,
                })
            }
            #[cfg(not(feature = "arch-piper"))]
            {
                let _ = (models, s);
                anyhow::bail!(
                    "TtsBackendKind::Piper selected but the \
                     `arch-piper` feature is not enabled in this build"
                );
            }
        }
    }
}
