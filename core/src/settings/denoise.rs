//! Denoise backend selection.
//!
//! Mirrors the variant-rich shape used by the other capabilities
//! (`settings::vad`, `settings::stt`, `settings::tts`, `settings::llm`):
//!
//! * `DenoiseSettings` — the user-visible config; what to build.
//! * `DenoiseBackend` — the runtime enum that erases concrete backend
//!   types behind the `DenoiseProvider` trait.
//!
//! Today only the `None` variant is wired up — the slot exists so
//! adding a real backend (RNNoise, nsnet2, DeepFilterNet) follows
//! the same one-variant + one-impl pattern as the rest. See
//! `inference::denoise` for the trait surface.

use crate::inference::denoise::DenoiseProvider;
use crate::settings::resolver::ModelResolver;
use crate::settings::ModelsSettings;
use anyhow::Result;

pub enum DenoiseBackend {
    /// Pass-through. Audio frames travel unchanged. Equivalent to
    /// having no denoise stage in the pipeline.
    None,
    // Future variants slot in the same way:
    //   #[cfg(feature = "denoise-rnnoise")]    Rnnoise(RnnoiseEngine),
    //   #[cfg(feature = "denoise-nsnet2")]     Nsnet2(Nsnet2Engine),
    //   #[cfg(feature = "denoise-deepfilter")] DeepFilter(DeepFilterEngine),
}

impl DenoiseProvider for DenoiseBackend {
    fn process(&mut self, samples: &mut [f32], sample_rate: u32) -> Result<()> {
        let _ = (samples, sample_rate);
        match self {
            DenoiseBackend::None => Ok(()),
        }
    }

    fn frame_size_samples(&self, sample_rate: u32) -> usize {
        match self {
            // 20 ms at the input rate is a sensible neutral default
            // for the no-op variant — callers chunking by this value
            // will get a stable cadence even when no real denoiser is
            // engaged. Real backends override with their native size.
            DenoiseBackend::None => (sample_rate as usize / 50).max(1),
        }
    }

    fn native_sample_rate(&self) -> u32 {
        match self {
            DenoiseBackend::None => 16_000,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub enum DenoiseSettings {
    /// No denoise stage. Pipeline behaves as it does today.
    #[default]
    None,
    // Future variants:
    //   #[cfg(feature = "denoise-rnnoise")]    Rnnoise,
    //   #[cfg(feature = "denoise-nsnet2")]     Nsnet2 { model: Option<PathBuf> },
    //   #[cfg(feature = "denoise-deepfilter")] DeepFilter { model: Option<PathBuf> },
}

impl DenoiseSettings {
    /// Materialise this setting into a `DenoiseBackend`. Today the
    /// engine pipeline doesn't yet thread denoise into its audio
    /// path, so this is exercised only by tests + downstream
    /// integrations holding `DenoiseSettings` directly.
    pub fn build(
        &self,
        resolver: &ModelResolver,
        models: &ModelsSettings,
    ) -> Result<DenoiseBackend> {
        let _ = (resolver, models);
        match self {
            DenoiseSettings::None => Ok(DenoiseBackend::None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn none_is_pass_through() {
        let mut backend = DenoiseSettings::None
            .build(&ModelResolver::empty(), &ModelsSettings::default())
            .unwrap();
        let original: Vec<f32> = vec![0.1, -0.2, 0.3, -0.4];
        let mut samples = original.clone();
        backend.process(&mut samples, 16_000).unwrap();
        assert_eq!(samples, original, "None must not mutate samples");
    }

    #[test]
    fn frame_size_scales_with_rate() {
        let backend = DenoiseSettings::None
            .build(&ModelResolver::empty(), &ModelsSettings::default())
            .unwrap();
        // 20 ms = 320 samples @ 16 kHz, 960 @ 48 kHz
        assert_eq!(backend.frame_size_samples(16_000), 320);
        assert_eq!(backend.frame_size_samples(48_000), 960);
    }
}
