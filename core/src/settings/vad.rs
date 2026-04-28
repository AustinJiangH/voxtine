//! VAD settings — backend choice + Silero hysteresis tunables.

use crate::audio::vad::{EnergyVad, VadConfig, VadDecision, VadEngine, VadProvider};
use crate::media::AudioFrame;
use crate::settings::resolver::ModelResolver;
use crate::settings::ModelsSettings;
use anyhow::Result;
use std::path::PathBuf;

/// Concrete VAD backend. Dispatches to whichever variant was selected.
/// Implements `VadProvider`, so `EngineBuilder<VadBackend, …>` works.
pub enum VadBackend {
    Energy(EnergyVad),
    Silero(VadEngine),
}

impl VadProvider for VadBackend {
    fn process(&mut self, frame: &AudioFrame) -> Result<VadDecision> {
        match self {
            VadBackend::Energy(v) => v.process(frame),
            VadBackend::Silero(v) => v.process(frame),
        }
    }
}

/// Variant-rich VAD setting — what the user wants. Call `.build(&resolver)`
/// to materialise into a `VadBackend`.
#[derive(Debug, Clone)]
pub enum VadSettings {
    /// RMS-threshold fallback. No model file required.
    Energy {
        sample_rate: u32,
        threshold: f32,
    },
    /// Silero v5 via ONNX.
    Silero {
        /// Model path. `None` → use [`ModelsSettings::vad_silero`].
        /// Resolved via `ModelResolver`; absolute paths pass through.
        model: Option<PathBuf>,
        sample_rate: u32,
        /// Speech-start probability threshold. `None` → 0.8 (Silero
        /// upstream default). Lower it (e.g. 0.5) if the mic is quiet
        /// and the probability never crosses the default.
        start_threshold: Option<f32>,
        /// Speech-end probability threshold. `None` → 0.3.
        end_threshold: Option<f32>,
        /// Sustained silence required before declaring end-of-speech.
        /// `None` → 400 ms.
        min_silence_ms: Option<u32>,
        /// Consecutive frames above the start threshold required to
        /// declare speech-onset. `None` → 2.
        min_speech_frames: Option<u32>,
    },
}

impl VadSettings {
    /// VAD always asks for one pinned core. Silero is 2.3 MB run
    /// every 32 ms; GPU dispatch overhead loses to CPU at that
    /// cadence, so even on accelerated builds Silero stays on CPU.
    /// Energy VAD is even cheaper.
    pub fn default_preference(
        &self,
        _host: &crate::runtime::HostInventory,
    ) -> crate::runtime::WorkloadPreference {
        crate::runtime::WorkloadPreference::pinned_cpu(
            crate::runtime::WorkloadKind::Vad,
            1,
        )
    }

    /// VAD has no per-allocation tuning today (the ORT session is
    /// built with library defaults).
    pub fn apply_allocation(
        &mut self,
        _alloc: &crate::runtime::Allocation,
    ) -> Result<()> {
        Ok(())
    }

    pub fn build(
        &self,
        resolver: &ModelResolver,
        models: &ModelsSettings,
    ) -> Result<VadBackend> {
        match self {
            VadSettings::Energy {
                sample_rate,
                threshold,
            } => Ok(VadBackend::Energy(
                EnergyVad::new(*sample_rate).with_threshold(*threshold),
            )),
            VadSettings::Silero {
                model,
                sample_rate,
                start_threshold,
                end_threshold,
                min_silence_ms,
                min_speech_frames,
            } => {
                let resolved = resolve_model_path(resolver, model.as_deref(), &models.vad_silero)?;
                let engine = VadEngine::new(VadConfig {
                    model_path: resolved.to_string_lossy().into_owned(),
                    sample_rate: *sample_rate,
                    start_threshold: start_threshold.unwrap_or(0.8),
                    end_threshold: end_threshold.unwrap_or(0.3),
                    min_silence_duration_ms: min_silence_ms.unwrap_or(400),
                    min_speech_frames: min_speech_frames.unwrap_or(2),
                })?;
                Ok(VadBackend::Silero(engine))
            }
        }
    }
}

impl Default for VadSettings {
    fn default() -> Self {
        VadSettings::Energy {
            sample_rate: 16_000,
            threshold: 0.02,
        }
    }
}

/// Resolve an optional explicit model path; fall back to the
/// `ModelsSettings` default when `None`.
fn resolve_model_path(
    resolver: &ModelResolver,
    explicit: Option<&std::path::Path>,
    default_name: &str,
) -> Result<PathBuf> {
    match explicit {
        Some(p) => resolver.resolve(&p.to_string_lossy()),
        None => resolver.resolve(default_name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn energy_choice_builds_energy_backend() {
        let s = VadSettings::Energy {
            sample_rate: 16_000,
            threshold: 0.05,
        };
        let resolver = ModelResolver::empty();
        let backend = s.build(&resolver, &ModelsSettings::default()).unwrap();
        assert!(matches!(backend, VadBackend::Energy(_)));
    }

    #[test]
    fn silero_choice_errors_without_model_file() {
        let s = VadSettings::Silero {
            model: Some(PathBuf::from("nonexistent.onnx")),
            sample_rate: 16_000,
            start_threshold: None,
            end_threshold: None,
            min_silence_ms: None,
            min_speech_frames: None,
        };
        let resolver = ModelResolver::empty();
        assert!(s.build(&resolver, &ModelsSettings::default()).is_err());
    }
}
