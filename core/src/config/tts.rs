//! TTS backend selection.

use crate::config::resolver::ModelResolver;
use crate::inference::traits::{SineToneTts, TtsProvider};
use crate::media::AudioFrame;
use anyhow::Result;

#[cfg(feature = "arch-kokoro")]
use crate::inference::architectures::kokoro::{KokoroConfig, KokoroTts};
#[cfg(feature = "arch-piper")]
use crate::inference::architectures::piper::{PiperConfig, PiperTts};

pub enum TtsBackend {
    Sine(SineToneTts),
    #[cfg(feature = "arch-piper")]
    Piper(Box<PiperTts>),
    #[cfg(feature = "arch-kokoro")]
    Kokoro(Box<KokoroTts>),
}

impl TtsProvider for TtsBackend {
    fn sample_rate(&self) -> u32 {
        match self {
            TtsBackend::Sine(t) => t.sample_rate(),
            #[cfg(feature = "arch-piper")]
            TtsBackend::Piper(t) => t.sample_rate(),
            #[cfg(feature = "arch-kokoro")]
            TtsBackend::Kokoro(t) => t.sample_rate(),
        }
    }
    fn synthesize(&mut self, text: &str) -> Result<AudioFrame> {
        match self {
            TtsBackend::Sine(t) => t.synthesize(text),
            #[cfg(feature = "arch-piper")]
            TtsBackend::Piper(t) => t.synthesize(text),
            #[cfg(feature = "arch-kokoro")]
            TtsBackend::Kokoro(t) => t.synthesize(text),
        }
    }
    fn synthesize_stream(
        &mut self,
        text: &str,
        emit: &mut dyn FnMut(AudioFrame) -> bool,
    ) -> Result<()> {
        match self {
            TtsBackend::Sine(t) => t.synthesize_stream(text, emit),
            #[cfg(feature = "arch-piper")]
            TtsBackend::Piper(t) => t.synthesize_stream(text, emit),
            #[cfg(feature = "arch-kokoro")]
            TtsBackend::Kokoro(t) => t.synthesize_stream(text, emit),
        }
    }
}

#[derive(Debug, Clone)]
pub enum TtsChoice {
    /// Sine tone. No model; useful for smoke tests.
    Sine {
        sample_rate: u32,
    },
    #[cfg(feature = "arch-piper")]
    Piper {
        model: String,
        voice: Option<String>,
        length_scale: f32,
        noise_scale: f32,
        noise_w: f32,
    },
    #[cfg(feature = "arch-kokoro")]
    Kokoro {
        model: String,
        voices_dir: Option<String>,
        voice: Option<String>,
        speed: f32,
        british_english: bool,
        max_phrase_chars: usize,
        intra_op_threads: Option<usize>,
    },
}

impl TtsChoice {
    /// Default hardware preference for this TTS choice. Post-cleanup
    /// these are CPU-only — accelerated paths land in per-runtime
    /// source files under `inference/architectures/<arch>/` (e.g. a
    /// future `runtime_mlx.rs` sibling to the ONNX one), not here.
    pub fn default_preference(
        &self,
        host: &crate::runtime::HostInventory,
    ) -> crate::runtime::WorkloadPreference {
        use crate::runtime::{
            QosClass, TargetRequest, WorkloadKind, WorkloadPreference,
        };
        match self {
            TtsChoice::Sine { .. } => {
                WorkloadPreference::pinned_cpu(WorkloadKind::Tts, 1)
            }
            #[cfg(feature = "arch-piper")]
            TtsChoice::Piper { .. } => WorkloadPreference {
                workload: WorkloadKind::Tts,
                qos: QosClass::Latency,
                fallbacks: vec![TargetRequest::DedicatedCpu { min: 1, prefer: 1 }],
            },
            #[cfg(feature = "arch-kokoro")]
            TtsChoice::Kokoro { .. } => {
                // Use logical CPUs (HT-included). Same reasoning as
                // LLM: max out hardware while synthesis is running,
                // accept any HT cache-thrash as the lesser evil vs
                // leaving cores idle.
                let total = host.cpu_topology.logical_cpus.max(1);
                WorkloadPreference {
                    workload: WorkloadKind::Tts,
                    qos: QosClass::Latency,
                    fallbacks: vec![TargetRequest::SharedCpu { threads: total }],
                }
            }
        }
    }

    /// Mutate this choice's config to honour the granted allocation.
    pub fn apply_allocation(
        &mut self,
        alloc: &crate::runtime::Allocation,
    ) -> Result<()> {
        match self {
            TtsChoice::Sine { .. } => Ok(()),
            #[cfg(feature = "arch-piper")]
            TtsChoice::Piper { .. } => Ok(()),
            #[cfg(feature = "arch-kokoro")]
            TtsChoice::Kokoro {
                intra_op_threads, ..
            } => {
                use crate::runtime::ComputeTargetId;
                let ComputeTargetId::CpuCores { ids, .. } = &alloc.target;
                *intra_op_threads = Some(ids.len().max(1));
                Ok(())
            }
        }
    }

    pub fn build(&self, resolver: &ModelResolver) -> Result<TtsBackend> {
        #[cfg(not(any(feature = "arch-piper", feature = "arch-kokoro")))]
        let _ = resolver;
        match self {
            TtsChoice::Sine { sample_rate } => Ok(TtsBackend::Sine(SineToneTts::new(*sample_rate))),
            #[cfg(feature = "arch-piper")]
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
            #[cfg(feature = "arch-kokoro")]
            TtsChoice::Kokoro {
                model,
                voices_dir,
                voice,
                speed,
                british_english,
                max_phrase_chars,
                intra_op_threads,
            } => {
                let model_path = resolver.resolve(model)?;
                let voices_resolved = match voices_dir {
                    Some(d) => Some(resolver.resolve(d)?),
                    None => None,
                };
                let cfg = KokoroConfig {
                    model_path,
                    voices_dir: voices_resolved,
                    voice: voice.clone(),
                    speed: *speed,
                    british_english: *british_english,
                    max_phrase_chars: *max_phrase_chars,
                    intra_op_threads: *intra_op_threads,
                };
                let engine = KokoroTts::new(cfg)?;
                Ok(TtsBackend::Kokoro(Box::new(engine)))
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
    #[cfg(feature = "arch-piper")]
    fn piper_choice_fails_cleanly_when_model_is_missing() {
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
