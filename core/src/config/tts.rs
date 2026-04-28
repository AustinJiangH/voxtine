//! TTS backend selection.

use crate::config::resolver::ModelResolver;
use crate::inference::tts::{SineToneTts, TtsProvider};
use crate::media::AudioFrame;
use anyhow::Result;

#[cfg(feature = "tts-kokoro")]
use crate::inference::tts::kokoro::{KokoroConfig, KokoroTts};
#[cfg(all(feature = "tts-kokoro-mlx", target_os = "macos"))]
use crate::inference::tts::kokoro_mlx::{KokoroMlxConfig, KokoroMlxTts};
#[cfg(feature = "tts-piper")]
use crate::inference::tts::piper::{PiperConfig, PiperTts};

pub enum TtsBackend {
    /// Sine-tone dev placeholder.
    Sine(SineToneTts),
    /// Piper-on-ONNX backend. Boxed because `PiperTts` holds an
    /// `ort::Session` + voice config + phoneme map, which makes the
    /// variant significantly larger than the sine tone and would
    /// otherwise inflate the enum's stack footprint for every caller.
    #[cfg(feature = "tts-piper")]
    Piper(Box<PiperTts>),
    /// Kokoro-on-ONNX backend. Boxed for the same stack-footprint
    /// reason as `Piper` — Kokoro carries an `ort::Session`, a
    /// 510×256 f32 style tensor, and a misaki G2P engine.
    #[cfg(feature = "tts-kokoro")]
    Kokoro(Box<KokoroTts>),
    /// Kokoro on Apple MLX. macOS-only — the MLX runtime targets the
    /// Neural Engine + Metal GPU and has no Windows / Linux build.
    /// Stub today; see [`crate::inference::tts::kokoro_mlx`] for the
    /// contributor entry-point. Boxed for the same reason as the
    /// ONNX variant.
    #[cfg(all(feature = "tts-kokoro-mlx", target_os = "macos"))]
    KokoroMlx(Box<KokoroMlxTts>),
}

impl TtsProvider for TtsBackend {
    fn sample_rate(&self) -> u32 {
        match self {
            TtsBackend::Sine(t) => t.sample_rate(),
            #[cfg(feature = "tts-piper")]
            TtsBackend::Piper(t) => t.sample_rate(),
            #[cfg(feature = "tts-kokoro")]
            TtsBackend::Kokoro(t) => t.sample_rate(),
            #[cfg(all(feature = "tts-kokoro-mlx", target_os = "macos"))]
            TtsBackend::KokoroMlx(t) => t.sample_rate(),
        }
    }
    fn synthesize(&mut self, text: &str) -> Result<AudioFrame> {
        match self {
            TtsBackend::Sine(t) => t.synthesize(text),
            #[cfg(feature = "tts-piper")]
            TtsBackend::Piper(t) => t.synthesize(text),
            #[cfg(feature = "tts-kokoro")]
            TtsBackend::Kokoro(t) => t.synthesize(text),
            #[cfg(all(feature = "tts-kokoro-mlx", target_os = "macos"))]
            TtsBackend::KokoroMlx(t) => t.synthesize(text),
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
            #[cfg(feature = "tts-kokoro")]
            TtsBackend::Kokoro(t) => t.synthesize_stream(text, emit),
            #[cfg(all(feature = "tts-kokoro-mlx", target_os = "macos"))]
            TtsBackend::KokoroMlx(t) => t.synthesize_stream(text, emit),
        }
    }
    fn capabilities(&self) -> crate::inference::tts::TtsCapabilities {
        match self {
            TtsBackend::Sine(t) => t.capabilities(),
            #[cfg(feature = "tts-piper")]
            TtsBackend::Piper(t) => t.capabilities(),
            #[cfg(feature = "tts-kokoro")]
            TtsBackend::Kokoro(t) => t.capabilities(),
            #[cfg(all(feature = "tts-kokoro-mlx", target_os = "macos"))]
            TtsBackend::KokoroMlx(t) => t.capabilities(),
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
    /// Kokoro voice. `model` resolves to a Kokoro `.onnx` file or the
    /// directory holding it; `voices_dir` resolves to the companion
    /// `voices/` folder (defaults to a `voices/` sibling of the model
    /// or the model's own directory, whichever exists). `voice` picks
    /// one of the 54 shipped styles by stem (`"af_heart"`, `"am_adam"`,
    /// …); `None` picks `af_heart` if present. `speed` maps to the
    /// model's `speed` input; `british_english` flips the misaki G2P
    /// dialect.
    #[cfg(feature = "tts-kokoro")]
    Kokoro {
        model: String,
        voices_dir: Option<String>,
        voice: Option<String>,
        speed: f32,
        british_english: bool,
        /// Force-split intra-clause inputs longer than this (chars).
        /// See `KokoroConfig::max_phrase_chars` for tuning notes.
        max_phrase_chars: usize,
        /// ORT `intra_op_num_threads` for the FAST Kokoro session.
        /// `None` = library default (= max parallelism, all cores).
        /// Used when the LLM is idle — the dominant case.
        intra_op_threads: Option<usize>,
        /// ORT `intra_op_num_threads` for the optional QUIET
        /// session, used when `runtime_state.llm_busy` is true.
        /// `None` = single-session mode (no Phase V dynamic shift).
        /// `Some(N)` = build a second Kokoro session sized to N
        /// threads at engine boot. Memory: ~80 MB extra.
        intra_op_threads_quiet: Option<usize>,
        /// Live runtime state shared with the engine. The synth path
        /// reads `runtime_state.llm_busy()` per clause to pick the
        /// fast or quiet session. `None` = always-fast (no dynamic
        /// behaviour). Wired from `EngineConfig::build_direct` via
        /// `apply_allocation`.
        runtime_state: Option<std::sync::Arc<crate::runtime::RuntimeState>>,
    },
    /// Apple-MLX-backed Kokoro. Same fields as `Kokoro` (model and
    /// voice files share the on-disk layout); the runtime is the
    /// only difference. macOS-only — selecting this on any other OS
    /// is a build-time error because the variant doesn't exist
    /// there. Stub implementation today; see
    /// [`crate::inference::tts::kokoro_mlx`].
    #[cfg(all(feature = "tts-kokoro-mlx", target_os = "macos"))]
    KokoroMlx {
        model: String,
        voices_dir: Option<String>,
        voice: Option<String>,
        speed: f32,
        british_english: bool,
    },
}

impl TtsChoice {
    /// Default hardware preference for this TTS choice. See
    /// [[2026-04-27 Hardware Resource Orchestration]] § Worked
    /// examples for the rationale per backend.
    pub fn default_preference(
        &self,
        host: &crate::runtime::HostInventory,
    ) -> crate::runtime::WorkloadPreference {
        use crate::runtime::{
            DmlTargetOpts, QosClass, TargetRequest, WorkloadKind, WorkloadPreference,
        };
        match self {
            TtsChoice::Sine { .. } => {
                WorkloadPreference::pinned_cpu(WorkloadKind::Tts, 1)
            }
            #[cfg(feature = "tts-piper")]
            TtsChoice::Piper { .. } => WorkloadPreference {
                workload: WorkloadKind::Tts,
                qos: QosClass::Latency,
                fallbacks: vec![TargetRequest::DedicatedCpu { min: 1, prefer: 1 }],
            },
            #[cfg(feature = "tts-kokoro")]
            TtsChoice::Kokoro { .. } => {
                // Phase V policy: maximise hardware whenever the
                // workload is alone. Kokoro asks for ALL physical
                // cores (the actual cap when the LLM is also active
                // is set by the quiet session — see
                // `apply_allocation`). The allocator's "exclusive
                // partition" guarantee is relaxed here on purpose:
                // we share cores with the LLM but pick a different
                // ORT session per dispatch based on `llm_busy`.
                let total = host.cpu_topology.physical_cores.max(1);
                WorkloadPreference {
                    workload: WorkloadKind::Tts,
                    qos: QosClass::Latency,
                    fallbacks: vec![
                        TargetRequest::AnyGpu { min_vram_mb: 512 },
                        TargetRequest::DirectMl {
                            ordinal: None,
                            opts: DmlTargetOpts {
                                serialise_run: true,
                            },
                        },
                        // Phase V: ask for ALL cores via SharedCpu.
                        // The fast Kokoro session uses them when the
                        // LLM is idle; the quiet session (1-2
                        // threads) takes over when `llm_busy` flips.
                        // No partition depletion — LLM also asks for
                        // all cores; the dynamic-shift design is the
                        // contention story.
                        TargetRequest::SharedCpu { threads: total },
                    ],
                }
            }
            #[cfg(all(feature = "tts-kokoro-mlx", target_os = "macos"))]
            TtsChoice::KokoroMlx { .. } => WorkloadPreference {
                workload: WorkloadKind::Tts,
                qos: QosClass::Latency,
                fallbacks: vec![TargetRequest::AppleCoreML {
                    units: crate::runtime::AppleComputeUnits::All,
                    opts: crate::runtime::CoreMlOpts::default(),
                }],
            },
        }
    }

    /// Plumb the engine's shared `RuntimeState` into this choice
    /// before allocation. Wired by `EngineConfig::build_direct`
    /// once per build. No-op for choices that don't read runtime
    /// state (sine, piper).
    pub fn attach_runtime_state(
        &mut self,
        state: std::sync::Arc<crate::runtime::RuntimeState>,
    ) {
        match self {
            TtsChoice::Sine { .. } => {}
            #[cfg(feature = "tts-piper")]
            TtsChoice::Piper { .. } => {}
            #[cfg(feature = "tts-kokoro")]
            TtsChoice::Kokoro { runtime_state, .. } => {
                *runtime_state = Some(state);
            }
            #[cfg(all(feature = "tts-kokoro-mlx", target_os = "macos"))]
            TtsChoice::KokoroMlx { .. } => {}
        }
    }

    /// Mutate this choice's config to honour the granted allocation.
    /// Currently records the CPU thread count for Kokoro (used at
    /// session-build time via `SessionBuilder::with_intra_threads`).
    pub fn apply_allocation(
        &mut self,
        alloc: &crate::runtime::Allocation,
    ) -> Result<()> {
        match self {
            TtsChoice::Sine { .. } => Ok(()),
            #[cfg(feature = "tts-piper")]
            TtsChoice::Piper { .. } => Ok(()),
            #[cfg(feature = "tts-kokoro")]
            TtsChoice::Kokoro {
                intra_op_threads,
                intra_op_threads_quiet,
                ..
            } => {
                use crate::runtime::ComputeTargetId;
                if let ComputeTargetId::CpuCores { ids, .. } = &alloc.target {
                    let total = ids.len().max(1);
                    // Fast session: full thread count. This is what
                    // Kokoro uses when the LLM is idle (the dominant
                    // case after Phase F's clause flush — most
                    // sentences synthesise after `LlmTurnFinished`).
                    *intra_op_threads = Some(total);
                    // Quiet session: small thread count, used during
                    // active LLM generation so Kokoro doesn't fight
                    // llama.cpp for L2/L3 cache. Sized to leave the
                    // bulk of cores for the LLM during the brief
                    // overlap.
                    *intra_op_threads_quiet = Some(if total >= 6 { 2 } else { 1 });
                }
                Ok(())
            }
            #[cfg(all(feature = "tts-kokoro-mlx", target_os = "macos"))]
            TtsChoice::KokoroMlx { .. } => Ok(()),
        }
    }

    pub fn build(&self, resolver: &ModelResolver) -> Result<TtsBackend> {
        // `resolver` is only consulted by feature-gated real backends;
        // silence the warning under builds that compile none of them.
        #[cfg(not(any(feature = "tts-piper", feature = "tts-kokoro")))]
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
            #[cfg(feature = "tts-kokoro")]
            TtsChoice::Kokoro {
                model,
                voices_dir,
                voice,
                speed,
                british_english,
                max_phrase_chars,
                intra_op_threads,
                intra_op_threads_quiet,
                runtime_state,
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
                    intra_op_threads_quiet: *intra_op_threads_quiet,
                    runtime_state: runtime_state.clone(),
                };
                let engine = KokoroTts::new(cfg)?;
                Ok(TtsBackend::Kokoro(Box::new(engine)))
            }
            #[cfg(all(feature = "tts-kokoro-mlx", target_os = "macos"))]
            TtsChoice::KokoroMlx {
                model,
                voices_dir,
                voice,
                speed,
                british_english,
            } => {
                let model_path = resolver.resolve(model)?;
                let voices_resolved = match voices_dir {
                    Some(d) => Some(resolver.resolve(d)?),
                    None => None,
                };
                let cfg = KokoroMlxConfig {
                    model_path,
                    voices_dir: voices_resolved,
                    voice: voice.clone(),
                    speed: *speed,
                    british_english: *british_english,
                };
                let engine = KokoroMlxTts::new(cfg)?;
                Ok(TtsBackend::KokoroMlx(Box::new(engine)))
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
