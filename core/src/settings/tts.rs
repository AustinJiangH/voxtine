//! TTS backend selection.

use crate::inference::traits::{SineToneTts, TtsProvider};
use crate::media::AudioFrame;
use crate::settings::resolver::ModelResolver;
use crate::settings::ModelsSettings;
use anyhow::Result;
#[cfg(any(
    feature = "arch-piper",
    feature = "arch-kokoro",
    feature = "arch-chatterbox",
    feature = "arch-chatterbox-mtl",
    feature = "arch-qwen3-tts"
))]
use std::path::PathBuf;

#[cfg(feature = "arch-chatterbox")]
use crate::inference::architectures::chatterbox::{ChatterboxConfig, ChatterboxTts};
#[cfg(feature = "arch-chatterbox-mtl")]
use crate::inference::architectures::chatterbox_mtl::{ChatterboxMtlConfig, ChatterboxMtlTts};
#[cfg(feature = "arch-kokoro")]
use crate::inference::architectures::kokoro::{KokoroConfig, KokoroTts};
#[cfg(feature = "arch-piper")]
use crate::inference::architectures::piper::{PiperConfig, PiperTts};
#[cfg(feature = "arch-qwen3-tts")]
use crate::inference::architectures::qwen3_tts::{Qwen3TtsConfig, Qwen3TtsEngine};
#[cfg(any(
    feature = "arch-chatterbox",
    feature = "arch-chatterbox-mtl",
    feature = "arch-qwen3-tts"
))]
use crate::inference::voice::VoiceReference;

pub enum TtsBackend {
    Sine(SineToneTts),
    #[cfg(feature = "arch-piper")]
    Piper(Box<PiperTts>),
    #[cfg(feature = "arch-kokoro")]
    Kokoro(Box<KokoroTts>),
    #[cfg(feature = "arch-chatterbox")]
    Chatterbox(Box<ChatterboxTts>),
    #[cfg(feature = "arch-chatterbox-mtl")]
    ChatterboxMultilingual(Box<ChatterboxMtlTts>),
    #[cfg(feature = "arch-qwen3-tts")]
    Qwen3Tts(Box<Qwen3TtsEngine>),
}

impl TtsProvider for TtsBackend {
    fn sample_rate(&self) -> u32 {
        match self {
            TtsBackend::Sine(t) => t.sample_rate(),
            #[cfg(feature = "arch-piper")]
            TtsBackend::Piper(t) => t.sample_rate(),
            #[cfg(feature = "arch-kokoro")]
            TtsBackend::Kokoro(t) => t.sample_rate(),
            #[cfg(feature = "arch-chatterbox")]
            TtsBackend::Chatterbox(t) => t.sample_rate(),
            #[cfg(feature = "arch-chatterbox-mtl")]
            TtsBackend::ChatterboxMultilingual(t) => t.sample_rate(),
            #[cfg(feature = "arch-qwen3-tts")]
            TtsBackend::Qwen3Tts(t) => t.sample_rate(),
        }
    }
    fn synthesize(&mut self, text: &str) -> Result<AudioFrame> {
        match self {
            TtsBackend::Sine(t) => t.synthesize(text),
            #[cfg(feature = "arch-piper")]
            TtsBackend::Piper(t) => t.synthesize(text),
            #[cfg(feature = "arch-kokoro")]
            TtsBackend::Kokoro(t) => t.synthesize(text),
            #[cfg(feature = "arch-chatterbox")]
            TtsBackend::Chatterbox(t) => t.synthesize(text),
            #[cfg(feature = "arch-chatterbox-mtl")]
            TtsBackend::ChatterboxMultilingual(t) => t.synthesize(text),
            #[cfg(feature = "arch-qwen3-tts")]
            TtsBackend::Qwen3Tts(t) => t.synthesize(text),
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
            #[cfg(feature = "arch-chatterbox")]
            TtsBackend::Chatterbox(t) => t.synthesize_stream(text, emit),
            #[cfg(feature = "arch-chatterbox-mtl")]
            TtsBackend::ChatterboxMultilingual(t) => t.synthesize_stream(text, emit),
            #[cfg(feature = "arch-qwen3-tts")]
            TtsBackend::Qwen3Tts(t) => t.synthesize_stream(text, emit),
        }
    }
}

#[derive(Debug, Clone)]
pub enum TtsSettings {
    /// Sine tone. No model; useful for smoke tests.
    Sine {
        sample_rate: u32,
    },
    /// Piper voice file. `model: None` falls back to
    /// [`ModelsSettings::tts_piper_voice`].
    #[cfg(feature = "arch-piper")]
    Piper {
        model: Option<PathBuf>,
        voice: Option<String>,
        length_scale: f32,
        noise_scale: f32,
        noise_w: f32,
    },
    /// Kokoro ONNX. `model: None` falls back to
    /// [`ModelsSettings::tts_kokoro`]; `voices_dir: None` lets the
    /// architecture adapter pick its own default.
    #[cfg(feature = "arch-kokoro")]
    Kokoro {
        model: Option<PathBuf>,
        voices_dir: Option<PathBuf>,
        voice: Option<String>,
        speed: f32,
        british_english: bool,
        max_phrase_chars: usize,
        intra_op_threads: Option<usize>,
    },
    /// Qwen3-TTS Streaming ONNX bundle (9-file split). `model_dir:
    /// None` falls back to [`ModelsSettings::tts_qwen3_tts`]. The
    /// `voice_reference` is required at build time — the Qwen3-TTS
    /// engine refuses to construct without one (it's a cloning
    /// architecture). v1 ships greedy decoding (the upstream
    /// stochastic sampler isn't ported); `repetition_penalty` defaults
    /// to `DEFAULT_REPETITION_PENALTY` (1.5) to compensate for greedy
    /// monotony — set to `1.0` to disable entirely.
    #[cfg(feature = "arch-qwen3-tts")]
    Qwen3Tts {
        /// Directory holding the nine ONNX files + `configs/`
        /// (`vocab.json` + `merges.txt`).
        model_dir: Option<PathBuf>,
        /// Voice reference. Required — the speaker encoder runs at
        /// engine construction.
        voice_reference: Option<VoiceReference>,
        /// Synthesis language. One of `en`, `zh`, `es`, `fr`, `de`,
        /// `it`, `pt`, `ja`, `ko`, `ru` (or BCP-47 tags whose
        /// primary subtag matches). Anything else falls back to
        /// English.
        language: String,
        /// Cap on the Talker autoregressive loop. Safety net.
        max_new_tokens: u32,
        /// HF-style repetition penalty over the last 50 generated
        /// tokens. Defaults to `1.5` (greedy-monotony mitigation);
        /// `1.0` disables.
        repetition_penalty: f32,
        /// Phrase-split threshold for `synthesize_stream`. Same
        /// knob as Kokoro / Chatterbox.
        max_phrase_chars: usize,
        /// Cap ORT's intra-op thread pool on each session. `None`
        /// = library default; the resource allocator fills this
        /// in via `apply_allocation`.
        intra_op_threads: Option<usize>,
    },
    /// Chatterbox **Multilingual** ONNX bundle (4-file split with
    /// ONNX files under `<model_dir>/onnx/`). `model_dir: None` falls
    /// back to [`ModelsSettings::tts_chatterbox_mtl`]. The
    /// `voice_reference` is required at build time. The `language`
    /// field selects the synthesis language; one of the 23 supported
    /// codes from the README (`en`, `zh`, `es`, `fr`, `de`, `it`,
    /// `pt`, `ja`, `ko`, `ru`, `ar`, `hi`, `sw`, `tr`, `pl`, `nl`,
    /// `el`, `fi`, `he`, `id`, `ms`, `no`, `da`) — see
    /// `chatterbox_mtl::SUPPORTED_LANGUAGES`. Anything else falls
    /// back to `en` at engine-build time with a one-line warning.
    #[cfg(feature = "arch-chatterbox-mtl")]
    ChatterboxMultilingual {
        /// Bundle root directory holding `tokenizer.json` + `onnx/`.
        model_dir: Option<PathBuf>,
        /// Voice reference (the speech encoder runs at construction).
        voice_reference: Option<VoiceReference>,
        /// BCP-47-ish language tag. See variant doc.
        language: String,
        /// Cap on the autoregressive loop. Defaults to
        /// `chatterbox_mtl::DEFAULT_MAX_NEW_TOKENS` (256, NOT Turbo's
        /// 1024 — see dev 8 in the module docs).
        max_new_tokens: u32,
        /// HF-style repetition penalty per step.
        repetition_penalty: f32,
        /// Phrase-split threshold for `synthesize_stream`. Same knob
        /// as Kokoro / Chatterbox-Turbo.
        max_phrase_chars: usize,
        /// Cap ORT's intra-op thread pool. `None` = library default;
        /// the resource allocator fills this in via
        /// `apply_allocation`.
        intra_op_threads: Option<usize>,
    },
    /// Chatterbox-Turbo ONNX bundle (4-file split). `model_dir: None`
    /// falls back to [`ModelsSettings::tts_chatterbox`]. The
    /// `voice_reference` is required at build time — the Chatterbox
    /// engine refuses to construct without one. Generation defaults
    /// match the Resemble README (greedy + repetition_penalty=1.2).
    #[cfg(feature = "arch-chatterbox")]
    Chatterbox {
        /// Directory holding the four ONNX files + `tokenizer.json`.
        model_dir: Option<PathBuf>,
        /// Voice reference. The transcript is unused by Chatterbox
        /// itself — the speech encoder learns the voice from the
        /// audio alone — but the cloning-architecture contract
        /// (see `VoiceReference`) keeps it in the type for parity
        /// with future architectures (Qwen3-TTS, NeuCodec) that do
        /// need it.
        voice_reference: Option<VoiceReference>,
        /// HF-style repetition penalty. `1.0` disables.
        repetition_penalty: f32,
        /// Cap on the autoregressive loop. Safety net; the model
        /// normally stops on `SPEECH_STOP` well before this.
        max_new_tokens: u32,
        /// Phrase-split threshold for `synthesize_stream`. Chatterbox
        /// can't stream within a synth call (the decoder is
        /// single-shot), so the only first-frame-latency lever is
        /// shorter inputs at clause boundaries.
        max_phrase_chars: usize,
        /// Cap ORT's intra-op thread pool. `None` = library default.
        intra_op_threads: Option<usize>,
    },
}

impl TtsSettings {
    /// Default hardware preference for this TTS choice. Post-cleanup
    /// these are CPU-only — accelerated paths land in per-runtime
    /// source files under `inference/architectures/<arch>/` (e.g. a
    /// future `runtime_mlx.rs` sibling to the ONNX one), not here.
    pub fn default_preference(
        &self,
        #[allow(unused_variables)] host: &crate::host::HostInventory,
    ) -> crate::host::WorkloadPreference {
        #[cfg(any(
            feature = "arch-piper",
            feature = "arch-kokoro",
            feature = "arch-chatterbox",
            feature = "arch-chatterbox-mtl",
            feature = "arch-qwen3-tts"
        ))]
        use crate::host::{QosClass, TargetRequest};
        use crate::host::{WorkloadKind, WorkloadPreference};
        match self {
            TtsSettings::Sine { .. } => {
                WorkloadPreference::pinned_cpu(WorkloadKind::Tts, 1)
            }
            #[cfg(feature = "arch-piper")]
            TtsSettings::Piper { .. } => WorkloadPreference {
                workload: WorkloadKind::Tts,
                qos: QosClass::Latency,
                fallbacks: vec![TargetRequest::DedicatedCpu { min: 1, prefer: 1 }],
            },
            #[cfg(feature = "arch-kokoro")]
            TtsSettings::Kokoro { .. } => {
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
            #[cfg(feature = "arch-chatterbox")]
            TtsSettings::Chatterbox { .. } => {
                // Chatterbox runs four ONNX sessions in series per
                // synth call (the LM dominates wall-time). Same
                // shared-CPU policy as Kokoro — soak the host while
                // synth is in flight.
                let total = host.cpu_topology.logical_cpus.max(1);
                WorkloadPreference {
                    workload: WorkloadKind::Tts,
                    qos: QosClass::Latency,
                    fallbacks: vec![TargetRequest::SharedCpu { threads: total }],
                }
            }
            #[cfg(feature = "arch-chatterbox-mtl")]
            TtsSettings::ChatterboxMultilingual { .. } => {
                // Same four-ONNX-session shape as Turbo (just with a
                // 30-layer LM instead of 24). Identical shared-CPU
                // policy.
                let total = host.cpu_topology.logical_cpus.max(1);
                WorkloadPreference {
                    workload: WorkloadKind::Tts,
                    qos: QosClass::Latency,
                    fallbacks: vec![TargetRequest::SharedCpu { threads: total }],
                }
            }
            #[cfg(feature = "arch-qwen3-tts")]
            TtsSettings::Qwen3Tts { .. } => {
                // Qwen3-TTS runs *nine* ONNX sessions in series per
                // synth call (the Talker LM step + the Local Talker
                // depth pass dominate). Same shared-CPU policy as
                // Chatterbox / Kokoro — soak the host while synth is
                // in flight.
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
        #[allow(unused_variables)] alloc: &crate::host::Allocation,
    ) -> Result<()> {
        match self {
            TtsSettings::Sine { .. } => Ok(()),
            #[cfg(feature = "arch-piper")]
            TtsSettings::Piper { .. } => Ok(()),
            #[cfg(feature = "arch-kokoro")]
            TtsSettings::Kokoro {
                intra_op_threads, ..
            } => {
                use crate::host::ComputeTargetId;
                let ComputeTargetId::CpuCores { ids, .. } = &alloc.target;
                *intra_op_threads = Some(ids.len().max(1));
                Ok(())
            }
            #[cfg(feature = "arch-chatterbox")]
            TtsSettings::Chatterbox {
                intra_op_threads, ..
            } => {
                use crate::host::ComputeTargetId;
                let ComputeTargetId::CpuCores { ids, .. } = &alloc.target;
                *intra_op_threads = Some(ids.len().max(1));
                Ok(())
            }
            #[cfg(feature = "arch-chatterbox-mtl")]
            TtsSettings::ChatterboxMultilingual {
                intra_op_threads, ..
            } => {
                use crate::host::ComputeTargetId;
                let ComputeTargetId::CpuCores { ids, .. } = &alloc.target;
                // Same autoregressive-loop pattern as Qwen3-TTS —
                // ORT's intra-op parallelism saturates around 4–8
                // threads on Apple Silicon for per-token forward
                // passes, and synchronisation overhead past that
                // exceeds the compute it saves. MTL's language_model
                // is also significantly heavier than Turbo's (~2 GB
                // of weights vs Turbo's ~1 GB) because of the
                // multilingual coverage, so the per-step compute is
                // already the bottleneck — letting ORT spawn 18
                // threads against it just adds context-switch cost.
                // Cap at 8.
                *intra_op_threads = Some(ids.len().clamp(1, 8));
                Ok(())
            }
            #[cfg(feature = "arch-qwen3-tts")]
            TtsSettings::Qwen3Tts {
                intra_op_threads, ..
            } => {
                use crate::host::ComputeTargetId;
                let ComputeTargetId::CpuCores { ids, .. } = &alloc.target;
                // Qwen3-TTS is autoregressive — the model runs many
                // small per-token forward passes (one talker_step per
                // text token, 14 local_steps per audio frame). For
                // this many small ops, ORT's intra-op parallelism
                // saturates around 4–8 threads on Apple Silicon; past
                // that, the synchronisation cost between threads
                // dominates the ~25 ms-per-step compute and total
                // time goes UP. Upstream's reference uses 4 threads
                // by default. Cap at 8 — gives some headroom on
                // larger sessions (talker_prefill processes 9
                // tokens at once) without thrashing the autoregressive
                // hot loop.
                *intra_op_threads = Some(ids.len().clamp(1, 8));
                Ok(())
            }
        }
    }

    pub fn build(
        &self,
        resolver: &ModelResolver,
        models: &ModelsSettings,
    ) -> Result<TtsBackend> {
        #[cfg(not(any(
            feature = "arch-piper",
            feature = "arch-kokoro",
            feature = "arch-chatterbox",
            feature = "arch-chatterbox-mtl",
            feature = "arch-qwen3-tts"
        )))]
        let _ = (resolver, models);
        match self {
            TtsSettings::Sine { sample_rate } => Ok(TtsBackend::Sine(SineToneTts::new(*sample_rate))),
            #[cfg(feature = "arch-piper")]
            TtsSettings::Piper {
                model,
                voice: _voice,
                length_scale,
                noise_scale,
                noise_w,
            } => {
                let model_path = resolve_model_path(resolver, model.as_deref(), &models.tts_piper_voice)?;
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
            TtsSettings::Kokoro {
                model,
                voices_dir,
                voice,
                speed,
                british_english,
                max_phrase_chars,
                intra_op_threads,
            } => {
                let model_path = resolve_model_path(resolver, model.as_deref(), &models.tts_kokoro)?;
                let voices_resolved = match voices_dir {
                    Some(d) => Some(resolver.resolve(&d.to_string_lossy())?),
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
            #[cfg(feature = "arch-chatterbox")]
            TtsSettings::Chatterbox {
                model_dir,
                voice_reference,
                repetition_penalty,
                max_new_tokens,
                max_phrase_chars,
                intra_op_threads,
            } => {
                let model_dir = resolve_model_path(
                    resolver,
                    model_dir.as_deref(),
                    &models.tts_chatterbox,
                )?;
                let voice = voice_reference.clone().ok_or_else(|| {
                    anyhow::anyhow!(
                        "TtsSettings::Chatterbox requires a voice_reference; \
                         construct one via VoiceReference::load_wav(...)"
                    )
                })?;
                let cfg = ChatterboxConfig {
                    model_dir,
                    voice_reference: voice,
                    repetition_penalty: *repetition_penalty,
                    max_new_tokens: *max_new_tokens,
                    intra_op_threads: *intra_op_threads,
                    max_phrase_chars: *max_phrase_chars,
                };
                let engine = ChatterboxTts::new(cfg)?;
                Ok(TtsBackend::Chatterbox(Box::new(engine)))
            }
            #[cfg(feature = "arch-chatterbox-mtl")]
            TtsSettings::ChatterboxMultilingual {
                model_dir,
                voice_reference,
                language,
                max_new_tokens,
                repetition_penalty,
                max_phrase_chars,
                intra_op_threads,
            } => {
                let model_dir = resolve_model_path(
                    resolver,
                    model_dir.as_deref(),
                    &models.tts_chatterbox_mtl,
                )?;
                let voice = voice_reference.clone().ok_or_else(|| {
                    anyhow::anyhow!(
                        "TtsSettings::ChatterboxMultilingual requires a voice_reference; \
                         construct one via VoiceReference::load_wav(...)"
                    )
                })?;
                let cfg = ChatterboxMtlConfig {
                    model_dir,
                    voice_reference: voice,
                    language: language.clone(),
                    max_new_tokens: *max_new_tokens,
                    repetition_penalty: *repetition_penalty,
                    exaggeration:
                        crate::inference::architectures::chatterbox_mtl::DEFAULT_EXAGGERATION,
                    max_phrase_chars: *max_phrase_chars,
                    intra_op_threads: *intra_op_threads,
                };
                let engine = ChatterboxMtlTts::new(cfg)?;
                Ok(TtsBackend::ChatterboxMultilingual(Box::new(engine)))
            }
            #[cfg(feature = "arch-qwen3-tts")]
            TtsSettings::Qwen3Tts {
                model_dir,
                voice_reference,
                language,
                max_new_tokens,
                repetition_penalty,
                max_phrase_chars,
                intra_op_threads,
            } => {
                let model_dir = resolve_model_path(
                    resolver,
                    model_dir.as_deref(),
                    &models.tts_qwen3_tts,
                )?;
                let voice = voice_reference.clone().ok_or_else(|| {
                    anyhow::anyhow!(
                        "TtsSettings::Qwen3Tts requires a voice_reference; \
                         construct one via VoiceReference::load_wav(...)"
                    )
                })?;
                let cfg = Qwen3TtsConfig {
                    model_dir,
                    voice_reference: voice,
                    language: language.clone(),
                    max_new_tokens: *max_new_tokens,
                    repetition_penalty: *repetition_penalty,
                    repetition_window:
                        crate::inference::architectures::qwen3_tts::DEFAULT_REPETITION_WINDOW,
                    temperature:
                        crate::inference::architectures::qwen3_tts::DEFAULT_TEMPERATURE,
                    top_p: crate::inference::architectures::qwen3_tts::DEFAULT_TOP_P,
                    top_k: crate::inference::architectures::qwen3_tts::DEFAULT_TOP_K,
                    seed: None,
                    max_phrase_chars: *max_phrase_chars,
                    intra_op_threads: *intra_op_threads,
                };
                let engine = Qwen3TtsEngine::new(cfg)?;
                Ok(TtsBackend::Qwen3Tts(Box::new(engine)))
            }
        }
    }
}

impl Default for TtsSettings {
    fn default() -> Self {
        TtsSettings::Sine {
            sample_rate: 48_000,
        }
    }
}

/// Resolve an optional explicit model path; fall back to the
/// `ModelsSettings` default when `None`.
#[cfg(any(
    feature = "arch-piper",
    feature = "arch-kokoro",
    feature = "arch-chatterbox",
    feature = "arch-chatterbox-mtl",
    feature = "arch-qwen3-tts"
))]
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

pub fn default_tts_for_platform() -> TtsSettings {
    TtsSettings::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sine_choice_builds() {
        let s = TtsSettings::Sine {
            sample_rate: 24_000,
        };
        let backend = s
            .build(&ModelResolver::empty(), &ModelsSettings::default())
            .unwrap();
        assert_eq!(backend.sample_rate(), 24_000);
    }

    #[test]
    #[cfg(feature = "arch-piper")]
    fn piper_choice_fails_cleanly_when_model_is_missing() {
        let s = TtsSettings::Piper {
            model: Some(PathBuf::from("definitely-not-a-real-voice.onnx")),
            voice: None,
            length_scale: 1.0,
            noise_scale: 0.667,
            noise_w: 0.8,
        };
        let err = s
            .build(&ModelResolver::empty(), &ModelsSettings::default())
            .err()
            .expect("expected an error for a missing piper model");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("not found") || msg.contains("does not exist"),
            "unexpected error message: {msg}"
        );
    }
}
