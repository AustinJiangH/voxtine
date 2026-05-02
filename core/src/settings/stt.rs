//! STT backend selection.
//!
//! Two real backends live behind Cargo features:
//!
//! * `arch-whisper-onnx` (default) — [`SttSettings::WhisperOnnx`] /
//!   [`SttBackend::WhisperOnnx`]. Runs on `ort`. Safe to combine with
//!   `arch-llama-cpp`.
//! * `arch-whisper-cpp` (opt-in) — [`SttSettings::WhisperCpp`] /
//!   [`SttBackend::WhisperCpp`]. Runs on whisper.cpp via `whisper-rs`.
//!   Statically links ggml; cannot coexist with `arch-llama-cpp` in the
//!   same binary.
//!
//! The [`SttSettings::Mock`] variant is always available for tests and
//! for CI runs that don't want a model file on disk.

use crate::inference::traits::{SttProvider, Transcript};
use crate::media::AudioFrame;
use crate::settings::resolver::ModelResolver;
use crate::settings::ModelsSettings;
use anyhow::Result;
use std::path::PathBuf;

#[cfg(any(feature = "arch-whisper-cpp", feature = "arch-whisper-onnx"))]
use crate::inference::traits::SttConfig;

#[cfg(feature = "arch-whisper-cpp")]
use crate::inference::architectures::whisper::runtime_cpp::WhisperEngine;

#[cfg(feature = "arch-whisper-onnx")]
use crate::inference::architectures::whisper::runtime_onnx::WhisperOnnxEngine;

pub enum SttBackend {
    /// Stub that returns a canned transcript. For smoke tests and
    /// CI without a model file.
    Mock { text: String },
    /// whisper.cpp via `whisper-rs`. Gated behind `arch-whisper-cpp`
    /// because it statically links ggml.
    #[cfg(feature = "arch-whisper-cpp")]
    WhisperCpp(WhisperEngine),
    /// Whisper on the ONNX Runtime. Gated behind `arch-whisper-onnx`.
    /// Boxed because `WhisperOnnxEngine` carries two `ort::Session`s
    /// plus a tokenizer plus cached filterbank/window buffers — the
    /// inline size would dominate every `SttBackend` (`Mock`
    /// especially), so we heap-allocate it.
    #[cfg(feature = "arch-whisper-onnx")]
    WhisperOnnx(Box<WhisperOnnxEngine>),
}

impl SttProvider for SttBackend {
    fn push_audio(&mut self, frame: &AudioFrame) {
        // `frame` is only consumed by the real backends; under
        // --no-default-features (neither whisper feature on) the Mock
        // arm is the only one and the parameter is unused.
        #[cfg(not(any(feature = "arch-whisper-cpp", feature = "arch-whisper-onnx")))]
        let _ = frame;
        match self {
            SttBackend::Mock { .. } => {}
            #[cfg(feature = "arch-whisper-cpp")]
            SttBackend::WhisperCpp(w) => w.push_audio(frame),
            #[cfg(feature = "arch-whisper-onnx")]
            SttBackend::WhisperOnnx(w) => w.push_audio(frame),
        }
    }
    fn clear_buffer(&mut self) {
        match self {
            SttBackend::Mock { .. } => {}
            #[cfg(feature = "arch-whisper-cpp")]
            SttBackend::WhisperCpp(w) => w.clear_buffer(),
            #[cfg(feature = "arch-whisper-onnx")]
            SttBackend::WhisperOnnx(w) => w.clear_buffer(),
        }
    }
    fn set_start_offset(&mut self) {
        match self {
            SttBackend::Mock { .. } => {}
            #[cfg(feature = "arch-whisper-cpp")]
            SttBackend::WhisperCpp(w) => w.set_start_offset(),
            #[cfg(feature = "arch-whisper-onnx")]
            SttBackend::WhisperOnnx(w) => w.set_start_offset(),
        }
    }
    fn transcribe(&mut self, is_final: bool) -> Result<Transcript> {
        match self {
            SttBackend::Mock { text } => Ok(Transcript::now(text.clone(), is_final)),
            #[cfg(feature = "arch-whisper-cpp")]
            SttBackend::WhisperCpp(w) => w.transcribe(is_final),
            #[cfg(feature = "arch-whisper-onnx")]
            SttBackend::WhisperOnnx(w) => w.transcribe(is_final),
        }
    }
}

#[derive(Debug, Clone)]
pub enum SttSettings {
    Mock {
        text: String,
    },
    /// whisper.cpp (via `whisper-rs`). Gated behind `arch-whisper-cpp`
    /// — requires a GGUF / ggml Whisper file. `model: None` falls back
    /// to [`ModelsSettings::stt_whisper_dir`].
    #[cfg(feature = "arch-whisper-cpp")]
    WhisperCpp {
        model: Option<PathBuf>,
        sample_rate: u32,
        use_gpu: bool,
        initial_prompt: Option<String>,
    },
    /// Whisper on ONNX Runtime. Gated behind `arch-whisper-onnx`.
    /// Resolves to a directory containing the encoder + decoder ONNX
    /// files and `tokenizer.json`. `initial_prompt` doubles as a
    /// language hint: a leading `lang=xx` (e.g. `"lang=en please"`)
    /// selects the Whisper language token; otherwise defaults to
    /// English. `model: None` falls back to
    /// [`ModelsSettings::stt_whisper_dir`].
    #[cfg(feature = "arch-whisper-onnx")]
    WhisperOnnx {
        model: Option<PathBuf>,
        sample_rate: u32,
        use_gpu: bool,
        initial_prompt: Option<String>,
        /// Cap ORT's intra-op pool. `None` = library default. Wired
        /// by `runtime::ResourceAllocator` via `apply_allocation`.
        intra_op_threads: Option<usize>,
        /// Force-skip CoreML EP attachment on macOS. See
        /// [`crate::inference::traits::SttConfig::disable_coreml`].
        /// Default false (CoreML on when `use_gpu` is also true).
        disable_coreml: bool,
    },
}

impl SttSettings {
    /// Default hardware preference. Whisper-ONNX likes 2 cores —
    /// the encoder is the heavy step, fits well in two-thread intra-
    /// op parallelism without GPU dispatch overhead.
    pub fn default_preference(
        &self,
        host: &crate::host::HostInventory,
    ) -> crate::host::WorkloadPreference {
        use crate::host::{
            QosClass, TargetRequest, WorkloadKind, WorkloadPreference,
        };
        match self {
            SttSettings::Mock { .. } => {
                WorkloadPreference::pinned_cpu(WorkloadKind::Stt, 1)
            }
            #[cfg(feature = "arch-whisper-cpp")]
            SttSettings::WhisperCpp { .. } => WorkloadPreference {
                workload: WorkloadKind::Stt,
                qos: QosClass::Latency,
                fallbacks: vec![TargetRequest::DedicatedCpu { min: 1, prefer: 2 }],
            },
            #[cfg(feature = "arch-whisper-onnx")]
            SttSettings::WhisperOnnx { .. } => {
                // STT is the user-perceived first wait (speech ends
                // → transcription → LLM). Burn every available core
                // for the ~1.5 s it runs. Use SharedCpu (no
                // partition consumption) since LLM/TTS aren't
                // active during STT.
                let total = host.cpu_topology.logical_cpus.max(1);
                WorkloadPreference {
                    workload: WorkloadKind::Stt,
                    qos: QosClass::Latency,
                    fallbacks: vec![TargetRequest::SharedCpu { threads: total }],
                }
            }
        }
    }

    pub fn apply_allocation(
        &mut self,
        alloc: &crate::host::Allocation,
    ) -> Result<()> {
        match self {
            SttSettings::Mock { .. } => Ok(()),
            #[cfg(feature = "arch-whisper-cpp")]
            SttSettings::WhisperCpp { .. } => Ok(()),
            #[cfg(feature = "arch-whisper-onnx")]
            SttSettings::WhisperOnnx {
                intra_op_threads,
                ..
            } => {
                use crate::host::ComputeTargetId;
                let ComputeTargetId::CpuCores { ids, .. } = &alloc.target;
                *intra_op_threads = Some(ids.len().max(1));
                Ok(())
            }
        }
    }

    pub fn build(
        &self,
        resolver: &ModelResolver,
        models: &ModelsSettings,
    ) -> Result<SttBackend> {
        // `resolver` and `models` are only consulted by feature-gated
        // real backends; silence the warning under
        // --no-default-features where only the Mock arm survives.
        #[cfg(not(any(feature = "arch-whisper-cpp", feature = "arch-whisper-onnx")))]
        let _ = (resolver, models);
        match self {
            SttSettings::Mock { text } => Ok(SttBackend::Mock { text: text.clone() }),
            #[cfg(feature = "arch-whisper-cpp")]
            SttSettings::WhisperCpp {
                model,
                sample_rate,
                use_gpu,
                initial_prompt,
            } => {
                // GGML format: a single `.bin` file. Distinct from
                // the ONNX-Whisper `stt_whisper_dir` (which is a
                // directory of three+ ONNX files).
                let path = resolve_model_path(resolver, model.as_deref(), &models.stt_whisper_ggml)?;
                let engine = WhisperEngine::new(SttConfig {
                    model_path: path.to_string_lossy().into_owned(),
                    sample_rate: *sample_rate,
                    use_gpu: *use_gpu,
                    initial_prompt: initial_prompt.clone(),
                    // intra_op_threads is an ORT-specific knob; the
                    // whisper.cpp backend uses its own per-call
                    // `n_threads` (set inside `runtime_cpp.rs::transcribe`
                    // based on `is_final`). Pass None so the field is
                    // populated but unused on this path.
                    intra_op_threads: None,
                    // disable_coreml is honoured only by the
                    // ORT/Whisper-ONNX backend on macOS — irrelevant
                    // here. Ignored.
                    disable_coreml: false,
                })?;
                Ok(SttBackend::WhisperCpp(engine))
            }
            #[cfg(feature = "arch-whisper-onnx")]
            SttSettings::WhisperOnnx {
                model,
                sample_rate,
                use_gpu,
                initial_prompt,
                intra_op_threads,
                disable_coreml,
            } => {
                let resolved = resolve_model_path(resolver, model.as_deref(), &models.stt_whisper_dir)?;
                let engine = WhisperOnnxEngine::new(SttConfig {
                    model_path: resolved.to_string_lossy().into_owned(),
                    sample_rate: *sample_rate,
                    use_gpu: *use_gpu,
                    initial_prompt: initial_prompt.clone(),
                    intra_op_threads: *intra_op_threads,
                    disable_coreml: *disable_coreml,
                })?;
                Ok(SttBackend::WhisperOnnx(Box::new(engine)))
            }
        }
    }
}

impl Default for SttSettings {
    fn default() -> Self {
        SttSettings::Mock {
            text: "hello".into(),
        }
    }
}

/// Resolve an optional explicit model path; fall back to the
/// `ModelsSettings` default when `None`.
#[cfg(any(feature = "arch-whisper-cpp", feature = "arch-whisper-onnx"))]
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
    fn mock_choice_builds_mock_backend() {
        let s = SttSettings::Mock { text: "hi".into() };
        let mut backend = s
            .build(&ModelResolver::empty(), &ModelsSettings::default())
            .unwrap();
        let t = backend.transcribe(true).unwrap();
        assert_eq!(t.text, "hi");
    }

    #[cfg(feature = "arch-whisper-cpp")]
    #[test]
    fn whisper_cpp_choice_errors_without_model() {
        let s = SttSettings::WhisperCpp {
            model: Some(PathBuf::from("nonexistent.bin")),
            sample_rate: 16_000,
            use_gpu: false,
            initial_prompt: None,
        };
        assert!(s.build(&ModelResolver::empty(), &ModelsSettings::default()).is_err());
    }

    #[cfg(feature = "arch-whisper-onnx")]
    #[test]
    fn whisper_onnx_choice_errors_without_model() {
        // With the real encoder/decoder wired up we now match the
        // whisper-cpp path: missing model directory -> hard error at
        // engine construction, rather than silently returning empty
        // transcripts. (Was previously a skeleton-mode no-op.)
        let s = SttSettings::WhisperOnnx {
            model: Some(PathBuf::from("nonexistent-onnx-dir")),
            sample_rate: 16_000,
            use_gpu: false,
            initial_prompt: None,
            intra_op_threads: None,
            disable_coreml: false,
        };
        assert!(s.build(&ModelResolver::empty(), &ModelsSettings::default()).is_err());
    }

    #[cfg(feature = "arch-whisper-onnx")]
    #[test]
    fn whisper_onnx_choice_rejects_zero_sample_rate() {
        let s = SttSettings::WhisperOnnx {
            model: Some(PathBuf::from("any.onnx")),
            sample_rate: 0,
            use_gpu: false,
            initial_prompt: None,
            intra_op_threads: None,
            disable_coreml: false,
        };
        assert!(s.build(&ModelResolver::empty(), &ModelsSettings::default()).is_err());
    }
}
