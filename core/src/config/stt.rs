//! STT backend selection.
//!
//! Two real backends live behind Cargo features:
//!
//! * `stt-whisper-onnx` (default) — [`SttChoice::WhisperOnnx`] /
//!   [`SttBackend::WhisperOnnx`]. Runs on `ort`. Safe to combine with
//!   `llm-llama-cpp`.
//! * `stt-whisper-cpp` (opt-in) — [`SttChoice::WhisperCpp`] /
//!   [`SttBackend::WhisperCpp`]. Runs on whisper.cpp via `whisper-rs`.
//!   Statically links ggml; cannot coexist with `llm-llama-cpp` in the
//!   same binary.
//!
//! The [`SttChoice::Mock`] variant is always available for tests and
//! for CI runs that don't want a model file on disk.

use crate::config::resolver::ModelResolver;
use crate::inference::stt::{SttProvider, Transcript};
use crate::media::AudioFrame;
use anyhow::Result;

#[cfg(any(feature = "stt-whisper-cpp", feature = "stt-whisper-onnx"))]
use crate::inference::stt::SttConfig;

#[cfg(feature = "stt-whisper-cpp")]
use crate::inference::stt::whisper_cpp::WhisperEngine;

#[cfg(feature = "stt-whisper-onnx")]
use crate::inference::stt::whisper_onnx::WhisperOnnxEngine;

pub enum SttBackend {
    /// Stub that returns a canned transcript. For smoke tests and
    /// CI without a model file.
    Mock { text: String },
    /// whisper.cpp via `whisper-rs`. Gated behind `stt-whisper-cpp`
    /// because it statically links ggml.
    #[cfg(feature = "stt-whisper-cpp")]
    WhisperCpp(WhisperEngine),
    /// Whisper on the ONNX Runtime. Gated behind `stt-whisper-onnx`.
    /// Boxed because `WhisperOnnxEngine` carries two `ort::Session`s
    /// plus a tokenizer plus cached filterbank/window buffers — the
    /// inline size would dominate every `SttBackend` (`Mock`
    /// especially), so we heap-allocate it.
    #[cfg(feature = "stt-whisper-onnx")]
    WhisperOnnx(Box<WhisperOnnxEngine>),
}

impl SttProvider for SttBackend {
    fn push_audio(&mut self, frame: &AudioFrame) {
        // `frame` is only consumed by the real backends; under
        // --no-default-features (neither whisper feature on) the Mock
        // arm is the only one and the parameter is unused.
        #[cfg(not(any(feature = "stt-whisper-cpp", feature = "stt-whisper-onnx")))]
        let _ = frame;
        match self {
            SttBackend::Mock { .. } => {}
            #[cfg(feature = "stt-whisper-cpp")]
            SttBackend::WhisperCpp(w) => w.push_audio(frame),
            #[cfg(feature = "stt-whisper-onnx")]
            SttBackend::WhisperOnnx(w) => w.push_audio(frame),
        }
    }
    fn clear_buffer(&mut self) {
        match self {
            SttBackend::Mock { .. } => {}
            #[cfg(feature = "stt-whisper-cpp")]
            SttBackend::WhisperCpp(w) => w.clear_buffer(),
            #[cfg(feature = "stt-whisper-onnx")]
            SttBackend::WhisperOnnx(w) => w.clear_buffer(),
        }
    }
    fn set_start_offset(&mut self) {
        match self {
            SttBackend::Mock { .. } => {}
            #[cfg(feature = "stt-whisper-cpp")]
            SttBackend::WhisperCpp(w) => w.set_start_offset(),
            #[cfg(feature = "stt-whisper-onnx")]
            SttBackend::WhisperOnnx(w) => w.set_start_offset(),
        }
    }
    fn transcribe(&mut self, is_final: bool) -> Result<Transcript> {
        match self {
            SttBackend::Mock { text } => Ok(Transcript::now(text.clone(), is_final)),
            #[cfg(feature = "stt-whisper-cpp")]
            SttBackend::WhisperCpp(w) => w.transcribe(is_final),
            #[cfg(feature = "stt-whisper-onnx")]
            SttBackend::WhisperOnnx(w) => w.transcribe(is_final),
        }
    }
}

#[derive(Debug, Clone)]
pub enum SttChoice {
    Mock {
        text: String,
    },
    /// whisper.cpp (via `whisper-rs`). Gated behind `stt-whisper-cpp`
    /// — requires a GGUF / ggml Whisper file.
    #[cfg(feature = "stt-whisper-cpp")]
    WhisperCpp {
        model: String,
        sample_rate: u32,
        use_gpu: bool,
        initial_prompt: Option<String>,
    },
    /// Whisper on ONNX Runtime. Gated behind `stt-whisper-onnx`.
    /// Resolves to a directory containing the encoder + decoder ONNX
    /// files and `tokenizer.json`. `initial_prompt` doubles as a
    /// language hint: a leading `lang=xx` (e.g. `"lang=en please"`)
    /// selects the Whisper language token; otherwise defaults to
    /// English.
    #[cfg(feature = "stt-whisper-onnx")]
    WhisperOnnx {
        /// Model key passed through [`ModelResolver`] to find the ONNX
        /// directory.
        model: String,
        sample_rate: u32,
        /// Accepted for forward compatibility — ORT device selection
        /// happens via the shared `ort` environment, not per engine.
        use_gpu: bool,
        initial_prompt: Option<String>,
        /// Cap ORT's intra-op pool. `None` = library default. Wired
        /// by `runtime::ResourceAllocator` via `apply_allocation`.
        intra_op_threads: Option<usize>,
        /// Whether to register GPU EPs for the Whisper sessions.
        /// Wired by `apply_allocation`. `false` = pure-CPU even on
        /// GPU-enabled builds.
        use_gpu_ep: bool,
    },
}

impl SttChoice {
    /// Default hardware preference. Whisper-ONNX likes 2 cores —
    /// the encoder is the heavy step, fits well in two-thread intra-
    /// op parallelism without GPU dispatch overhead.
    pub fn default_preference(
        &self,
        host: &crate::runtime::HostInventory,
    ) -> crate::runtime::WorkloadPreference {
        use crate::runtime::{
            DmlTargetOpts, QosClass, TargetRequest, WorkloadKind, WorkloadPreference,
        };
        match self {
            SttChoice::Mock { .. } => {
                WorkloadPreference::pinned_cpu(WorkloadKind::Stt, 1)
            }
            #[cfg(feature = "stt-whisper-cpp")]
            SttChoice::WhisperCpp { .. } => WorkloadPreference {
                workload: WorkloadKind::Stt,
                qos: QosClass::Latency,
                fallbacks: vec![TargetRequest::DedicatedCpu { min: 1, prefer: 2 }],
            },
            #[cfg(feature = "stt-whisper-onnx")]
            SttChoice::WhisperOnnx { .. } => {
                let total = host.cpu_topology.allocatable_ids.len();
                let prefer = if total >= 6 { 2 } else { 1 };
                WorkloadPreference {
                    workload: WorkloadKind::Stt,
                    qos: QosClass::Latency,
                    fallbacks: vec![
                        TargetRequest::DirectMl {
                            ordinal: None,
                            opts: DmlTargetOpts {
                                serialise_run: true,
                            },
                        },
                        TargetRequest::DedicatedCpu { min: 1, prefer },
                    ],
                }
            }
        }
    }

    /// Mutate this choice's config. For Whisper-ONNX: stores the
    /// CPU-allotted thread count on the `intra_op_threads` field,
    /// read at session-build time.
    pub fn apply_allocation(
        &mut self,
        alloc: &crate::runtime::Allocation,
    ) -> Result<()> {
        match self {
            SttChoice::Mock { .. } => Ok(()),
            #[cfg(feature = "stt-whisper-cpp")]
            SttChoice::WhisperCpp { .. } => Ok(()),
            #[cfg(feature = "stt-whisper-onnx")]
            SttChoice::WhisperOnnx {
                intra_op_threads,
                use_gpu_ep,
                ..
            } => {
                use crate::runtime::ComputeTargetId;
                match &alloc.target {
                    ComputeTargetId::CpuCores { ids, .. } => {
                        *intra_op_threads = Some(ids.len().max(1));
                        *use_gpu_ep = false;
                    }
                    _ => {
                        *use_gpu_ep = true;
                    }
                }
                Ok(())
            }
        }
    }

    pub fn build(&self, resolver: &ModelResolver) -> Result<SttBackend> {
        // `resolver` is only consulted by feature-gated real backends;
        // silence the warning under --no-default-features where only
        // the Mock arm survives.
        #[cfg(not(any(feature = "stt-whisper-cpp", feature = "stt-whisper-onnx")))]
        let _ = resolver;
        match self {
            SttChoice::Mock { text } => Ok(SttBackend::Mock { text: text.clone() }),
            #[cfg(feature = "stt-whisper-cpp")]
            SttChoice::WhisperCpp {
                model,
                sample_rate,
                use_gpu,
                initial_prompt,
            } => {
                let path = resolver.resolve(model)?;
                let engine = WhisperEngine::new(SttConfig {
                    model_path: path.to_string_lossy().into_owned(),
                    sample_rate: *sample_rate,
                    use_gpu: *use_gpu,
                    initial_prompt: initial_prompt.clone(),
                })?;
                Ok(SttBackend::WhisperCpp(engine))
            }
            #[cfg(feature = "stt-whisper-onnx")]
            SttChoice::WhisperOnnx {
                model,
                sample_rate,
                use_gpu,
                initial_prompt,
                intra_op_threads,
                use_gpu_ep,
            } => {
                let resolved = resolver.resolve(model)?;
                let engine = WhisperOnnxEngine::new(SttConfig {
                    model_path: resolved.to_string_lossy().into_owned(),
                    sample_rate: *sample_rate,
                    use_gpu: *use_gpu,
                    initial_prompt: initial_prompt.clone(),
                    intra_op_threads: *intra_op_threads,
                    use_gpu_ep: *use_gpu_ep,
                })?;
                Ok(SttBackend::WhisperOnnx(Box::new(engine)))
            }
        }
    }
}

impl Default for SttChoice {
    fn default() -> Self {
        SttChoice::Mock {
            text: "hello".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_choice_builds_mock_backend() {
        let choice = SttChoice::Mock { text: "hi".into() };
        let mut backend = choice.build(&ModelResolver::empty()).unwrap();
        let t = backend.transcribe(true).unwrap();
        assert_eq!(t.text, "hi");
    }

    #[cfg(feature = "stt-whisper-cpp")]
    #[test]
    fn whisper_cpp_choice_errors_without_model() {
        let choice = SttChoice::WhisperCpp {
            model: "nonexistent.bin".into(),
            sample_rate: 16_000,
            use_gpu: false, intra_op_threads: None, use_gpu_ep: false,
            initial_prompt: None,
        };
        assert!(choice.build(&ModelResolver::empty()).is_err());
    }

    #[cfg(feature = "stt-whisper-onnx")]
    #[test]
    fn whisper_onnx_choice_errors_without_model() {
        // With the real encoder/decoder wired up we now match the
        // whisper-cpp path: missing model directory -> hard error at
        // engine construction, rather than silently returning empty
        // transcripts. (Was previously a skeleton-mode no-op.)
        let choice = SttChoice::WhisperOnnx {
            model: "nonexistent-onnx-dir".into(),
            sample_rate: 16_000,
            use_gpu: false, intra_op_threads: None, use_gpu_ep: false,
            initial_prompt: None,
        };
        assert!(choice.build(&ModelResolver::empty()).is_err());
    }

    #[cfg(feature = "stt-whisper-onnx")]
    #[test]
    fn whisper_onnx_choice_rejects_zero_sample_rate() {
        let choice = SttChoice::WhisperOnnx {
            model: "any.onnx".into(),
            sample_rate: 0,
            use_gpu: false, intra_op_threads: None, use_gpu_ep: false,
            initial_prompt: None,
        };
        assert!(choice.build(&ModelResolver::empty()).is_err());
    }
}
