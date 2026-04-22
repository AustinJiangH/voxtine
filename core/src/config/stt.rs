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
use crate::inference::stt_whisper_cpp::WhisperEngine;

#[cfg(feature = "stt-whisper-onnx")]
use crate::inference::stt_whisper_onnx::WhisperOnnxEngine;

pub enum SttBackend {
    /// Stub that returns a canned transcript. For smoke tests and
    /// CI without a model file.
    Mock { text: String },
    /// whisper.cpp via `whisper-rs`. Gated behind `stt-whisper-cpp`
    /// because it statically links ggml.
    #[cfg(feature = "stt-whisper-cpp")]
    WhisperCpp(WhisperEngine),
    /// Whisper on the ONNX Runtime. Gated behind `stt-whisper-onnx`.
    /// Currently a skeleton — see
    /// [`crate::inference::stt_whisper_onnx`].
    #[cfg(feature = "stt-whisper-onnx")]
    WhisperOnnx(WhisperOnnxEngine),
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
    /// Currently a skeleton; `initial_prompt` is parsed but ignored
    /// until the decoder loop lands.
    #[cfg(feature = "stt-whisper-onnx")]
    WhisperOnnx {
        /// Model key passed through [`ModelResolver`] to find the ONNX
        /// file(s). A real implementation resolves to a directory
        /// containing the encoder + decoder splits.
        model: String,
        sample_rate: u32,
        /// Accepted for forward compatibility — ORT device selection
        /// happens via the shared `ort` environment, not per engine.
        use_gpu: bool,
        initial_prompt: Option<String>,
    },
}

impl SttChoice {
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
            } => {
                // Route the model name through the resolver for parity
                // with the whisper.cpp branch, but don't fail on an
                // unresolved path: the skeleton doesn't load a model
                // yet and erroring here would gate every default test
                // on a real ONNX file.
                let resolved = resolver
                    .resolve(model)
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_else(|_| model.clone());
                let engine = WhisperOnnxEngine::new(SttConfig {
                    model_path: resolved,
                    sample_rate: *sample_rate,
                    use_gpu: *use_gpu,
                    initial_prompt: initial_prompt.clone(),
                })?;
                Ok(SttBackend::WhisperOnnx(engine))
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
            use_gpu: false,
            initial_prompt: None,
        };
        assert!(choice.build(&ModelResolver::empty()).is_err());
    }

    #[cfg(feature = "stt-whisper-onnx")]
    #[test]
    fn whisper_onnx_choice_builds_even_without_model_in_skeleton_mode() {
        // Skeleton accepts any path; real impl will mirror the
        // whisper-cpp behaviour above (hard fail on missing file).
        let choice = SttChoice::WhisperOnnx {
            model: "nonexistent-skeleton.onnx".into(),
            sample_rate: 16_000,
            use_gpu: false,
            initial_prompt: None,
        };
        let mut backend = choice.build(&ModelResolver::empty()).unwrap();
        let t = backend.transcribe(true).unwrap();
        assert_eq!(t.text, "");
        assert!(t.is_final);
    }

    #[cfg(feature = "stt-whisper-onnx")]
    #[test]
    fn whisper_onnx_choice_rejects_zero_sample_rate() {
        let choice = SttChoice::WhisperOnnx {
            model: "any.onnx".into(),
            sample_rate: 0,
            use_gpu: false,
            initial_prompt: None,
        };
        assert!(choice.build(&ModelResolver::empty()).is_err());
    }
}
