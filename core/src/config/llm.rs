//! LLM backend selection.
//!
//! Today only the mock backend exists. Real backends (llama.cpp, MLX,
//! OpenVINO) add their own variants gated by Cargo features —
//! placeholder variants live in this file so downstream code can
//! pattern-match exhaustively from day one. The placeholder variants
//! are empty on builds without the feature.

use crate::config::resolver::ModelResolver;
use crate::inference::llm::{
    Capabilities, GenerationRequest, LlmConfig, LlmEvent, LlmProvider, MistralEngine,
};
use anyhow::Result;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use tokio::sync::mpsc;

pub enum LlmBackend {
    Mock(MistralEngine),
    // Real backends add variants here as they ship. Each is gated by
    // its Cargo feature so the binary only links what it needs:
    //   #[cfg(feature = "llm-llama-cpp")] LlamaCpp(LlamaCppEngine),
    //   #[cfg(feature = "llm-mlx")]       Mlx(MlxEngine),
    //   #[cfg(feature = "llm-openvino")]  OpenVino(OpenVinoEngine),
}

impl LlmProvider for LlmBackend {
    fn capabilities(&self) -> Capabilities {
        match self {
            LlmBackend::Mock(m) => m.capabilities(),
        }
    }
    fn generate_stream(
        &mut self,
        request: GenerationRequest,
        tx: mpsc::Sender<LlmEvent>,
        abort_signal: Arc<AtomicBool>,
    ) -> Result<()> {
        match self {
            LlmBackend::Mock(m) => m.generate_stream(request, tx, abort_signal),
        }
    }
}

#[derive(Debug, Clone)]
pub enum LlmChoice {
    /// Canned-token mock. No model file; no allocation beyond tokens.
    /// For smoke tests, CI, and early frontend development.
    Mock {
        n_ctx: u32,
    },
    // Future variants, gated per backend:
    //   #[cfg(feature = "llm-llama-cpp")] LlamaCpp { model: String, n_ctx: u32, n_gpu_layers: u32 },
    //   #[cfg(feature = "llm-mlx")]       Mlx { model: String, n_ctx: u32 },
    //   #[cfg(feature = "llm-openvino")]  OpenVino { model: String, n_ctx: u32 },
}

impl LlmChoice {
    pub fn build(&self, _resolver: &ModelResolver) -> Result<LlmBackend> {
        match self {
            LlmChoice::Mock { n_ctx } => {
                let engine = MistralEngine::new(LlmConfig {
                    model_path: String::new(),
                    n_ctx: *n_ctx,
                    use_gpu: false,
                })?;
                Ok(LlmBackend::Mock(engine))
            }
        }
    }
}

impl Default for LlmChoice {
    fn default() -> Self {
        LlmChoice::Mock { n_ctx: 4096 }
    }
}

/// Pick a sensible LLM backend for the current platform from among
/// the ones compiled in. Today always returns `Mock`; once real
/// backends ship with their Cargo features, this fills in platform-
/// aware preferences (MLX on macOS, OpenVINO on Windows+Intel, etc.).
pub fn default_llm_for_platform() -> LlmChoice {
    LlmChoice::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_choice_builds_mock_backend() {
        let choice = LlmChoice::Mock { n_ctx: 2048 };
        let backend = choice.build(&ModelResolver::empty()).unwrap();
        assert_eq!(backend.capabilities().backend, "mock");
        assert_eq!(backend.capabilities().context_length, 2048);
    }

    #[test]
    fn default_platform_backend_is_mock_for_now() {
        let choice = default_llm_for_platform();
        assert!(matches!(choice, LlmChoice::Mock { .. }));
    }
}
