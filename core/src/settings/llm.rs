//! LLM settings — backend choice + system prompt + sampling params.

use crate::config::llm::LlmChoice;
use crate::settings::ModelsSettings;
use anyhow::{bail, Result};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum LlmBackendKind {
    Mock,
    #[default]
    LlamaCpp,
    /// Apple Silicon path; planned alongside the macOS port.
    Mlx,
    /// Intel-only OpenVINO runtime; placeholder.
    OpenVino,
}

#[derive(Debug, Clone)]
pub struct LlmSettings {
    pub backend: LlmBackendKind,

    pub system_prompt: String,

    /// Context window in tokens.
    pub n_ctx: u32,

    /// GPU layers to offload (llama.cpp). 0 = CPU only.
    pub n_gpu_layers: u32,

    /// CPU threads (llama.cpp). 0 = let the runtime decide.
    pub threads: i32,

    /// Per-turn cap on generated tokens. Defends against runaway
    /// generation; the conversation loop also enforces its own
    /// MAX_TOTAL_TOKENS at the model level.
    pub max_tokens: u32,
}

impl Default for LlmSettings {
    fn default() -> Self {
        Self {
            backend: LlmBackendKind::default(),
            system_prompt: "You are a concise, friendly voice assistant. \
                            Reply in one or two short sentences."
                .to_string(),
            n_ctx: 4096,
            n_gpu_layers: 0,
            threads: 0,
            max_tokens: 256,
        }
    }
}

pub(crate) fn build_choice(s: &LlmSettings, models: &ModelsSettings) -> Result<LlmChoice> {
    match s.backend {
        LlmBackendKind::Mock => Ok(LlmChoice::Mock { n_ctx: s.n_ctx }),
        LlmBackendKind::LlamaCpp => {
            #[cfg(feature = "llm-llama-cpp")]
            {
                use crate::inference::llm::llama_cpp::DEFAULT_SEED;
                Ok(LlmChoice::LlamaCpp {
                    model: models.llm_gguf.clone(),
                    n_ctx: s.n_ctx,
                    n_gpu_layers: s.n_gpu_layers,
                    seed: DEFAULT_SEED,
                    threads: s.threads,
                })
            }
            #[cfg(not(feature = "llm-llama-cpp"))]
            {
                let _ = (models, s);
                bail!(
                    "LlmBackendKind::LlamaCpp selected but the \
                     `llm-llama-cpp` feature is not enabled in this build"
                );
            }
        }
        LlmBackendKind::Mlx => {
            let _ = (models, s);
            bail!(
                "LlmBackendKind::Mlx is not yet implemented. \
                 Track the macOS port for the MLX runtime addition."
            );
        }
        LlmBackendKind::OpenVino => {
            let _ = (models, s);
            bail!(
                "LlmBackendKind::OpenVino is reserved; no backend file \
                 has shipped yet."
            );
        }
    }
}
