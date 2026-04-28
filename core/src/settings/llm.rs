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
}

#[derive(Debug, Clone)]
pub struct LlmSettings {
    pub backend: LlmBackendKind,

    pub system_prompt: String,

    /// Context window in tokens.
    pub n_ctx: u32,

    /// GPU layers to offload (llama.cpp). 0 = CPU only. The default
    /// is 99 when the `cuda` feature is on (full offload) and 0
    /// otherwise; users can override either way.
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
            // CUDA build offloads every layer; CPU build keeps it at 0.
            // The `cuda` Cargo feature also forwards to
            // `llama-cpp-2/cuda` so the underlying llama.cpp is built
            // with CUDA support — without that, setting n_gpu_layers
            // > 0 silently does nothing.
            n_gpu_layers: if cfg!(feature = "cuda") { 99 } else { 0 },
            threads: 0,
            max_tokens: 256,
        }
    }
}

pub(crate) fn build_choice(s: &LlmSettings, models: &ModelsSettings) -> Result<LlmChoice> {
    match s.backend {
        LlmBackendKind::Mock => Ok(LlmChoice::Mock { n_ctx: s.n_ctx }),
        LlmBackendKind::LlamaCpp => {
            #[cfg(feature = "arch-llama-cpp")]
            {
                use crate::inference::runtimes::llama_cpp::DEFAULT_SEED;
                Ok(LlmChoice::LlamaCpp {
                    model: models.llm_gguf.clone(),
                    n_ctx: s.n_ctx,
                    n_gpu_layers: s.n_gpu_layers,
                    seed: DEFAULT_SEED,
                    threads: s.threads,
                })
            }
            #[cfg(not(feature = "arch-llama-cpp"))]
            {
                let _ = (models, s);
                bail!(
                    "LlmBackendKind::LlamaCpp selected but the \
                     `arch-llama-cpp` feature is not enabled in this build"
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
    }
}
