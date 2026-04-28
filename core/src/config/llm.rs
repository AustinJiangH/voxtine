//! LLM backend selection.
//!
//! Today the mock backend is always compiled in; real backends
//! (llama.cpp, MLX, OpenVINO) add their own variants gated by Cargo
//! features. Each real variant on `LlmBackend` / `LlmChoice` is
//! behind its own `#[cfg(feature = …)]` so a binary built without a
//! given feature doesn't pay for its symbols.

use crate::config::resolver::ModelResolver;
#[cfg(feature = "arch-llama-cpp")]
use crate::inference::runtimes::llama_cpp::{LlamaCppConfig, LlamaCppEngine, DEFAULT_SEED};
use crate::inference::traits::{
    Capabilities, GenerationRequest, LlmConfig, LlmEvent, LlmProvider, MistralEngine,
};
use anyhow::Result;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use tokio::sync::mpsc;

pub enum LlmBackend {
    Mock(MistralEngine),
    #[cfg(feature = "arch-llama-cpp")]
    LlamaCpp(LlamaCppEngine),
    // Future backends slot in the same way:
    //   #[cfg(feature = "llm-mlx")]       Mlx(MlxEngine),
    //   #[cfg(feature = "llm-openvino")]  OpenVino(OpenVinoEngine),
}

impl LlmProvider for LlmBackend {
    fn capabilities(&self) -> Capabilities {
        match self {
            LlmBackend::Mock(m) => m.capabilities(),
            #[cfg(feature = "arch-llama-cpp")]
            LlmBackend::LlamaCpp(l) => l.capabilities(),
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
            #[cfg(feature = "arch-llama-cpp")]
            LlmBackend::LlamaCpp(l) => l.generate_stream(request, tx, abort_signal),
        }
    }
    fn reset_conversation(&mut self) {
        match self {
            LlmBackend::Mock(m) => m.reset_conversation(),
            #[cfg(feature = "arch-llama-cpp")]
            LlmBackend::LlamaCpp(l) => l.reset_conversation(),
        }
    }
    fn prime(&mut self, request: GenerationRequest) -> Result<()> {
        // Forward to the concrete backend. Missing this forwarder was
        // why `prime` silently did nothing when the engine was built
        // via `EngineConfig` — every backend ships through this enum,
        // and the trait's default no-op masked the bug.
        match self {
            LlmBackend::Mock(m) => m.prime(request),
            #[cfg(feature = "arch-llama-cpp")]
            LlmBackend::LlamaCpp(l) => l.prime(request),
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
    /// llama.cpp-backed real inference over a GGUF file. `model` is
    /// resolved via `ModelResolver`, so an absolute path, a filename
    /// under `VOIXTIN_MODEL_PATH`, or a filename under `./models/` all
    /// work.
    #[cfg(feature = "arch-llama-cpp")]
    LlamaCpp {
        model: String,
        n_ctx: u32,
        n_gpu_layers: u32,
        seed: u32,
        threads: i32,
    },
    // Future variants, gated per backend:
    //   #[cfg(feature = "llm-mlx")]       Mlx { model: String, n_ctx: u32 },
    //   #[cfg(feature = "llm-openvino")]  OpenVino { model: String, n_ctx: u32 },
}

impl LlmChoice {
    /// Default hardware preference for this LLM choice. Walked by the
    /// `ResourceAllocator` in priority order.
    ///
    /// llama.cpp is the only real LLM today: prefers GPU (CUDA / ROCm
    /// — Metal isn't a separate ORT EP, llama.cpp talks to it directly
    /// via its `n_gpu_layers`), then a dedicated CPU partition. Mock
    /// backend asks for one core because its "inference" is just a
    /// canned token loop.
    pub fn default_preference(
        &self,
        #[allow(unused_variables)] host: &crate::runtime::HostInventory,
    ) -> crate::runtime::WorkloadPreference {
        use crate::runtime::{
            QosClass, TargetRequest, WorkloadKind, WorkloadPreference,
        };
        match self {
            LlmChoice::Mock { .. } => {
                WorkloadPreference::pinned_cpu(WorkloadKind::Llm, 1)
            }
            #[cfg(feature = "arch-llama-cpp")]
            LlmChoice::LlamaCpp { .. } => {
                // CPU-only preference. llama.cpp's CUDA / Metal
                // paths (when built with --features cuda / metal)
                // are picked up by llama.cpp itself via its own
                // `n_gpu_layers` config — not by this allocator.
                //
                // Use **logical** CPUs (HT included), not physical.
                // The "physical only" guidance from llama.cpp's docs
                // is right for sustained-pressure server workloads
                // where HT pairs thrash; for a desktop voice agent
                // where the LLM only runs for ~5 s per turn and we
                // want to MAX out the hardware while it's running,
                // logical-count wins. If sustained throughput
                // suffers under contention we can revisit.
                let total = host.cpu_topology.logical_cpus.max(1);
                let mut fallbacks: Vec<TargetRequest> = Vec::new();
                fallbacks.push(TargetRequest::SharedCpu { threads: total });
                WorkloadPreference {
                    workload: WorkloadKind::Llm,
                    qos: QosClass::Throughput,
                    fallbacks,
                }
            }
        }
    }

    /// Mutate this choice's config to honour the granted allocation.
    /// Called BEFORE `build()` so the construction call uses the
    /// allotted thread count / GPU device. No-op for the mock.
    pub fn apply_allocation(
        &mut self,
        #[allow(unused_variables)] alloc: &crate::runtime::Allocation,
    ) -> Result<()> {
        match self {
            LlmChoice::Mock { .. } => Ok(()),
            #[cfg(feature = "arch-llama-cpp")]
            LlmChoice::LlamaCpp { threads, .. } => {
                use crate::runtime::ComputeTargetId;
                let ComputeTargetId::CpuCores { ids, .. } = &alloc.target;
                *threads = ids.len() as i32;
                Ok(())
            }
        }
    }

    pub fn build(&self, resolver: &ModelResolver) -> Result<LlmBackend> {
        // `resolver` is only consulted by feature-gated backends;
        // silence the warning on builds that compile none of them.
        #[cfg(not(feature = "arch-llama-cpp"))]
        let _ = resolver;
        match self {
            LlmChoice::Mock { n_ctx } => {
                let engine = MistralEngine::new(LlmConfig {
                    model_path: String::new(),
                    n_ctx: *n_ctx,
                    use_gpu: false,
                })?;
                Ok(LlmBackend::Mock(engine))
            }
            #[cfg(feature = "arch-llama-cpp")]
            LlmChoice::LlamaCpp {
                model,
                n_ctx,
                n_gpu_layers,
                seed,
                threads,
            } => {
                let resolved = resolver.resolve(model)?;
                let engine = LlamaCppEngine::new(LlamaCppConfig {
                    model_path: resolved,
                    n_ctx: *n_ctx,
                    n_gpu_layers: *n_gpu_layers,
                    seed: *seed,
                    threads: *threads,
                })?;
                Ok(LlmBackend::LlamaCpp(engine))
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
/// the ones compiled in. With `arch-llama-cpp` enabled and
/// `VOIXTIN_LLM_MODEL` pointing at a `.gguf` file, returns a llama.cpp
/// choice; otherwise falls back to the mock. Once more real backends
/// ship (MLX on macOS, OpenVINO on Windows+Intel), this grows the
/// per-platform probe logic described in
/// [[2026-04-21 LLM Backend Selection]].
pub fn default_llm_for_platform() -> LlmChoice {
    #[cfg(feature = "arch-llama-cpp")]
    {
        if let Some(choice) = default_llama_cpp_choice() {
            return choice;
        }
    }
    LlmChoice::default()
}

#[cfg(feature = "arch-llama-cpp")]
fn default_llama_cpp_choice() -> Option<LlmChoice> {
    let raw = std::env::var("VOIXTIN_LLM_MODEL").ok()?;
    if !raw.to_ascii_lowercase().ends_with(".gguf") {
        return None;
    }
    Some(LlmChoice::LlamaCpp {
        model: raw,
        n_ctx: 4096,
        n_gpu_layers: 0,
        seed: DEFAULT_SEED,
        threads: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    #[test]
    fn mock_choice_builds_mock_backend() {
        let choice = LlmChoice::Mock { n_ctx: 2048 };
        let backend = choice.build(&ModelResolver::empty()).unwrap();
        assert_eq!(backend.capabilities().backend, "mock");
        assert_eq!(backend.capabilities().context_length, 2048);
    }

    // The three tests below all read/write the VOIXTIN_LLM_MODEL env
    // var. `cargo test` runs tests in parallel by default, so without
    // serialisation two of these can interleave and flake (one resets
    // the var while the other is asserting on its value). The
    // `#[serial]` attribute puts them on a shared lock.

    #[test]
    #[serial]
    fn default_platform_backend_without_env_is_mock() {
        // The env var drives the llama.cpp branch; with it unset we
        // must always land on the mock regardless of which features
        // are compiled in.
        let prev = std::env::var("VOIXTIN_LLM_MODEL").ok();
        std::env::remove_var("VOIXTIN_LLM_MODEL");
        let choice = default_llm_for_platform();
        if let Some(v) = prev {
            std::env::set_var("VOIXTIN_LLM_MODEL", v);
        }
        assert!(matches!(choice, LlmChoice::Mock { .. }));
    }

    #[cfg(feature = "arch-llama-cpp")]
    #[test]
    #[serial]
    fn default_platform_picks_llama_when_env_points_at_gguf() {
        let prev = std::env::var("VOIXTIN_LLM_MODEL").ok();
        std::env::set_var("VOIXTIN_LLM_MODEL", "some-model.gguf");
        let choice = default_llm_for_platform();
        match prev {
            Some(v) => std::env::set_var("VOIXTIN_LLM_MODEL", v),
            None => std::env::remove_var("VOIXTIN_LLM_MODEL"),
        }
        assert!(matches!(choice, LlmChoice::LlamaCpp { .. }));
    }

    #[cfg(feature = "arch-llama-cpp")]
    #[test]
    #[serial]
    fn default_platform_ignores_non_gguf_env() {
        let prev = std::env::var("VOIXTIN_LLM_MODEL").ok();
        std::env::set_var("VOIXTIN_LLM_MODEL", "foo.bin");
        let choice = default_llm_for_platform();
        match prev {
            Some(v) => std::env::set_var("VOIXTIN_LLM_MODEL", v),
            None => std::env::remove_var("VOIXTIN_LLM_MODEL"),
        }
        assert!(matches!(choice, LlmChoice::Mock { .. }));
    }
}
