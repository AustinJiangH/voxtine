#![cfg(feature = "llm-mlx")]
//! MLX LLM backend (Apple Silicon).
//!
//! **Status: scaffold only.** This module compiles on every platform
//! the workspace targets so the wider crate stays buildable, but the
//! real generate-loop wiring is deferred to a separate macOS-side
//! implementation tracked in
//! `obsidian-dev/dev/voixtin/2026-04-30 MLX LLM Backend Implementation.md`.
//!
//! What lives here today:
//!
//! * [`MlxConfig`] — the per-engine config the settings layer hands in
//!   (model path, n_ctx, sampler seed, KV-cache cap). Mirrors
//!   [`crate::inference::runtimes::llama_cpp::LlamaCppConfig`] so
//!   `LlmSettings::Mlx` doesn't need a different shape.
//! * [`MlxEngine`] — the [`LlmProvider`] implementer. On macOS it
//!   currently returns a clear `not yet implemented` error from `new()`
//!   so the macOS implementer has a single drop-in site. On non-macOS
//!   targets it returns an even louder error explaining the build is
//!   wrong (mlx-rs cannot link off Apple Silicon).
//!
//! ## What the macOS implementer needs to do
//!
//! 1. Add `mlx-rs` to `core/Cargo.toml` under
//!    `[target.'cfg(target_os = "macos")'.dependencies]` so non-mac
//!    builds keep linking. Wrap activation behind `optional = true` and
//!    have the `llm-mlx` feature pull it in (`llm-mlx = ["dep:mlx-rs",
//!    "dep:tokenizers", "dep:serde_json"]`).
//! 2. Replace the `bail!` in [`MlxEngine::new`] with the real worker-
//!    thread spawn + model load. Mirror the `llama_cpp` runtime's
//!    layout (1 dedicated OS thread per engine, std::mpsc command
//!    channel, `WorkerCmd::{Generate, Reset, Shutdown}`).
//! 3. Inside the worker, reuse [`crate::inference::runtimes::llm_common`]:
//!    * [`flatten_messages`](crate::inference::runtimes::llm_common::flatten_messages)
//!      to render the request into role-tagged turns + tools section.
//!    * [`longest_common_prefix`](crate::inference::runtimes::llm_common::longest_common_prefix)
//!      for KV-cache reuse against the prior turn's stored token list.
//!    * [`ToolCallParser`](crate::inference::runtimes::llm_common::ToolCallParser)
//!      for the `<tool_call>` marker pull-out — same contract as
//!      llama.cpp.
//! 4. Tokeniser: load the HF `tokenizer.json` that ships next to the
//!    MLX weights via the `tokenizers` crate. Use its `chat_template`
//!    rendering to apply `flatten_messages` output, falling back to
//!    [`fallback_prompt`](crate::inference::runtimes::llm_common::fallback_prompt)
//!    when the template is missing.
//! 5. Sampler: implement penalties → top-k → top-p → temperature →
//!    multinomial in MLX. The `SamplingParams` shape is shared.
//!
//! See the design doc for the full step-by-step.

use crate::inference::traits::{
    Capabilities, GenerationRequest, LlmEvent, LlmProvider,
};
use anyhow::Result;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use tokio::sync::mpsc;

/// Per-engine configuration. Same shape as [`LlamaCppConfig`] minus the
/// llama.cpp-only knobs (`n_gpu_layers`, `threads`) — MLX's
/// thread / device strategy is decided inside mlx-rs, not here.
///
/// [`LlamaCppConfig`]: crate::inference::runtimes::llama_cpp::LlamaCppConfig
#[derive(Debug, Clone)]
pub struct MlxConfig {
    /// Resolved path to the MLX-format model directory. The directory
    /// is expected to contain the standard MLX-LM bundle:
    /// `config.json`, `tokenizer.json`, one or more `.safetensors`
    /// shards, and `model.safetensors.index.json` when sharded.
    pub model_path: PathBuf,
    /// Context window (tokens). 0 → use the model's `max_position_embeddings`.
    pub n_ctx: u32,
    /// RNG seed for the sampler. Use [`DEFAULT_SEED`] for "pick from
    /// the system RNG each run" — matches the llama.cpp convention.
    pub seed: u32,
    /// Maximum number of tokens kept in the KV cache. 0 → equal to
    /// `n_ctx`. Lets the runtime evict the oldest tokens when the
    /// cache fills, instead of failing mid-turn.
    pub max_kv_size: u32,
}

/// Sentinel matching [`crate::inference::runtimes::llama_cpp::DEFAULT_SEED`]:
/// "pick a seed from the system RNG each run".
pub const DEFAULT_SEED: u32 = 0xFFFF_FFFF;

impl Default for MlxConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            n_ctx: 4096,
            seed: DEFAULT_SEED,
            max_kv_size: 0,
        }
    }
}

/// MLX-backed [`LlmProvider`].
///
/// Today the worker-thread + mlx-rs wiring is unimplemented; `new()`
/// returns a clear error so the rest of the engine builder still
/// compiles + tests cleanly. The macOS implementer fills in the
/// real construction path (see this module's top-level docs).
pub struct MlxEngine {
    capabilities: Capabilities,
}

impl MlxEngine {
    /// Build a new MLX engine.
    ///
    /// On macOS this is the entry point the implementer fills in. On
    /// non-macOS targets it errors immediately — building the
    /// `llm-mlx` feature off-Apple is meaningful only as a
    /// compile-check; running it is not.
    #[cfg(target_os = "macos")]
    pub fn new(config: MlxConfig) -> Result<Self> {
        // The macOS implementer drops the real `mlx-rs` model load +
        // worker-thread spawn here. Capture intent so a partial
        // wire-up still surfaces a helpful error.
        let _ = config;
        anyhow::bail!(
            "MlxEngine::new is not yet implemented on macOS. \
             Track `2026-04-30 MLX LLM Backend Implementation.md` \
             for the implementation plan."
        )
    }

    /// Non-macOS stub. The mlx-rs crate cannot link off Apple Silicon,
    /// so any attempt to actually run the engine here is a build-
    /// configuration mistake rather than a runtime failure to absorb.
    #[cfg(not(target_os = "macos"))]
    pub fn new(_config: MlxConfig) -> Result<Self> {
        anyhow::bail!(
            "MlxEngine requires macOS Apple Silicon. The `llm-mlx` / `mlx` \
             feature is for Mac builds only — re-build on a Mac, or use \
             `arch-llama-cpp` for a cross-platform LLM backend."
        )
    }
}

impl LlmProvider for MlxEngine {
    fn capabilities(&self) -> Capabilities {
        self.capabilities.clone()
    }

    fn generate_stream(
        &mut self,
        _request: GenerationRequest,
        _tx: mpsc::Sender<LlmEvent>,
        _abort_signal: Arc<AtomicBool>,
    ) -> Result<()> {
        anyhow::bail!(
            "MlxEngine::generate_stream is not yet implemented. \
             See the MLX backend design doc for the worker-loop plan."
        )
    }

    fn reset_conversation(&mut self) {
        // Once the worker exists this should send `WorkerCmd::Reset`
        // — same shape as the llama.cpp runtime. Today we have no
        // worker so the call is a no-op.
    }

    fn prime(&mut self, _request: GenerationRequest) -> Result<()> {
        // KV-cache priming maps cleanly to MLX's persistent KV cache;
        // wire it up alongside `generate_stream`. See the design doc.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_has_sane_defaults() {
        let c = MlxConfig::default();
        assert_eq!(c.n_ctx, 4096);
        assert_eq!(c.seed, DEFAULT_SEED);
        assert_eq!(c.max_kv_size, 0);
    }

    #[test]
    fn new_returns_clear_error_today() {
        // Whichever target this runs on, the scaffolded `new` returns
        // an error rather than silently succeeding. Locks in that the
        // settings layer can't accidentally hand out a non-functional
        // engine before the macOS implementer fills the body in.
        // (We don't `unwrap_err` because `MlxEngine` deliberately doesn't
        // derive `Debug` — keeps it in line with the other engine
        // structs.)
        let err = match MlxEngine::new(MlxConfig::default()) {
            Ok(_) => panic!("scaffold MlxEngine::new must fail until the body is implemented"),
            Err(e) => e,
        };
        let msg = format!("{err:#}");
        // Both branches mention MLX. We don't assert which branch
        // fired (target-cfg dependent) — only that the failure is
        // human-readable.
        assert!(msg.contains("Mlx") || msg.contains("MLX"), "got: {msg}");
    }
}
