//! End-user settings — categorised, mutable, frontend-friendly.
//!
//! `Settings` is the value an app (CLI, desktop UI, integration test)
//! constructs, mutates, and hands to the engine. It bundles one
//! variant-rich enum per capability (VAD, STT, LLM, TTS, denoise) plus
//! audio I/O, MCP server list, and engine-wide knobs (system prompt,
//! history limit). A single [`Settings::build_direct`] /
//! [`Settings::build_agent`] call materialises every backend (resolving
//! model paths via [`ModelResolver`]), allocates a disjoint slice of
//! CPU per workload, and returns an [`EngineBuilder`] /
//! [`BrainEngineBuilder`] ready to run.
//!
//! Categorisation:
//!
//! ```text
//! Settings
//! ├── models     — cache dir, per-model relative paths
//! ├── vad        — Silero/Energy choice + thresholds
//! ├── denoise    — backend choice (None today)
//! ├── stt        — backend choice + tunables
//! ├── tts        — backend choice + voice + chunking
//! ├── llm        — backend choice + sampling params
//! ├── mcp        — MCP server list
//! ├── system_prompt   — Optional engine-wide system prompt
//! └── history_limit   — Optional cap on rolling conversation history
//! ```
//!
//! Audio I/O (input device, gain, sample rate hints) is configured
//! directly on the returned [`EngineBuilder`] via `cpal_defaults()` /
//! `cpal_with_input(...)`. It's not part of `Settings` because today's
//! callers either accept defaults or wire device-specific hints
//! contextually (env-var driven in the demo, OS-default in tauri); a
//! `Settings`-level audio section would be load-bearing dead code
//! until either a UI or persistence layer actually drives it.
//!
//! Two-step lifecycle:
//!
//! ```no_run
//! use voxtine_core::settings::{Settings, VadSettings, SttSettings, LlmSettings};
//!
//! let s = Settings::default()
//!     .with_stt(SttSettings::Mock { text: "hello".into() })
//!     .with_llm(LlmSettings::Mock { n_ctx: 4096 });
//!
//! // `.build_direct()` or `.build_agent(brain)` consumes the settings
//! // and returns a ready `EngineBuilder` / `BrainEngineBuilder`.
//! ```

pub mod denoise;
pub mod llm;
pub mod mcp;
pub mod models;
pub mod resolver;
pub mod stt;
pub mod tts;
pub mod vad;

pub use denoise::{DenoiseBackend, DenoiseSettings};
pub use llm::{default_llm_for_platform, LlmBackend, LlmSettings};
pub use mcp::{McpServerSettings, McpSettings, McpTransportKind};
pub use models::ModelsSettings;
pub use resolver::{platform_cache_dir, ModelResolver};
pub use stt::{SttBackend, SttSettings};
pub use tts::{default_tts_for_platform, TtsBackend, TtsSettings};
pub use vad::{VadBackend, VadSettings};

use crate::engine::agent::BrainEngineBuilder;
use crate::engine::EngineBuilder;
use crate::inference::brain::Brain;
use anyhow::Result;

/// Declarative bundle: one field per decision the engine needs before
/// it can run. Populate the categories, then call
/// [`Settings::build_direct`] (for an engine-driven LLM response path)
/// or [`Settings::build_agent`] (for a user-supplied [`Brain`]).
#[derive(Debug, Clone, Default)]
pub struct Settings {
    pub models: ModelsSettings,
    pub vad: VadSettings,
    pub denoise: DenoiseSettings,
    pub stt: SttSettings,
    pub tts: TtsSettings,
    pub llm: LlmSettings,
    /// MCP server list. Default empty (no MCP). The build methods do
    /// NOT auto-connect these — the caller builds a registry via
    /// [`McpSettings::build_registry`] (async) and hands it to
    /// `EngineBuilder::with_mcp_registry`. Translator integration
    /// lands in `feat/mcp-multi-server-m2` alongside settings
    /// persistence.
    pub mcp: McpSettings,
    /// System prompt prepended to every LLM request the pipeline runs.
    /// `None` = no system prompt. Forwarded to `EngineBuilder` and from
    /// there to `Pipeline::with_system_prompt`.
    pub system_prompt: Option<String>,
    /// Cap on the rolling conversation history kept by the pipeline.
    /// `None` = unbounded. Forwarded to `EngineBuilder::with_history_limit`.
    pub history_limit: Option<usize>,
}

impl Settings {
    /// Same as [`Default::default`].
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_vad(mut self, v: VadSettings) -> Self {
        self.vad = v;
        self
    }
    pub fn with_stt(mut self, s: SttSettings) -> Self {
        self.stt = s;
        self
    }
    pub fn with_llm(mut self, l: LlmSettings) -> Self {
        self.llm = l;
        self
    }
    pub fn with_tts(mut self, t: TtsSettings) -> Self {
        self.tts = t;
        self
    }
    pub fn with_denoise(mut self, d: DenoiseSettings) -> Self {
        self.denoise = d;
        self
    }
    pub fn with_models(mut self, m: ModelsSettings) -> Self {
        self.models = m;
        self
    }
    pub fn with_mcp(mut self, m: McpSettings) -> Self {
        self.mcp = m;
        self
    }
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }
    pub fn with_history_limit(mut self, n: usize) -> Self {
        self.history_limit = Some(n);
        self
    }

    /// Build a Direct-mode `EngineBuilder`. The LLM drives the
    /// response; pipeline-level speculation and engine-side tool
    /// dispatch both apply.
    ///
    /// Hardware orchestration: probes the host once, builds a
    /// `ResourceAllocator`, asks each capability for its
    /// `default_preference()`, allocates a disjoint slice of CPU /
    /// GPU per workload, and applies the granted allocation back to
    /// each setting's config BEFORE `build()` runs. The allocations
    /// are kept alive on the returned `EngineBuilder` (as a
    /// `keep_alive` entry) so the pinned thread pools survive for
    /// the engine's lifetime.
    pub fn build_direct(
        mut self,
    ) -> Result<EngineBuilder<VadBackend, SttBackend, LlmBackend, TtsBackend>> {
        use crate::host::{HostInventory, ResourceAllocator};

        let resolver = build_resolver(&self.models);
        let host = HostInventory::probe();
        log::info!("runtime: host inventory — {}", host.summary());
        let allocator = ResourceAllocator::new(host.clone());

        // Allocate VAD first so the tiny but hot workload doesn't
        // get squeezed by the larger ones. Then STT (latency-
        // critical, smaller than LLM), LLM (bulk), TTS (gets what's
        // left — Phase F's clause flush makes its TTFA dominate but
        // its total throughput affects the inter-sentence gap).
        let vad_alloc = allocator.allocate(&self.vad.default_preference(&host))?;
        let stt_alloc = allocator.allocate(&self.stt.default_preference(&host))?;
        let llm_alloc = allocator.allocate(&self.llm.default_preference(&host))?;
        let tts_alloc = allocator.allocate(&self.tts.default_preference(&host))?;

        self.vad.apply_allocation(&vad_alloc)?;
        self.stt.apply_allocation(&stt_alloc)?;
        self.llm.apply_allocation(&llm_alloc)?;
        self.tts.apply_allocation(&tts_alloc)?;

        let vad = self.vad.build(&resolver, &self.models)?;
        let stt = self.stt.build(&resolver, &self.models)?;
        let llm = self.llm.build(&resolver, &self.models)?;
        let tts = self.tts.build(&resolver, &self.models)?;
        let mut builder = EngineBuilder::new(vad, stt, llm, tts);

        // Hold the allocations + allocator + pools for the engine's
        // lifetime. Drop on engine teardown returns the cores.
        builder = builder.keep_alive(allocator);
        builder = builder.keep_alive((vad_alloc, stt_alloc, llm_alloc, tts_alloc));

        if let Some(prompt) = self.system_prompt {
            builder = builder.with_system_prompt(prompt);
        }
        if let Some(limit) = self.history_limit {
            builder = builder.with_history_limit(limit);
        }
        Ok(builder)
    }

    /// Build an Agent-mode `BrainEngineBuilder`. The supplied Brain
    /// drives the response; pipeline-level speculation and engine-
    /// side tool dispatch don't apply. Same hardware-orchestration
    /// dance as `build_direct`, minus the LLM allocation (the Brain
    /// owns its own LLM lifecycle).
    pub fn build_agent<B>(
        mut self,
        brain: B,
    ) -> Result<BrainEngineBuilder<VadBackend, SttBackend, B, TtsBackend>>
    where
        B: Brain + Send + 'static,
    {
        use crate::host::{HostInventory, ResourceAllocator};

        let resolver = build_resolver(&self.models);
        let host = HostInventory::probe();
        log::info!("runtime: host inventory — {}", host.summary());
        let allocator = ResourceAllocator::new(host.clone());

        let vad_alloc = allocator.allocate(&self.vad.default_preference(&host))?;
        let stt_alloc = allocator.allocate(&self.stt.default_preference(&host))?;
        let tts_alloc = allocator.allocate(&self.tts.default_preference(&host))?;

        self.vad.apply_allocation(&vad_alloc)?;
        self.stt.apply_allocation(&stt_alloc)?;
        self.tts.apply_allocation(&tts_alloc)?;

        let vad = self.vad.build(&resolver, &self.models)?;
        let stt = self.stt.build(&resolver, &self.models)?;
        let tts = self.tts.build(&resolver, &self.models)?;
        // BrainEngineBuilder doesn't expose `keep_alive` today —
        // hold the allocations on a sidecar that drops with the
        // builder. For v1 we leak them (the engine owns them via
        // `Box<dyn Any>` once the builder lands a keep_alive
        // method, tracked alongside the unification noted in
        // engine/agent.rs:290-294). Until then, the allocations
        // outlive the engine via this Box leak — acceptable for
        // single-engine processes (the typical Tauri shape).
        let _alloc_keep_alive: Box<dyn std::any::Any + Send> =
            Box::new((allocator, vad_alloc, stt_alloc, tts_alloc));
        // Intentionally Box::leak: the engine has no teardown hook
        // for arbitrary resources in Agent mode yet. One-time
        // allocation per process; not a real leak in practice.
        Box::leak(_alloc_keep_alive);

        Ok(BrainEngineBuilder::new(vad, stt, brain, tts))
    }
}

/// Shared resolver factory: prioritise the configured cache dir, then
/// fall back to the default search order (`$VOXTINE_MODEL_PATH`,
/// `./models`, platform cache dir). Keeps `build_direct` and
/// `build_agent` in sync without each duplicating the logic.
///
/// Pre-merge note: the old `Settings::to_engine_config()` used
/// `ModelResolver::empty()` here, which restricted resolution to
/// `cache_dir` alone. The old direct-API path (`EngineConfig::new()`)
/// used `ModelResolver::new()` with the full fallback order. Aligning
/// both ladders on `new()` makes the two callers behave consistently
/// and is more forgiving — a model present in `$VOXTINE_MODEL_PATH`
/// but not in `cache_dir` now resolves through the settings ladder
/// where it didn't before. Pure broadening; no resolution that used
/// to succeed now fails.
fn build_resolver(models: &ModelsSettings) -> ModelResolver {
    ModelResolver::new().with_priority_path(&models.cache_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_settings_constructs_without_panic() {
        // Smoke: just ensure the aggregate Default impl walks every
        // category and produces a value without panic. Per-category
        // defaults are exercised in their own modules' tests.
        let _ = Settings::default();
    }

    #[test]
    fn category_default_can_be_overridden_in_isolation() {
        let s = Settings {
            llm: LlmSettings::Mock { n_ctx: 8_192 },
            ..Settings::default()
        };
        assert!(matches!(s.llm, LlmSettings::Mock { n_ctx: 8_192 }));
    }

    /// Smoke test: building a Direct-mode engine with all-mock
    /// backends should walk the runtime layer end-to-end without
    /// panic, and assign disjoint cores to each workload. Uses the
    /// Mock variants so no model files are needed.
    #[test]
    fn build_direct_runs_runtime_allocator() {
        let s = Settings::new()
            .with_vad(VadSettings::Energy {
                sample_rate: 16_000,
                threshold: 0.5,
            })
            .with_stt(SttSettings::Mock {
                text: "hello".into(),
            })
            .with_llm(LlmSettings::Mock { n_ctx: 4096 })
            .with_tts(TtsSettings::Sine {
                sample_rate: 24_000,
            });
        // Just confirm the build succeeds — `build_direct` runs
        // probe → allocate(VAD/STT/LLM/TTS) → apply → build. If any
        // step panics or returns Err, this test fails. The disjoint-
        // core property is already verified in
        // runtime::allocator::tests.
        let _builder = s
            .build_direct()
            .expect("build_direct should succeed for mocks");
    }

    #[test]
    fn default_settings_builds_direct_mode_with_mocks() {
        let s = Settings::default();
        let builder = s.build_direct().expect("default settings build");
        // Can't actually run the engine in a unit test (no audio
        // source / sink wired), but constructing the builder proves
        // the wiring is right.
        drop(builder);
    }

    #[test]
    fn builder_chain_configures_overrides() {
        let s = Settings::new()
            .with_stt(SttSettings::Mock {
                text: "custom".into(),
            })
            .with_llm(LlmSettings::Mock { n_ctx: 8_192 })
            .with_system_prompt("be terse");

        assert!(matches!(s.stt, SttSettings::Mock { ref text } if text == "custom"));
        assert!(matches!(s.llm, LlmSettings::Mock { n_ctx: 8_192 }));
        assert_eq!(s.system_prompt.as_deref(), Some("be terse"));
    }
}
