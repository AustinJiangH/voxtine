//! Declarative configuration for the voice engine.
//!
//! Every backend the engine can run — VAD, STT, LLM, TTS — is
//! described by a `*Choice` variant. An `EngineConfig` bundles the
//! four choices plus audio I/O and build-time settings. A single
//! `EngineConfig::build()` call materialises the backends (resolving
//! model paths via `ModelResolver`) and returns an `EngineBuilder`
//! ready to run.
//!
//! See [[2026-04-21 LLM Backend Protocol]] and
//! [[2026-04-21 LLM Backend Selection]] for the design rationale.
//!
//! Two-step lifecycle:
//!
//! ```no_run
//! use voixtin_core::config::{EngineConfig, VadChoice, SttChoice, LlmChoice, TtsChoice};
//!
//! let cfg = EngineConfig::default()
//!     .with_stt(SttChoice::Mock { text: "hello".into() })
//!     .with_llm(LlmChoice::Mock { n_ctx: 4096 });
//!
//! // `.build_direct()` or `.build_agent(brain)` consumes the config
//! // and returns a ready `EngineBuilder` / `BrainEngineBuilder`.
//! ```

pub mod denoise;
pub mod llm;
pub mod resolver;
pub mod stt;
pub mod tts;
pub mod vad;

pub use denoise::{DenoiseBackend, DenoiseChoice};
pub use llm::{default_llm_for_platform, LlmBackend, LlmChoice};
pub use resolver::{platform_cache_dir, ModelResolver};
pub use stt::{SttBackend, SttChoice};
pub use tts::{default_tts_for_platform, TtsBackend, TtsChoice};
pub use vad::{VadBackend, VadChoice};

use crate::audio::{AudioDriverConfig, PlaybackConfig};
use crate::brain_engine::BrainEngineBuilder;
use crate::engine::EngineBuilder;
use crate::inference::brain::Brain;
use anyhow::Result;

/// Declarative bundle: one field per decision the engine needs before
/// it can run. Populate the choices, then call `build_direct` (for
/// an engine-driven LLM response path) or `build_agent(brain)` (for
/// a user-supplied Brain).
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub vad: VadChoice,
    pub stt: SttChoice,
    pub llm: LlmChoice,
    pub tts: TtsChoice,
    pub capture: AudioDriverConfig,
    pub playback: PlaybackConfig,
    pub model_resolver: ModelResolver,
    /// System prompt prepended to every LLM request the pipeline runs.
    /// `None` = no system prompt. Forwarded to `EngineBuilder` and from
    /// there to `Pipeline::with_system_prompt`.
    pub system_prompt: Option<String>,
    /// Cap on the rolling conversation history kept by the pipeline.
    /// `None` = unbounded. Forwarded to `EngineBuilder::with_history_limit`.
    pub history_limit: Option<usize>,
}

impl EngineConfig {
    /// Defaults: Energy VAD + Mock STT + Mock LLM + Sine TTS + CPAL
    /// defaults + 30-second tool timeout + platform model resolver.
    pub fn new() -> Self {
        Self {
            vad: VadChoice::default(),
            stt: SttChoice::default(),
            llm: LlmChoice::default(),
            tts: TtsChoice::default(),
            capture: AudioDriverConfig::default(),
            playback: PlaybackConfig::default(),
            model_resolver: ModelResolver::new(),
            system_prompt: None,
            history_limit: None,
        }
    }

    pub fn with_vad(mut self, v: VadChoice) -> Self {
        self.vad = v;
        self
    }
    pub fn with_stt(mut self, s: SttChoice) -> Self {
        self.stt = s;
        self
    }
    pub fn with_llm(mut self, l: LlmChoice) -> Self {
        self.llm = l;
        self
    }
    pub fn with_tts(mut self, t: TtsChoice) -> Self {
        self.tts = t;
        self
    }
    pub fn with_capture(mut self, c: AudioDriverConfig) -> Self {
        self.capture = c;
        self
    }
    pub fn with_playback(mut self, p: PlaybackConfig) -> Self {
        self.playback = p;
        self
    }
    pub fn with_model_resolver(mut self, r: ModelResolver) -> Self {
        self.model_resolver = r;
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
    /// `ResourceAllocator`, asks each Choice for its
    /// `default_preference()`, allocates a disjoint slice of CPU /
    /// GPU per workload, and applies the granted allocation back to
    /// each Choice's config BEFORE `build()` runs. The allocations
    /// are kept alive on the returned `EngineBuilder` (as a
    /// `keep_alive` entry) so the pinned thread pools survive for
    /// the engine's lifetime.
    pub fn build_direct(
        mut self,
    ) -> Result<EngineBuilder<VadBackend, SttBackend, LlmBackend, TtsBackend>> {
        use crate::runtime::{HostInventory, ResourceAllocator, RuntimeState};

        let host = HostInventory::probe();
        log::info!("runtime: host inventory — {}", host.summary());
        let allocator = ResourceAllocator::new(host.clone());

        // Phase V dynamic shift: build the shared `RuntimeState`
        // and seed it into the TTS choice BEFORE allocation. The
        // engine's pipeline subscribes to this state on the LLM
        // events to flip `llm_busy` per turn boundary.
        let runtime_state = RuntimeState::new();
        self.tts.attach_runtime_state(runtime_state.clone());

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

        let vad = self.vad.build(&self.model_resolver)?;
        let stt = self.stt.build(&self.model_resolver)?;
        let llm = self.llm.build(&self.model_resolver)?;
        let tts = self.tts.build(&self.model_resolver)?;
        let mut builder = EngineBuilder::new(vad, stt, llm, tts);

        // Hold the allocations + allocator + pools for the engine's
        // lifetime. Drop on engine teardown returns the cores. The
        // `runtime_state` clone here keeps the Arc alive on the
        // builder; the engine's pipeline owns the writer-side via
        // its event consumer.
        builder = builder.keep_alive(allocator);
        builder = builder.keep_alive((vad_alloc, stt_alloc, llm_alloc, tts_alloc));
        builder = builder.with_runtime_state(runtime_state);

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
        use crate::runtime::{HostInventory, ResourceAllocator};

        let host = HostInventory::probe();
        log::info!("runtime: host inventory — {}", host.summary());
        let allocator = ResourceAllocator::new(host.clone());

        let vad_alloc = allocator.allocate(&self.vad.default_preference(&host))?;
        let stt_alloc = allocator.allocate(&self.stt.default_preference(&host))?;
        let tts_alloc = allocator.allocate(&self.tts.default_preference(&host))?;

        self.vad.apply_allocation(&vad_alloc)?;
        self.stt.apply_allocation(&stt_alloc)?;
        self.tts.apply_allocation(&tts_alloc)?;

        let vad = self.vad.build(&self.model_resolver)?;
        let stt = self.stt.build(&self.model_resolver)?;
        let tts = self.tts.build(&self.model_resolver)?;
        // BrainEngineBuilder doesn't expose `keep_alive` today —
        // hold the allocations on a sidecar that drops with the
        // builder. For v1 we leak them (the engine owns them via
        // `Box<dyn Any>` once the builder lands a keep_alive
        // method, tracked alongside the unification noted in
        // brain_engine.rs:290-294). Until then, the allocations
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

#[cfg(test)]
mod integration_tests {
    use super::*;

    /// Smoke test: building a Direct-mode engine with all-mock
    /// backends should walk the runtime layer end-to-end without
    /// panic, and assign disjoint cores to each workload. Uses the
    /// Mock variants so no model files are needed.
    #[test]
    fn build_direct_runs_runtime_allocator() {
        use crate::config::{LlmChoice, SttChoice, TtsChoice, VadChoice};
        let cfg = EngineConfig::new()
            .with_vad(VadChoice::Energy {
                sample_rate: 16_000,
                threshold: 0.5,
            })
            .with_stt(SttChoice::Mock {
                text: "hello".into(),
            })
            .with_llm(LlmChoice::Mock { n_ctx: 4096 })
            .with_tts(TtsChoice::Sine {
                sample_rate: 24_000,
            });
        // Just confirm the build succeeds — `build_direct` runs
        // probe → allocate(VAD/STT/LLM/TTS) → apply → build. If any
        // step panics or returns Err, this test fails. The disjoint-
        // core property is already verified in
        // runtime::allocator::tests.
        let _builder = cfg.build_direct().expect("build_direct should succeed for mocks");
    }
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_builds_direct_mode_with_mocks() {
        let cfg = EngineConfig::default();
        let builder = cfg.build_direct().expect("default config builds");
        // Can't actually run the engine in a unit test (no audio
        // source / sink wired), but constructing the builder proves
        // the wiring is right.
        drop(builder);
    }

    #[test]
    fn builder_chain_configures_overrides() {
        let cfg = EngineConfig::new()
            .with_stt(SttChoice::Mock {
                text: "custom".into(),
            })
            .with_llm(LlmChoice::Mock { n_ctx: 8_192 })
            .with_system_prompt("be terse");

        assert!(matches!(cfg.stt, SttChoice::Mock { ref text } if text == "custom"));
        assert!(matches!(cfg.llm, LlmChoice::Mock { n_ctx: 8_192 }));
        assert_eq!(cfg.system_prompt.as_deref(), Some("be terse"));
    }
}
