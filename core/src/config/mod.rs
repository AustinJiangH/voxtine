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
use std::time::Duration;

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
    pub tool_timeout: Duration,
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
            tool_timeout: Duration::from_secs(30),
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
    pub fn with_tool_timeout(mut self, d: Duration) -> Self {
        self.tool_timeout = d;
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
    pub fn build_direct(
        self,
    ) -> Result<EngineBuilder<VadBackend, SttBackend, LlmBackend, TtsBackend>> {
        let vad = self.vad.build(&self.model_resolver)?;
        let stt = self.stt.build(&self.model_resolver)?;
        let llm = self.llm.build(&self.model_resolver)?;
        let tts = self.tts.build(&self.model_resolver)?;
        let mut builder =
            EngineBuilder::new(vad, stt, llm, tts).with_tool_timeout(self.tool_timeout);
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
    /// side tool dispatch don't apply.
    pub fn build_agent<B>(
        self,
        brain: B,
    ) -> Result<BrainEngineBuilder<VadBackend, SttBackend, B, TtsBackend>>
    where
        B: Brain + Send + 'static,
    {
        let vad = self.vad.build(&self.model_resolver)?;
        let stt = self.stt.build(&self.model_resolver)?;
        let tts = self.tts.build(&self.model_resolver)?;
        Ok(BrainEngineBuilder::new(vad, stt, brain, tts))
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
            .with_tool_timeout(Duration::from_secs(5));

        assert!(matches!(cfg.stt, SttChoice::Mock { ref text } if text == "custom"));
        assert!(matches!(cfg.llm, LlmChoice::Mock { n_ctx: 8_192 }));
        assert_eq!(cfg.tool_timeout, Duration::from_secs(5));
    }
}
