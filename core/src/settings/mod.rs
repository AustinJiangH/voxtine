//! End-user settings — categorised, mutable, frontend-friendly.
//!
//! `Settings` is the value an app (CLI, desktop UI, integration test)
//! constructs, mutates, and hands to the engine. It separates "what
//! does the user want" from "what backend instances does the engine
//! need to instantiate" — that second concern lives in
//! [`crate::config::EngineConfig`], which is built from a `Settings`
//! via the engine builder.
//!
//! Why split: an app reading settings from a TOML file or a UI form
//! shouldn't have to construct backend `*Choice` enums by hand and
//! shouldn't carry the model-resolver tree shape in its data model.
//! `Settings` is plain data; `EngineConfig` is the boxed/feature-gated
//! decisions the engine consumes.
//!
//! Categorisation:
//!
//! ```text
//! Settings
//! ├── models     — cache dir, per-model relative paths
//! ├── audio      — input/output device hints, gain, sample rate
//! ├── vad        — Silero/Energy choice + thresholds
//! ├── denoise    — backend choice (None today)
//! ├── stt        — backend choice + tunables (pre_roll_ms, …)
//! ├── tts        — backend choice + voice + chunking
//! └── llm        — backend choice + sampling params + system prompt
//! ```
//!
//! Each category has its own `Default` so apps can override only the
//! piece they care about (`Settings { audio: my_audio,
//! ..Settings::default() }`). The top-level `Default` composes all of
//! them.
//!
//! `Settings` is `Clone + Debug` so apps can snapshot it for logging
//! or undo. Persistence (TOML/JSON) is intentionally out of scope here
//! — when a UI grows that need, derive `serde::Serialize` /
//! `Deserialize` on the structs at that point. No serde dep today.

pub mod audio;
pub mod denoise;
pub mod llm;
pub mod mcp;
pub mod models;
pub mod stt;
pub mod tts;
pub mod vad;

pub use audio::AudioSettings;
pub use denoise::DenoiseSettings;
pub use llm::LlmSettings;
pub use mcp::{McpServerSettings, McpSettings, McpTransportKind};
pub use models::ModelsSettings;
pub use stt::SttSettings;
pub use tts::TtsSettings;
pub use vad::VadSettings;

#[derive(Debug, Clone, Default)]
pub struct Settings {
    pub models: ModelsSettings,
    pub audio: AudioSettings,
    pub vad: VadSettings,
    pub denoise: DenoiseSettings,
    pub stt: SttSettings,
    pub tts: TtsSettings,
    pub llm: LlmSettings,
    /// MCP server list. Default empty (no MCP). `Settings::
    /// to_engine_config()` does NOT auto-connect these — the caller
    /// builds a registry via `McpSettings::build_registry().await`
    /// (async) and hands it to `EngineBuilder::with_mcp_registry`.
    /// Translator integration lands in `feat/mcp-multi-server-m2`
    /// alongside settings persistence.
    pub mcp: McpSettings,
}

impl Settings {
    /// Same as [`Default::default`] — kept as a method for consistency
    /// with the rest of the config layer (`EngineConfig::new()` etc.).
    pub fn new() -> Self {
        Self::default()
    }

    /// Translate user-facing settings into a runtime `EngineConfig`.
    ///
    /// Returns an error when the user selected a backend that wasn't
    /// compiled in (`SttBackendKind::WhisperOnnx` without the
    /// `arch-whisper-onnx` feature, etc.) — the frontend can show this
    /// as a "this build doesn't support that backend" message.
    pub fn to_engine_config(&self) -> anyhow::Result<crate::config::EngineConfig> {
        use crate::audio::{AudioDriverConfig, PlaybackConfig};
        use crate::config::{EngineConfig, ModelResolver};

        let resolver = ModelResolver::empty().with_priority_path(&self.models.cache_dir);

        let capture = AudioDriverConfig {
            sample_rate: self.audio.capture_sample_rate,
            channels: self.audio.capture_channels,
            buffer_size: 1024,
            gain: self.audio.capture_gain,
        };

        let playback = PlaybackConfig {
            sample_rate: self.audio.capture_sample_rate,
            channels: self.audio.capture_channels,
        };

        let mut cfg = EngineConfig::new()
            .with_vad(vad::build_choice(&self.vad, &self.models)?)
            .with_stt(stt::build_choice(&self.stt, &self.models)?)
            .with_llm(llm::build_choice(&self.llm, &self.models)?)
            .with_tts(tts::build_choice(&self.tts, &self.models)?)
            .with_capture(capture)
            .with_playback(playback)
            .with_model_resolver(resolver);
        // LlmSettings carries the system prompt as a plain String for
        // serde-friendliness; the empty default means "no prompt." Map
        // accordingly so a frontend that clears the field doesn't end
        // up sending an empty system message to the model.
        if !self.llm.system_prompt.is_empty() {
            cfg = cfg.with_system_prompt(self.llm.system_prompt.clone());
        }
        Ok(cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_settings_constructs_without_panic() {
        let s = Settings::default();
        // Each category should have a sensible default that doesn't
        // require any model file to exist on disk yet — a frontend
        // reading these into form widgets shouldn't fault.
        assert!(s.audio.capture_gain > 0.0);
        assert!(s.vad.start_threshold > 0.0 && s.vad.start_threshold <= 1.0);
        assert!(s.stt.pre_roll_ms > 0);
        assert!(s.llm.n_ctx >= 1024);
    }

    #[test]
    fn category_default_can_be_overridden_in_isolation() {
        let s = Settings {
            audio: AudioSettings {
                capture_gain: 4.0,
                ..AudioSettings::default()
            },
            ..Settings::default()
        };
        assert_eq!(s.audio.capture_gain, 4.0);
        // Other categories untouched
        assert_eq!(s.vad.start_threshold, VadSettings::default().start_threshold);
    }
}
