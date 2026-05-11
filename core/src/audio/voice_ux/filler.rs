//! Filler audio types.
//!
//! **M1 status:** types are defined so the settings layer and future
//! UI can be built against them. **The orchestrator that actually
//! plays filler lands in a follow-up commit.** Today the engine
//! ignores `FillerConfig` entirely — it's wired through the builder
//! but doesn't trigger any audio yet.
//!
//! ## What filler audio does (when the orchestrator ships)
//!
//! When a turn produces long silence (slow LLM TTFT, Tier-B/C MCP
//! tool call, slow STT), the engine plays a short "thinking" sound
//! so the user doesn't wonder if the agent is stuck. The sound
//! starts `grace_window_ms` after SpeechEnded, plays continuously
//! until real output arrives (or `max_play_duration_secs` elapses),
//! and is cancelled by barge-in exactly like regular TTS.
//!
//! ## Configurability for the eventual UI
//!
//! A settings pane can:
//! * Toggle filler on/off ([`FillerSource::Disabled`]).
//! * Let the user pick a preset from the default phrase bank
//!   ([`FillerSource::TtsPhrases`]).
//! * Let the user upload a custom WAV file ([`FillerSource::AudioFile`])
//!   — for example a soft chime or room tone.
//! * Offer `Adaptive` which picks the right source automatically
//!   based on the expected wait ("0-500ms: silence; 500ms-2s: phrase;
//!   >2s: looping ambience"). See
//!   `2026-04-23 Voice UX Polish.md` for the full tier mapping.
//!
//! Programmatic callers (tests, advanced integrations) use
//! [`FillerSource::Custom`] with a trait object for full control.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

/// A source of filler audio. Designed for future serde persistence —
/// each variant is a simple shape the UI can render as a radio-group
/// option + file picker.
#[derive(Clone)]
pub enum FillerSource {
    /// No filler. Silence during slow turns. Default.
    Disabled,
    /// Pool of TTS phrases pre-rendered at engine boot. On fire, one
    /// is picked (same variety logic as greeting variants). Typical
    /// phrases: "hmm", "let me think", "one moment", "checking that
    /// for you". Light, non-intrusive.
    TtsPhrases(Vec<String>),
    /// Pre-recorded audio file. Played as-is when filler fires. Good
    /// for soft chimes, room tone, branded "processing" sounds.
    /// The UI's "upload custom" path surfaces here.
    AudioFile(PathBuf),
    /// Adaptive: engine picks the right source based on expected
    /// wait (known when MCP tool tier is available; falls back to
    /// phrase pool otherwise). Default-sensible for most apps.
    Adaptive {
        phrases: Vec<String>,
        ambience: Option<PathBuf>,
    },
    /// Programmatic source: caller supplies a trait object producing
    /// `AudioFrame`s on demand. For tests and advanced integrations
    /// that want full control over what plays.
    Custom(Arc<dyn FillerAudioSource>),
}

impl std::fmt::Debug for FillerSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Disabled => f.write_str("Disabled"),
            Self::TtsPhrases(v) => write!(f, "TtsPhrases({v:?})"),
            Self::AudioFile(p) => write!(f, "AudioFile({p:?})"),
            Self::Adaptive { phrases, ambience } => {
                write!(
                    f,
                    "Adaptive {{ phrases: {phrases:?}, ambience: {ambience:?} }}"
                )
            }
            Self::Custom(_) => f.write_str("Custom(..)"),
        }
    }
}

impl Default for FillerSource {
    fn default() -> Self {
        Self::Disabled
    }
}

/// Trait for programmatic filler sources. The engine's filler
/// orchestrator (future work) calls `fetch()` when filler fires and
/// receives a stream of audio frames to push to the sink. Returning
/// `None` ends playback (or the orchestrator stops when real audio
/// arrives — whichever is first).
pub trait FillerAudioSource: Send + Sync {
    /// Fetch the next chunk of filler audio. `None` = no more audio.
    /// Called repeatedly while filler is active.
    fn fetch(&self) -> Option<crate::media::AudioFrame>;
}

/// Full filler config.
#[derive(Clone, Debug)]
pub struct FillerConfig {
    pub source: FillerSource,
    /// How long after SpeechEnded to wait before firing filler. Keeps
    /// filler from playing on fast turns where real audio arrives
    /// quickly. Default 500ms.
    pub grace_window: Duration,
    /// Maximum continuous duration of filler playback. Prevents
    /// runaway tool calls from leaving filler audio looping
    /// indefinitely. Default 30s.
    pub max_play_duration: Duration,
}

impl Default for FillerConfig {
    fn default() -> Self {
        Self {
            source: FillerSource::Disabled,
            grace_window: Duration::from_millis(500),
            max_play_duration: Duration::from_secs(30),
        }
    }
}

impl FillerConfig {
    /// Convenience: a pool of TTS phrases. Shorthand for the most
    /// common configuration.
    pub fn tts_phrases<I, S>(phrases: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            source: FillerSource::TtsPhrases(phrases.into_iter().map(|s| s.into()).collect()),
            ..Self::default()
        }
    }

    /// Convenience: a single audio file.
    pub fn audio_file(path: impl Into<PathBuf>) -> Self {
        Self {
            source: FillerSource::AudioFile(path.into()),
            ..Self::default()
        }
    }

    /// Override the grace window.
    pub fn with_grace_window(mut self, d: Duration) -> Self {
        self.grace_window = d;
        self
    }

    /// Override the max play duration.
    pub fn with_max_play_duration(mut self, d: Duration) -> Self {
        self.max_play_duration = d;
        self
    }

    pub fn is_enabled(&self) -> bool {
        !matches!(self.source, FillerSource::Disabled)
    }

    /// Convenience: "turn filler on with the default phrase bank".
    /// What the demo + settings UI's "stock filler" switch produces.
    pub fn default_phrases() -> Self {
        Self::tts_phrases(DEFAULT_FILLER_PHRASES.iter().map(|s| s.to_string()))
    }

    /// Resolve to the list of phrases the orchestrator should
    /// pre-render at boot. Returns `None` for non-TTS sources (audio
    /// file / custom) or when the source is disabled — callers fall
    /// back to those code paths separately. `Adaptive` returns its
    /// inner phrase pool so the orchestrator can pre-render that
    /// portion; ambience handling ships separately.
    pub fn phrase_pool(&self) -> Option<Vec<String>> {
        match &self.source {
            FillerSource::Disabled => None,
            FillerSource::TtsPhrases(v) => Some(v.clone()),
            FillerSource::Adaptive { phrases, .. } => Some(phrases.clone()),
            FillerSource::AudioFile(_) | FillerSource::Custom(_) => None,
        }
    }
}

/// Default phrase bank the UI can offer as "use the stock phrases".
/// Short, non-committal, language-agnostic-ish (still English). The
/// UI can add per-language banks in future work.
pub const DEFAULT_FILLER_PHRASES: &[&str] = &[
    "hmm",
    "let me think",
    "one moment",
    "checking that",
    "just a sec",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_disabled() {
        let c = FillerConfig::default();
        assert!(!c.is_enabled());
        assert!(matches!(c.source, FillerSource::Disabled));
    }

    #[test]
    fn tts_phrases_shorthand_builds_correctly() {
        let c = FillerConfig::tts_phrases(["hmm", "one sec"]);
        assert!(c.is_enabled());
        if let FillerSource::TtsPhrases(v) = &c.source {
            assert_eq!(v, &vec!["hmm".to_string(), "one sec".to_string()]);
        } else {
            panic!("expected TtsPhrases");
        }
        assert_eq!(c.grace_window, Duration::from_millis(500));
        assert_eq!(c.max_play_duration, Duration::from_secs(30));
    }

    #[test]
    fn audio_file_shorthand_builds_correctly() {
        let c = FillerConfig::audio_file("./hmm.wav");
        assert!(c.is_enabled());
        if let FillerSource::AudioFile(p) = &c.source {
            assert_eq!(p.to_string_lossy(), "./hmm.wav");
        } else {
            panic!("expected AudioFile");
        }
    }

    #[test]
    fn builder_overrides_durations() {
        let c = FillerConfig::tts_phrases(["hmm"])
            .with_grace_window(Duration::from_millis(250))
            .with_max_play_duration(Duration::from_secs(10));
        assert_eq!(c.grace_window, Duration::from_millis(250));
        assert_eq!(c.max_play_duration, Duration::from_secs(10));
    }

    #[test]
    fn default_phrase_bank_is_non_empty() {
        assert!(!DEFAULT_FILLER_PHRASES.is_empty());
        for p in DEFAULT_FILLER_PHRASES {
            assert!(!p.trim().is_empty(), "phrase bank entry empty: {p:?}");
        }
    }
}
