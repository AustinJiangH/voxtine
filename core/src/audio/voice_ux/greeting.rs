//! Greeting: the phrase the engine speaks at conversation start.
//!
//! Plays once per `RunningEngine::start_conversation()` call. Routes
//! through the existing TTS worker + sink, so barge-in cancels it
//! (the user can start talking immediately and the greeting cuts off
//! cleanly).
//!
//! ## Configurability for the eventual UI
//!
//! `GreetingConfig::source` is the `GreetingSource` enum. A future
//! settings pane can:
//! * Show a text field for [`GreetingSource::Text`].
//! * Show a "cycle through these phrases" list for
//!   [`GreetingSource::TextVariants`].
//! * Show a file picker for [`GreetingSource::AudioFile`] — user
//!   uploads a pre-recorded WAV / MP3 and the engine loads + plays it
//!   as-is (no TTS). Useful for voice-branded greetings.
//!
//! Programmatic callers can also construct `GreetingSource::Custom`
//! — they hand in a function that returns the text to speak; useful
//! when the greeting should depend on time of day, user state, etc.

use std::path::PathBuf;
use std::sync::Arc;

/// What the greeting should say / sound like. Designed for serde-
/// friendly serialisation once `feat/settings-persistence` lands —
/// each variant is a simple, round-trippable shape.
#[derive(Clone)]
pub enum GreetingSource {
    /// No greeting. Default. Engine boots silent.
    Disabled,
    /// One fixed phrase, TTS-rendered at boot and played on every
    /// start_conversation.
    Text(String),
    /// A list of phrases — one picked pseudo-randomly per start, or
    /// cycled through in order (implementation detail). Prevents the
    /// greeting from feeling robotic after a dozen starts.
    TextVariants(Vec<String>),
    /// Pre-recorded audio file (WAV / FLAC / any format the engine's
    /// decoder supports — M2 will add a small shim; M1 accepts WAV
    /// only). Played as-is, no TTS. Path is resolved relative to CWD
    /// unless absolute.
    AudioFile(PathBuf),
    /// Programmatic source: caller supplies a closure producing the
    /// text to speak each time. Engine calls it once per
    /// start_conversation. Lets tests and advanced integrations
    /// dynamically choose greetings (time of day, user name from
    /// settings, etc.) without having to pre-enumerate.
    Custom(Arc<dyn Fn() -> String + Send + Sync + 'static>),
}

impl std::fmt::Debug for GreetingSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Disabled => f.write_str("Disabled"),
            Self::Text(t) => write!(f, "Text({t:?})"),
            Self::TextVariants(v) => write!(f, "TextVariants({v:?})"),
            Self::AudioFile(p) => write!(f, "AudioFile({p:?})"),
            Self::Custom(_) => f.write_str("Custom(..)"),
        }
    }
}

impl Default for GreetingSource {
    fn default() -> Self {
        Self::Disabled
    }
}

/// Full greeting config. Currently just wraps `GreetingSource` so the
/// shape stays open for M2 additions (per-language pools, skip-if-
/// returning-user, etc.) without breaking the builder API.
#[derive(Clone, Debug, Default)]
pub struct GreetingConfig {
    pub source: GreetingSource,
}

impl GreetingConfig {
    /// Shorthand: a single fixed phrase.
    pub fn text(s: impl Into<String>) -> Self {
        Self {
            source: GreetingSource::Text(s.into()),
        }
    }

    /// Shorthand: cycle through a pool.
    pub fn variants<I, S>(phrases: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            source: GreetingSource::TextVariants(
                phrases.into_iter().map(|s| s.into()).collect(),
            ),
        }
    }

    /// Shorthand: pre-recorded audio file.
    pub fn audio_file(path: impl Into<PathBuf>) -> Self {
        Self {
            source: GreetingSource::AudioFile(path.into()),
        }
    }

    /// Returns true if this config would produce audio (i.e. not
    /// [`GreetingSource::Disabled`] and — for variants — non-empty
    /// list). The engine uses this to skip the greeting path entirely
    /// when there's nothing to say.
    pub fn is_enabled(&self) -> bool {
        match &self.source {
            GreetingSource::Disabled => false,
            GreetingSource::Text(t) => !t.trim().is_empty(),
            GreetingSource::TextVariants(v) => v.iter().any(|p| !p.trim().is_empty()),
            GreetingSource::AudioFile(_) => true,
            GreetingSource::Custom(_) => true,
        }
    }

    /// Resolve to a concrete utterance to speak this time. Returns
    /// `None` if disabled or empty. Text and AudioFile paths are
    /// returned via the enum so the engine can route text → TTS vs
    /// audio-file → decoder-then-sink.
    ///
    /// Variant selection: stateless "pick one" — in M1 we just rotate
    /// based on a nanosecond-level clock, which in practice is
    /// effectively random for human-perceptible purposes. Future work
    /// can track last-used index to cycle deterministically.
    pub fn resolve(&self) -> Option<ResolvedGreeting> {
        match &self.source {
            GreetingSource::Disabled => None,
            GreetingSource::Text(t) if !t.trim().is_empty() => {
                Some(ResolvedGreeting::Text(t.clone()))
            }
            GreetingSource::Text(_) => None,
            GreetingSource::TextVariants(v) => {
                let live: Vec<&String> =
                    v.iter().filter(|s| !s.trim().is_empty()).collect();
                if live.is_empty() {
                    return None;
                }
                let idx = pseudo_random_index(live.len());
                Some(ResolvedGreeting::Text(live[idx].clone()))
            }
            GreetingSource::AudioFile(p) => Some(ResolvedGreeting::AudioFile(p.clone())),
            GreetingSource::Custom(f) => {
                let t = f();
                if t.trim().is_empty() {
                    None
                } else {
                    Some(ResolvedGreeting::Text(t))
                }
            }
        }
    }
}

/// What the engine should actually play this time — either a string
/// to send through TTS or a pre-recorded file to load + push.
#[derive(Clone, Debug)]
pub enum ResolvedGreeting {
    Text(String),
    AudioFile(PathBuf),
}

/// Minimal pseudo-random index from the system clock nanoseconds.
/// Stateless, no RNG crate needed. Picks uniformly across `len` most
/// of the time — fine for cosmetic greeting variety.
fn pseudo_random_index(len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as usize)
        .unwrap_or(0);
    nanos % len
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_is_not_enabled() {
        let c = GreetingConfig::default();
        assert!(!c.is_enabled());
        assert!(c.resolve().is_none());
    }

    #[test]
    fn empty_text_is_not_enabled() {
        let c = GreetingConfig::text("");
        assert!(!c.is_enabled());
        assert!(c.resolve().is_none());
    }

    #[test]
    fn whitespace_only_text_is_not_enabled() {
        let c = GreetingConfig::text("   \n\t  ");
        assert!(!c.is_enabled());
        assert!(c.resolve().is_none());
    }

    #[test]
    fn text_resolves_to_itself() {
        let c = GreetingConfig::text("Hello!");
        assert!(c.is_enabled());
        match c.resolve() {
            Some(ResolvedGreeting::Text(t)) => assert_eq!(t, "Hello!"),
            other => panic!("expected Text, got {other:?}"),
        }
    }

    #[test]
    fn variants_resolve_to_one_from_the_list() {
        let pool = ["Hi there!", "Hey!", "Hello, what can I do for you?"];
        let c = GreetingConfig::variants(pool);
        assert!(c.is_enabled());
        // Run many resolves, every result should be in the pool.
        for _ in 0..50 {
            match c.resolve() {
                Some(ResolvedGreeting::Text(t)) => {
                    assert!(
                        pool.iter().any(|p| *p == t),
                        "resolved {t:?} not in original pool"
                    );
                }
                other => panic!("expected Text, got {other:?}"),
            }
        }
    }

    #[test]
    fn variants_skip_empty_entries() {
        let c = GreetingConfig::variants(["", "Hi!", "  "]);
        // Only "Hi!" is live, all resolves should return it.
        for _ in 0..10 {
            match c.resolve() {
                Some(ResolvedGreeting::Text(t)) => assert_eq!(t, "Hi!"),
                other => panic!("expected Text, got {other:?}"),
            }
        }
    }

    #[test]
    fn variants_all_empty_resolves_to_none() {
        let c = GreetingConfig::variants::<_, &str>(["", "  "]);
        assert!(!c.is_enabled());
        assert!(c.resolve().is_none());
    }

    #[test]
    fn audio_file_resolves_to_path() {
        use std::path::PathBuf;
        let c = GreetingConfig::audio_file(PathBuf::from("./greetings/hi.wav"));
        assert!(c.is_enabled());
        match c.resolve() {
            Some(ResolvedGreeting::AudioFile(p)) => {
                assert_eq!(p, PathBuf::from("./greetings/hi.wav"));
            }
            other => panic!("expected AudioFile, got {other:?}"),
        }
    }

    #[test]
    fn custom_closure_is_invoked_each_resolve() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let counter = Arc::new(AtomicUsize::new(0));
        let c = counter.clone();
        let config = GreetingConfig {
            source: GreetingSource::Custom(Arc::new(move || {
                let n = c.fetch_add(1, Ordering::Relaxed);
                format!("greeting {n}")
            })),
        };
        let first = config.resolve();
        let second = config.resolve();
        match (first, second) {
            (Some(ResolvedGreeting::Text(a)), Some(ResolvedGreeting::Text(b))) => {
                assert_ne!(a, b, "custom closure should produce distinct outputs");
            }
            other => panic!("expected two Text resolves, got {other:?}"),
        }
        assert_eq!(counter.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn custom_returning_empty_string_resolves_to_none() {
        let config = GreetingConfig {
            source: GreetingSource::Custom(Arc::new(|| String::new())),
        };
        assert!(config.resolve().is_none());
    }
}
