//! Engine-side greeting prerender.
//!
//! Lifted out of `engine/direct.rs` so Direct + Agent can share a
//! single implementation (Phase C of the engine unification refactor).
//! The runtime-side playback (`RunningEngine::play_greeting_if_configured`)
//! already lives on the shared `RunningEngineCore`; only the
//! builder-side prerender was Direct-only before this module landed.

use crate::audio::voice_ux::greeting::{GreetingConfig, GreetingSource};
use crate::inference::traits::TtsProvider;
use crate::media::AudioFrame;
use std::sync::Arc;

/// Prerender all text variants of a [`GreetingConfig`] into cached
/// audio frame banks. Returns `(text, Arc<[AudioFrame]>)` pairs that
/// `RunningEngine::play_greeting_if_configured` looks up by text at
/// `start_conversation` time.
///
/// Returns an empty `Vec` if the config is disabled, has no
/// prerenderable variants ([`GreetingSource::Custom`] /
/// [`GreetingSource::AudioFile`] fall through to the live synth path),
/// or all text variants are blank.
///
/// Synchronous and CPU-heavy — runs the TTS backend once per phrase.
/// Called once at `builder.run()` time, before the TTS moves into the
/// synth task.
pub(crate) fn prerender_if_enabled<T: TtsProvider>(
    config: &GreetingConfig,
    tts: &mut T,
    sink_rate: u32,
) -> Vec<(String, Arc<[AudioFrame]>)> {
    if !config.is_enabled() {
        return Vec::new();
    }
    let texts: Vec<String> = match &config.source {
        GreetingSource::Text(t) if !t.trim().is_empty() => vec![t.clone()],
        GreetingSource::TextVariants(v) => {
            v.iter().filter(|s| !s.trim().is_empty()).cloned().collect()
        }
        // AudioFile + Custom fall through to live synth at start_conversation.
        _ => Vec::new(),
    };
    let texts_filtered: Vec<String> = texts.into_iter().filter(|t| !t.trim().is_empty()).collect();
    if texts_filtered.is_empty() {
        return Vec::new();
    }
    log::info!(
        "engine: pre-rendering {} greeting phrase(s) at {} Hz",
        texts_filtered.len(),
        sink_rate
    );
    let started = std::time::Instant::now();
    // Per-phrase loop instead of one batched `prerender_phrases` call:
    // the batched helper drops phrases that synthesise to zero samples
    // or error, but doesn't tell the caller WHICH phrases were dropped.
    // Pairing input text → output frames via `texts.zip(bank)` is
    // therefore unsafe — a single dropped phrase misaligns every
    // subsequent (text, frames) pair, and `play_greeting_if_configured`
    // looks up by exact text. Running the prerender per phrase keeps
    // the (text, frames) pairing atomic; for greetings (typically 1–3
    // variants) the per-call overhead is negligible.
    let mut out: Vec<(String, Arc<[AudioFrame]>)> = Vec::with_capacity(texts_filtered.len());
    for text in texts_filtered {
        let bank =
            crate::audio::voice_ux::prerender_phrases(tts, std::slice::from_ref(&text), sink_rate);
        match bank.phrases.into_iter().next() {
            Some(frames) => out.push((text, frames)),
            None => log::warn!(
                "engine: greeting phrase {text:?} produced no audio; \
                 falling through to live synth at start_conversation"
            ),
        }
    }
    log::info!(
        "engine: greeting prerender done in {:.1}s ({} phrase(s) cached)",
        started.elapsed().as_secs_f32(),
        out.len(),
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::voice_ux::greeting::GreetingSource;
    use anyhow::Result;
    use std::path::PathBuf;

    /// Minimal mock TTS that emits one short silent frame per call.
    /// Avoids pulling real models into the unit-test path.
    struct SilentTts {
        sample_rate: u32,
    }

    impl TtsProvider for SilentTts {
        fn sample_rate(&self) -> u32 {
            self.sample_rate
        }

        fn synthesize(&mut self, _text: &str) -> Result<AudioFrame> {
            Ok(AudioFrame::new_mono(vec![0.0; 16], self.sample_rate))
        }
    }

    #[test]
    fn disabled_config_returns_empty() {
        let cfg = GreetingConfig::default();
        let mut tts = SilentTts {
            sample_rate: 16_000,
        };
        let out = prerender_if_enabled(&cfg, &mut tts, 16_000);
        assert!(out.is_empty());
    }

    #[test]
    fn text_variant_returns_one_entry() {
        let cfg = GreetingConfig::text("hello there");
        let mut tts = SilentTts {
            sample_rate: 16_000,
        };
        let out = prerender_if_enabled(&cfg, &mut tts, 16_000);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, "hello there");
        assert!(!out[0].1.is_empty(), "frame bank should be non-empty");
    }

    #[test]
    fn text_variants_returns_n_entries() {
        let cfg = GreetingConfig::variants(["hi", "hey", "hello"]);
        let mut tts = SilentTts {
            sample_rate: 16_000,
        };
        let out = prerender_if_enabled(&cfg, &mut tts, 16_000);
        assert_eq!(out.len(), 3);
        let texts: Vec<&str> = out.iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(texts, vec!["hi", "hey", "hello"]);
    }

    #[test]
    fn audio_file_source_returns_empty() {
        let cfg = GreetingConfig::audio_file(PathBuf::from("./does_not_matter.wav"));
        let mut tts = SilentTts {
            sample_rate: 16_000,
        };
        let out = prerender_if_enabled(&cfg, &mut tts, 16_000);
        assert!(
            out.is_empty(),
            "AudioFile greetings fall through to live path, no prerender"
        );
    }

    #[test]
    fn custom_source_returns_empty() {
        let cfg = GreetingConfig {
            source: GreetingSource::Custom(Arc::new(|| String::from("dynamic greeting"))),
        };
        let mut tts = SilentTts {
            sample_rate: 16_000,
        };
        let out = prerender_if_enabled(&cfg, &mut tts, 16_000);
        assert!(
            out.is_empty(),
            "Custom greetings can't be prerendered (closure runs per call)"
        );
    }

    #[test]
    fn whitespace_only_texts_filtered_out() {
        let cfg = GreetingConfig::variants(["", "   ", "hi", "\t\n"]);
        let mut tts = SilentTts {
            sample_rate: 16_000,
        };
        let out = prerender_if_enabled(&cfg, &mut tts, 16_000);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, "hi");
    }

    #[test]
    fn empty_text_variant_returns_empty() {
        let cfg = GreetingConfig::text("");
        let mut tts = SilentTts {
            sample_rate: 16_000,
        };
        let out = prerender_if_enabled(&cfg, &mut tts, 16_000);
        assert!(out.is_empty());
    }

    #[test]
    fn all_whitespace_variants_returns_empty() {
        let cfg = GreetingConfig::variants::<_, &str>(["", "   ", "\t"]);
        let mut tts = SilentTts {
            sample_rate: 16_000,
        };
        let out = prerender_if_enabled(&cfg, &mut tts, 16_000);
        assert!(out.is_empty());
    }
}
