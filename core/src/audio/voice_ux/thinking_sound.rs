//! Thinking-sound config.
//!
//! Sibling to [`crate::audio::voice_ux::filler`] but with a different
//! shape — the filler plays *one* phrase to break dead air, the
//! thinking sound *loops* a soft ambient signal (typing, breath, low
//! noise) until the first real TTS frame reaches the sink. Mirrors
//! voixful's `_await_first_audio` loop in
//! `voixful/src/voixful/turn_pipeline.py:189-222`.
//!
//! Why both? They have different jobs:
//!   * Filler is *meaningful audio* — "Sure," "Let me think." — that
//!     fills a short gap with something the user might mistake for
//!     the actual reply starting.
//!   * Thinking sound is *non-meaningful ambient* — masks arbitrarily
//!     long synthesis waits without competing with the eventual reply.
//!
//! v1 ships two source shapes: disabled (default) and a programmatic
//! frame buffer the caller supplies. WAV-file source is reserved
//! alongside the greeting / filler audio-file decoder lands.

use crate::media::AudioFrame;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

/// Where the looping thinking sound comes from.
#[derive(Clone)]
pub enum ThinkingSoundSource {
    /// No thinking sound. Default. Engine plays nothing during synth
    /// waits.
    Disabled,
    /// Caller-supplied frames. Played in order, then looped from the
    /// start. Sample rate must match the engine's sink rate (check via
    /// `AudioSink::sample_rate()`); the orchestrator does not resample
    /// at run time.
    Frames(Arc<[AudioFrame]>),
    /// Pre-recorded audio file (WAV). Decoded at engine boot. Not yet
    /// supported — the audio-file decoder lands with the same work
    /// that unblocks `GreetingSource::AudioFile` / `FillerSource`'s
    /// audio-file variant. Setting this today logs a warning and
    /// disables the orchestrator for the session.
    AudioFile(PathBuf),
}

impl std::fmt::Debug for ThinkingSoundSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Disabled => f.write_str("Disabled"),
            Self::Frames(frames) => write!(f, "Frames({} frame(s))", frames.len()),
            Self::AudioFile(p) => write!(f, "AudioFile({p:?})"),
        }
    }
}

impl Default for ThinkingSoundSource {
    fn default() -> Self {
        Self::Disabled
    }
}

/// Full thinking-sound config.
#[derive(Clone, Debug)]
pub struct ThinkingSoundConfig {
    pub source: ThinkingSoundSource,
    /// Volume scalar applied to every sample before it reaches the
    /// sink. Below the assistant voice (typically 0.05–0.20) so the
    /// thinking sound sits *under* the eventual reply rather than
    /// competing with it. Out-of-range values are clamped at apply
    /// time, not here, so callers can pass values from a slider
    /// without pre-validation.
    pub gain: f32,
    /// Wait this long after `SpeechEnded` before starting the loop.
    /// Anything faster than this (small LLM, short reply) doesn't
    /// need masking; the loop would just flicker on for one frame
    /// and immediately get cancelled. Default 300 ms.
    pub grace_window: Duration,
}

impl Default for ThinkingSoundConfig {
    fn default() -> Self {
        Self {
            source: ThinkingSoundSource::Disabled,
            gain: 0.10,
            grace_window: Duration::from_millis(300),
        }
    }
}

impl ThinkingSoundConfig {
    /// Shorthand: caller-supplied frames at default gain + grace.
    pub fn frames(frames: impl Into<Arc<[AudioFrame]>>) -> Self {
        Self {
            source: ThinkingSoundSource::Frames(frames.into()),
            ..Self::default()
        }
    }

    /// Returns true if this config could plausibly produce audio. A
    /// non-empty `Frames` or `AudioFile` source counts; `Disabled`
    /// or `Frames` with zero frames does not. The engine uses this
    /// to decide whether to spawn the orchestrator task at all.
    pub fn is_enabled(&self) -> bool {
        match &self.source {
            ThinkingSoundSource::Disabled => false,
            ThinkingSoundSource::Frames(frames) => !frames.is_empty(),
            ThinkingSoundSource::AudioFile(_) => true,
        }
    }

    pub fn with_gain(mut self, gain: f32) -> Self {
        self.gain = gain;
        self
    }

    pub fn with_grace_window(mut self, grace: Duration) -> Self {
        self.grace_window = grace;
        self
    }
}

/// Ready-to-play looping buffer. Built once at engine boot from a
/// `ThinkingSoundConfig`; gain is **pre-applied** to the samples so
/// the orchestrator's hot loop just pushes frames without any
/// per-sample math.
#[derive(Clone)]
pub struct ThinkingSoundBuffer {
    pub frames: Arc<[AudioFrame]>,
}

/// Outcome of resolving a `ThinkingSoundConfig` against a sink rate.
/// `Disabled` is benign (config explicitly opted out). `Unsupported`
/// is also benign for now (AudioFile decode is deferred — same path
/// as the greeting / filler audio-file variants). `Error` is a real
/// configuration problem the builder should surface to the caller
/// instead of silently dropping the orchestrator: rate mismatches
/// and empty post-build frame lists produce no audio at run time and
/// are almost always an integration mistake.
pub enum ThinkingSoundBuildOutcome {
    Buffer(ThinkingSoundBuffer),
    Disabled,
    Unsupported,
    Error(anyhow::Error),
}

impl ThinkingSoundBuffer {
    /// Resolve the config into a playable buffer.
    ///
    /// `sink_rate` is taken from the engine's audio sink; we don't
    /// resample at run time. Callers supplying `Frames` at the
    /// wrong rate get an `Error` outcome the builder propagates as
    /// a hard failure (silent disablement of a configured surface
    /// is the fastest way to a "I configured X and it doesn't work"
    /// bug report). The next engine-boot pass that lands the audio-
    /// file decoder will own resample-to-sink-rate at decode time.
    pub fn build(config: &ThinkingSoundConfig, sink_rate: u32) -> ThinkingSoundBuildOutcome {
        use ThinkingSoundBuildOutcome::*;
        let raw = match &config.source {
            ThinkingSoundSource::Disabled => return Disabled,
            ThinkingSoundSource::Frames(frames) => frames.clone(),
            ThinkingSoundSource::AudioFile(path) => {
                tracing::warn!(
                    "engine: thinking-sound AudioFile {:?} not yet supported \
                     (audio-file decode lands with the greeting / filler \
                     decoder); thinking sound disabled for this session",
                    path
                );
                return Unsupported;
            }
        };

        if raw.is_empty() {
            return Error(anyhow::anyhow!(
                "thinking-sound Frames source is empty — supply at least \
                 one non-empty frame or use ThinkingSoundSource::Disabled"
            ));
        }

        let gain = config.gain.clamp(0.0, 1.0);

        let mut adapted: Vec<AudioFrame> = Vec::with_capacity(raw.len());
        for frame in raw.iter() {
            if frame.samples.is_empty() {
                continue;
            }
            if frame.sample_rate != sink_rate {
                return Error(anyhow::anyhow!(
                    "thinking-sound frames at {} Hz don't match sink rate \
                     {} Hz — pre-resample your buffer; the engine has no \
                     run-time resampler for this surface yet",
                    frame.sample_rate,
                    sink_rate,
                ));
            }
            let scaled: Vec<f32> = frame.samples.iter().map(|s| s * gain).collect();
            adapted.push(AudioFrame::new_mono(scaled, sink_rate));
        }

        if adapted.is_empty() {
            return Error(anyhow::anyhow!(
                "thinking-sound Frames source contained only empty frames"
            ));
        }
        Buffer(Self {
            frames: Arc::<[AudioFrame]>::from(adapted),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(n: usize, rate: u32) -> AudioFrame {
        AudioFrame::new_mono(vec![0.5; n], rate)
    }

    #[test]
    fn disabled_default_is_not_enabled() {
        assert!(!ThinkingSoundConfig::default().is_enabled());
    }

    #[test]
    fn frames_with_content_is_enabled() {
        let cfg = ThinkingSoundConfig::frames(vec![frame(100, 24_000)]);
        assert!(cfg.is_enabled());
    }

    #[test]
    fn frames_empty_is_not_enabled() {
        let cfg = ThinkingSoundConfig {
            source: ThinkingSoundSource::Frames(Arc::<[AudioFrame]>::from(vec![])),
            ..Default::default()
        };
        assert!(!cfg.is_enabled());
    }

    fn unwrap_buffer(o: ThinkingSoundBuildOutcome) -> ThinkingSoundBuffer {
        match o {
            ThinkingSoundBuildOutcome::Buffer(b) => b,
            other => panic!("expected Buffer outcome, got {}", outcome_kind(&other)),
        }
    }

    fn outcome_kind(o: &ThinkingSoundBuildOutcome) -> &'static str {
        match o {
            ThinkingSoundBuildOutcome::Buffer(_) => "Buffer",
            ThinkingSoundBuildOutcome::Disabled => "Disabled",
            ThinkingSoundBuildOutcome::Unsupported => "Unsupported",
            ThinkingSoundBuildOutcome::Error(_) => "Error",
        }
    }

    #[test]
    fn build_pre_applies_gain() {
        let cfg = ThinkingSoundConfig {
            source: ThinkingSoundSource::Frames(Arc::<[AudioFrame]>::from(vec![frame(
                4, 24_000,
            )])),
            gain: 0.5,
            ..Default::default()
        };
        let buf = unwrap_buffer(ThinkingSoundBuffer::build(&cfg, 24_000));
        for s in buf.frames[0].samples.iter() {
            assert!((s - 0.25).abs() < 1e-6, "expected 0.25, got {s}");
        }
    }

    #[test]
    fn build_errors_on_sample_rate_mismatch() {
        let cfg = ThinkingSoundConfig::frames(vec![frame(4, 16_000)]);
        let outcome = ThinkingSoundBuffer::build(&cfg, 24_000);
        assert!(matches!(outcome, ThinkingSoundBuildOutcome::Error(_)));
    }

    #[test]
    fn build_returns_disabled_when_disabled() {
        let cfg = ThinkingSoundConfig::default();
        let outcome = ThinkingSoundBuffer::build(&cfg, 24_000);
        assert!(matches!(outcome, ThinkingSoundBuildOutcome::Disabled));
    }

    #[test]
    fn build_clamps_negative_gain() {
        let cfg = ThinkingSoundConfig {
            source: ThinkingSoundSource::Frames(Arc::<[AudioFrame]>::from(vec![frame(
                4, 24_000,
            )])),
            gain: -0.5,
            ..Default::default()
        };
        let buf = unwrap_buffer(ThinkingSoundBuffer::build(&cfg, 24_000));
        for s in buf.frames[0].samples.iter() {
            assert_eq!(*s, 0.0);
        }
    }
}
