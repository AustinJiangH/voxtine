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

    /// Shorthand: a built-in soft "breath" loop generated at the
    /// requested sink rate. Two-second buffer of low-amplitude
    /// brown-noise-ish ambient — safe to use as a default in apps
    /// that don't ship their own audio. Gain defaults to 0.06 (well
    /// below the assistant voice).
    ///
    /// Cheap one-shot: ~96 KB per build at 24 kHz. Build once at
    /// engine boot and reuse the resulting `ThinkingSoundConfig`
    /// across reconfigurations.
    pub fn soft_breath(sink_rate: u32) -> Self {
        let frames = generate_soft_breath_frames(sink_rate);
        Self {
            source: ThinkingSoundSource::Frames(frames),
            gain: 0.06,
            grace_window: Duration::from_millis(300),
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

/// Synthesise a 2 s "soft breath" loop at `sink_rate`. The signal is
/// a low-pass-filtered random walk (brown-noise approximation) at
/// peak amplitude ~0.5 — gain in `ThinkingSoundConfig` further
/// attenuates at apply time. Chunked into 100 ms frames so the
/// orchestrator's cancel latency stays bounded by frame size.
fn generate_soft_breath_frames(sink_rate: u32) -> Arc<[AudioFrame]> {
    use std::time::SystemTime;

    let total_samples = (sink_rate as usize) * 2;
    let frame_samples = (sink_rate as usize) / 10; // 100 ms per frame
    let seed = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0xCAFEBABE)
        | 1; // ensure non-zero seed for the LCG

    // 32-bit LCG (Numerical Recipes constants). Deterministic given
    // a seed; we don't need cryptographic quality, just unbiased
    // jitter for the noise floor.
    let mut state: u32 = seed;
    let mut next_unit = || -> f32 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // Map to [-1.0, 1.0).
        (state as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    // Random walk + leaky integrator → brown-ish noise with most
    // energy in the low-mid band. Bound the walk so it can't drift
    // out of the [-0.5, 0.5] target envelope.
    let mut samples = Vec::with_capacity(total_samples);
    let mut value: f32 = 0.0;
    for _ in 0..total_samples {
        value = (value * 0.97) + next_unit() * 0.03;
        samples.push(value.clamp(-0.5, 0.5));
    }

    // Overlap-add to make the loop seam click-free. Two end-of-loop
    // ramps to zero would only zero the *amplitude* at the seam —
    // they don't eliminate the first-derivative discontinuity that
    // the ear hears as a faint periodic tick at 0.5 Hz. Instead:
    // generate `total_samples + tail` samples, then mix the last
    // `tail` samples back into the first `tail` positions with a
    // linear cross-fade. The resulting buffer's last sample matches
    // its first sample's neighbourhood, so the loop seam is
    // continuous in both value and slope.
    let tail = (sink_rate as usize) / 20; // 50 ms cross-fade
    let extra = tail.min(samples.len() / 4);
    let mut tail_samples = Vec::with_capacity(extra);
    for _ in 0..extra {
        value = (value * 0.97) + next_unit() * 0.03;
        tail_samples.push(value.clamp(-0.5, 0.5));
    }
    for i in 0..extra {
        let t = i as f32 / extra as f32;
        // At i=0: full tail, no head. At i=extra-1: full head, no tail.
        // Crosses through equal-power-ish at the midpoint.
        samples[i] = samples[i] * t + tail_samples[i] * (1.0 - t);
    }

    // Chunk into frame-sized AudioFrames.
    let mut frames: Vec<AudioFrame> = Vec::with_capacity(total_samples / frame_samples + 1);
    for chunk in samples.chunks(frame_samples) {
        if chunk.is_empty() {
            continue;
        }
        frames.push(AudioFrame::new_mono(chunk.to_vec(), sink_rate));
    }
    Arc::<[AudioFrame]>::from(frames)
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
    fn soft_breath_produces_buildable_buffer() {
        // The shipped default for apps that don't supply their own
        // audio. Must build at the requested sink rate, produce at
        // least ~1 s of audio (we ask for 2 s), and stay within the
        // ±1.0 sample range so playback can't clip.
        let cfg = ThinkingSoundConfig::soft_breath(24_000);
        assert!(cfg.is_enabled());
        let buf = unwrap_buffer(ThinkingSoundBuffer::build(&cfg, 24_000));
        let total: usize = buf.frames.iter().map(|f| f.samples.len()).sum();
        assert!(total >= 24_000, "want ≥1 s, got {total} samples");
        for f in buf.frames.iter() {
            for s in f.samples.iter() {
                assert!(s.is_finite() && s.abs() <= 1.0, "out-of-range sample: {s}");
            }
        }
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
