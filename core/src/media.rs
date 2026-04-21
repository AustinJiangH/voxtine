//! Typed media frames that travel between pipeline stages.
//!
//! The Overview design (Phase 4) specifies "zero-copy frames" as the
//! unit of exchange across the core. For the moment these are owning
//! wrappers (`Vec<f32>`, `String`) — the types are introduced now so
//! downstream code has a stable, typed contract. A future optimisation
//! can swap the backing storage for `Arc<[f32]>` / `Bytes` without
//! touching call sites.
//!
//! Every frame carries a timestamp so the latency spine works without
//! side-channel bookkeeping.

use std::time::{Duration, Instant};

/// A chunk of PCM audio flowing through the system — mic capture, TTS
/// output, telephone adapter ingress, etc. Samples are `f32` in the
/// `[-1.0, 1.0]` range.
#[derive(Debug, Clone)]
pub struct AudioFrame {
    /// Mono or interleaved multi-channel PCM, channel count governed by
    /// `channels`. Capture downmixes to mono at the driver; TTS emits
    /// mono; transport adapters may emit multi-channel but should
    /// downmix before feeding the pipeline.
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
    /// When the first sample of this frame entered the process (mic
    /// callback stamp, synthesis completion, packet receive, etc.).
    pub timestamp: Instant,
}

impl AudioFrame {
    pub fn new_mono(samples: Vec<f32>, sample_rate: u32) -> Self {
        Self {
            samples,
            sample_rate,
            channels: 1,
            timestamp: Instant::now(),
        }
    }

    pub fn new(samples: Vec<f32>, sample_rate: u32, channels: u16) -> Self {
        Self {
            samples,
            sample_rate,
            channels: channels.max(1),
            timestamp: Instant::now(),
        }
    }

    /// Approximate wall-clock duration of this frame.
    pub fn duration(&self) -> Duration {
        let frames = (self.samples.len() as u64) / (self.channels.max(1) as u64);
        let ms = frames.saturating_mul(1000) / (self.sample_rate.max(1) as u64);
        Duration::from_millis(ms)
    }

    pub fn frames_per_channel(&self) -> usize {
        self.samples.len() / self.channels.max(1) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

/// A token (or token fragment) emitted by the LLM.
#[derive(Debug, Clone)]
pub struct TokenFrame {
    pub text: String,
    pub emitted_at: Instant,
}

impl TokenFrame {
    pub fn now(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            emitted_at: Instant::now(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duration_of_16k_mono() {
        let f = AudioFrame::new_mono(vec![0.0; 16_000], 16_000);
        assert_eq!(f.duration(), Duration::from_millis(1000));
    }

    #[test]
    fn duration_of_stereo_is_per_channel() {
        let f = AudioFrame::new(vec![0.0; 32_000], 16_000, 2);
        assert_eq!(f.duration(), Duration::from_millis(1000));
        assert_eq!(f.frames_per_channel(), 16_000);
    }
}
