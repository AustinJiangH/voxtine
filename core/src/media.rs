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

use std::sync::Arc;
use std::time::{Duration, Instant};

/// A chunk of PCM audio flowing through the system — mic capture, TTS
/// output, telephone adapter ingress, etc. Samples are `f32` in the
/// `[-1.0, 1.0]` range.
///
/// Samples are held in an `Arc<[f32]>` so cloning a frame is O(1) —
/// multi-consumer fan-out (tests, tees, logging sinks) doesn't copy
/// the audio buffer. Constructing from a `Vec<f32>` reuses the Vec's
/// allocation via the `Vec -> Arc<[T]>` conversion in std, so capture
/// callbacks still build a single allocation per frame.
#[derive(Debug, Clone)]
pub struct AudioFrame {
    /// Mono or interleaved multi-channel PCM, channel count governed
    /// by `channels`. Capture downmixes to mono at the driver; TTS
    /// emits mono; transport adapters may emit multi-channel but
    /// should downmix before feeding the pipeline.
    pub samples: Arc<[f32]>,
    pub sample_rate: u32,
    pub channels: u16,
    /// When the first sample of this frame entered the process (mic
    /// callback stamp, synthesis completion, packet receive, etc.).
    pub timestamp: Instant,
}

impl AudioFrame {
    pub fn new_mono(samples: impl Into<Arc<[f32]>>, sample_rate: u32) -> Self {
        Self {
            samples: samples.into(),
            sample_rate,
            channels: 1,
            timestamp: Instant::now(),
        }
    }

    pub fn new(samples: impl Into<Arc<[f32]>>, sample_rate: u32, channels: u16) -> Self {
        Self {
            samples: samples.into(),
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

    #[test]
    fn clone_shares_sample_buffer() {
        let f1 = AudioFrame::new_mono(vec![0.1, 0.2, 0.3], 16_000);
        assert_eq!(Arc::strong_count(&f1.samples), 1);
        let f2 = f1.clone();
        // Both frames point to the same allocation.
        assert_eq!(Arc::strong_count(&f1.samples), 2);
        assert!(Arc::ptr_eq(&f1.samples, &f2.samples));
    }
}
