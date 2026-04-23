//! Voice Activity Detection.
//!
//! [`VadProvider`] is the trait the engine consumes; concrete
//! implementations live in sibling modules:
//!
//! * [`silero`] — Silero v5 ONNX. Production VAD. Hysteresis,
//!   periodic LSTM reset, heartbeat logging.
//! * [`energy`] — RMS-threshold fallback. Dependency-free, useful
//!   for smoke tests and demos where loading Silero ONNX isn't
//!   desired.
//!
//! Both engines share the [`VadState`] / [`VadDecision`] vocabulary
//! defined here; the trait gives the pipeline a single insertion
//! point regardless of which one is plugged in.

use crate::media::AudioFrame;
use anyhow::Result;

pub mod energy;
pub mod silero;

pub use energy::EnergyVad;
pub use silero::{
    silero_chunk_samples, silero_context_samples, VadConfig, VadEngine, SILERO_FRAME_SAMPLES,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VadState {
    Silence,
    Speech,
}

/// Result of one VAD evaluation. The state is what the pipeline acts
/// on; the probability is what the UI uses to drive a continuous
/// "Pulse Orb" responsiveness — high values when the user is mid-word,
/// low when silent. `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadDecision {
    pub state: VadState,
    pub probability: f32,
}

impl VadDecision {
    pub fn new(state: VadState, probability: f32) -> Self {
        Self {
            state,
            probability: probability.clamp(0.0, 1.0),
        }
    }
}

pub trait VadProvider {
    fn process(&mut self, frame: &AudioFrame) -> Result<VadDecision>;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockVad {
        is_speech: bool,
    }

    impl VadProvider for MockVad {
        fn process(&mut self, _frame: &AudioFrame) -> Result<VadDecision> {
            let state = if self.is_speech {
                VadState::Speech
            } else {
                VadState::Silence
            };
            let probability = if self.is_speech { 1.0 } else { 0.0 };
            Ok(VadDecision::new(state, probability))
        }
    }

    fn silent_frame(n: usize, rate: u32) -> AudioFrame {
        AudioFrame::new_mono(vec![0.0; n], rate)
    }

    #[test]
    fn test_mock_vad() {
        let mut vad = MockVad { is_speech: true };
        let decision = vad.process(&silent_frame(512, 16_000)).unwrap();
        assert_eq!(decision.state, VadState::Speech);
        assert_eq!(decision.probability, 1.0);
    }

    #[test]
    fn silero_chunk_and_context_sizes() {
        // Silero v5 spec: 16 kHz → 512+64, 8 kHz → 256+32. The pair of
        // helpers must agree per the published model contract; getting
        // these wrong is what produced the "peak prob ~0.3 for clean
        // speech" symptom that motivated the v5 context fix.
        assert_eq!(silero_chunk_samples(16_000), 512);
        assert_eq!(silero_context_samples(16_000), 64);
        assert_eq!(silero_chunk_samples(8_000), 256);
        assert_eq!(silero_context_samples(8_000), 32);
        // Unsupported rates fall back to the 16 kHz pairing on the
        // assumption the caller has resampled.
        assert_eq!(silero_chunk_samples(48_000), 512);
        assert_eq!(silero_context_samples(48_000), 64);
    }
}
