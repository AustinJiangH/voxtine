//! RMS-threshold VAD — dependency-free fallback.
//!
//! Useful for smoke tests and demos where loading Silero ONNX isn't
//! desired. Reuses the same hysteresis behaviour as
//! [`super::silero::VadEngine`] so transition semantics stay
//! consistent across the two engines.

use crate::audio::vad::{VadDecision, VadProvider, VadState};
use crate::media::AudioFrame;
use anyhow::Result;

pub struct EnergyVad {
    threshold_rms: f32,
    sample_rate: u32,
    state: VadState,
    consecutive_speech_frames: u32,
    silence_ms_accum: u32,
    min_speech_frames: u32,
    min_silence_duration_ms: u32,
}

impl EnergyVad {
    pub fn new(sample_rate: u32) -> Self {
        Self {
            threshold_rms: 0.015,
            sample_rate,
            state: VadState::Silence,
            consecutive_speech_frames: 0,
            silence_ms_accum: 0,
            min_speech_frames: 2,
            min_silence_duration_ms: 400,
        }
    }

    pub fn with_threshold(mut self, threshold_rms: f32) -> Self {
        self.threshold_rms = threshold_rms;
        self
    }

    pub fn with_hysteresis(mut self, min_speech_frames: u32, min_silence_duration_ms: u32) -> Self {
        self.min_speech_frames = min_speech_frames;
        self.min_silence_duration_ms = min_silence_duration_ms;
        self
    }
}

impl VadProvider for EnergyVad {
    fn process(&mut self, frame: &AudioFrame) -> Result<VadDecision> {
        let samples = &frame.samples;
        if samples.is_empty() {
            return Ok(VadDecision::new(self.state, 0.0));
        }
        // Keep the configured sample rate in sync with actual input so
        // frame_ms is computed against the right denominator.
        if frame.sample_rate != 0 {
            self.sample_rate = frame.sample_rate;
        }
        let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt();
        let is_voice = rms >= self.threshold_rms;
        // Map RMS to a [0, 1] probability: at threshold → 0.5, scales
        // up linearly to 1.0 at 4× threshold. Crude but useful for an
        // orb animation.
        let probability = (rms / (self.threshold_rms.max(1e-6) * 2.0)).clamp(0.0, 1.0);
        let frame_ms = (samples.len() as u32 * 1000) / self.sample_rate.max(1);

        match self.state {
            VadState::Silence => {
                if is_voice {
                    self.consecutive_speech_frames += 1;
                    if self.consecutive_speech_frames >= self.min_speech_frames {
                        self.state = VadState::Speech;
                        self.silence_ms_accum = 0;
                    }
                } else {
                    self.consecutive_speech_frames = 0;
                }
            }
            VadState::Speech => {
                if !is_voice {
                    self.silence_ms_accum = self.silence_ms_accum.saturating_add(frame_ms);
                    if self.silence_ms_accum >= self.min_silence_duration_ms {
                        self.state = VadState::Silence;
                        self.consecutive_speech_frames = 0;
                    }
                } else {
                    self.silence_ms_accum = 0;
                }
            }
        }
        Ok(VadDecision::new(self.state, probability))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn silent_frame(n: usize, rate: u32) -> AudioFrame {
        AudioFrame::new_mono(vec![0.0; n], rate)
    }

    fn tone_frame(n: usize, rate: u32, amp: f32) -> AudioFrame {
        let step = std::f32::consts::TAU * 440.0 / rate as f32;
        let samples: Vec<f32> = (0..n).map(|i| (i as f32 * step).sin() * amp).collect();
        AudioFrame::new_mono(samples, rate)
    }

    #[test]
    fn energy_vad_silent_stays_silent() {
        let mut vad = EnergyVad::new(16_000);
        assert_eq!(
            vad.process(&silent_frame(512, 16_000)).unwrap().state,
            VadState::Silence
        );
        assert_eq!(
            vad.process(&silent_frame(512, 16_000)).unwrap().state,
            VadState::Silence
        );
    }

    #[test]
    fn energy_vad_triggers_on_loud_frames() {
        let mut vad = EnergyVad::new(16_000).with_threshold(0.01);
        let loud = tone_frame(512, 16_000, 0.3);
        assert_eq!(vad.process(&loud).unwrap().state, VadState::Silence);
        assert_eq!(vad.process(&loud).unwrap().state, VadState::Speech);
    }

    #[test]
    fn energy_vad_ends_after_sustained_silence() {
        let mut vad = EnergyVad::new(16_000)
            .with_threshold(0.01)
            .with_hysteresis(1, 100);
        let loud = tone_frame(512, 16_000, 0.3);
        let quiet = silent_frame(512, 16_000);
        assert_eq!(vad.process(&loud).unwrap().state, VadState::Speech);
        assert_eq!(vad.process(&quiet).unwrap().state, VadState::Speech);
        assert_eq!(vad.process(&quiet).unwrap().state, VadState::Speech);
        assert_eq!(vad.process(&quiet).unwrap().state, VadState::Speech);
        assert_eq!(vad.process(&quiet).unwrap().state, VadState::Silence);
    }

    #[test]
    fn energy_vad_reports_probability_above_zero_for_loud_frame() {
        let mut vad = EnergyVad::new(16_000).with_threshold(0.01);
        let loud = tone_frame(512, 16_000, 0.3);
        let decision = vad.process(&loud).unwrap();
        assert!(decision.probability > 0.0);
    }
}
