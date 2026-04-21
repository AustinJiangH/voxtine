//! Voice Activity Detection via Silero VAD v5 (ONNX).
//!
//! Silero v5 expects 16 kHz mono PCM in 512-sample frames. Each `process()`
//! call ingests one chunk, runs ONNX inference, applies hysteresis, and
//! returns the current `VadState` (Silence/Speech). Transition detection
//! (SpeechStarted / SpeechEnded events) is performed by the pipeline by
//! comparing successive states.
//!
//! Inputs to the ONNX graph:
//!   - `input`  : float32, shape [1, 512]    — audio samples
//!   - `state`  : float32, shape [2, 1, 128] — recurrent state (carry across calls)
//!   - `sr`     : int64,   shape [1]         — sample rate (16000)
//! Outputs:
//!   - `output` : float32, shape [1, 1]      — speech probability
//!   - `stateN` : float32, shape [2, 1, 128] — new recurrent state

use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::Tensor;

pub struct VadConfig {
    pub model_path: String,
    pub sample_rate: u32,
    /// Probability above this for `min_speech_frames` consecutive frames -> Speech.
    pub start_threshold: f32,
    /// Probability below this for `min_silence_duration_ms` -> Silence.
    pub end_threshold: f32,
    pub min_silence_duration_ms: u32,
    pub min_speech_frames: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            sample_rate: 16_000,
            start_threshold: 0.8,
            end_threshold: 0.3,
            min_silence_duration_ms: 400,
            min_speech_frames: 2,
        }
    }
}

/// Window size Silero v5 expects at 16 kHz.
pub const SILERO_FRAME_SAMPLES: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VadState {
    Silence,
    Speech,
}

pub struct VadEngine {
    session: Session,
    config: VadConfig,
    state: VadState,
    /// Silero LSTM state (h, c) flattened: [2, 1, 128] = 256 floats.
    lstm_state: Vec<f32>,
    consecutive_speech_frames: u32,
    silence_ms_accum: u32,
}

impl VadEngine {
    pub fn new(config: VadConfig) -> Result<Self> {
        let session = Session::builder()?
            .commit_from_file(&config.model_path)
            .context("Failed to load VAD model")?;

        Ok(Self {
            session,
            config,
            state: VadState::Silence,
            lstm_state: vec![0.0; 2 * 1 * 128],
            consecutive_speech_frames: 0,
            silence_ms_accum: 0,
        })
    }

    /// Run one Silero frame and return the speech probability in [0, 1].
    /// Mutates `lstm_state` to carry recurrent state forward.
    fn score_frame(&mut self, samples: &[f32]) -> Result<f32> {
        let frame: Vec<f32> = if samples.len() == SILERO_FRAME_SAMPLES {
            samples.to_vec()
        } else if samples.len() > SILERO_FRAME_SAMPLES {
            samples[..SILERO_FRAME_SAMPLES].to_vec()
        } else {
            let mut padded = samples.to_vec();
            padded.resize(SILERO_FRAME_SAMPLES, 0.0);
            padded
        };

        // Tensor::from_array accepts a (shape, Vec<T>) tuple — no ndarray needed.
        let input_tensor = Tensor::from_array(([1_i64, SILERO_FRAME_SAMPLES as i64], frame))
            .context("build input tensor")?;
        let state_tensor = Tensor::from_array(([2_i64, 1, 128], self.lstm_state.clone()))
            .context("build state tensor")?;
        let sr_tensor = Tensor::from_array(([1_i64], vec![self.config.sample_rate as i64]))
            .context("build sr tensor")?;

        let outputs = self.session.run(ort::inputs![
            "input" => input_tensor,
            "state" => state_tensor,
            "sr" => sr_tensor,
        ])?;

        // `output` is the speech probability; `stateN` is the new recurrent state.
        // try_extract_tensor returns (shape, &[T]).
        let (_, prob_slice) = outputs["output"].try_extract_tensor::<f32>()?;
        let prob = prob_slice.first().copied().unwrap_or(0.0);

        if let Ok((_, state_slice)) = outputs["stateN"].try_extract_tensor::<f32>() {
            if state_slice.len() == self.lstm_state.len() {
                self.lstm_state.copy_from_slice(state_slice);
            }
        }

        Ok(prob.clamp(0.0, 1.0))
    }

    fn frame_duration_ms(&self) -> u32 {
        (SILERO_FRAME_SAMPLES as u32 * 1000) / self.config.sample_rate
    }

    fn update_state(&mut self, prob: f32) -> VadState {
        let frame_ms = self.frame_duration_ms();
        match self.state {
            VadState::Silence => {
                if prob >= self.config.start_threshold {
                    self.consecutive_speech_frames += 1;
                    if self.consecutive_speech_frames >= self.config.min_speech_frames {
                        self.state = VadState::Speech;
                        self.silence_ms_accum = 0;
                    }
                } else {
                    self.consecutive_speech_frames = 0;
                }
            }
            VadState::Speech => {
                if prob < self.config.end_threshold {
                    self.silence_ms_accum = self.silence_ms_accum.saturating_add(frame_ms);
                    if self.silence_ms_accum >= self.config.min_silence_duration_ms {
                        self.state = VadState::Silence;
                        self.consecutive_speech_frames = 0;
                    }
                } else {
                    self.silence_ms_accum = 0;
                }
            }
        }
        self.state
    }
}

impl VadProvider for VadEngine {
    fn process(&mut self, samples: &[f32]) -> Result<VadState> {
        let prob = self.score_frame(samples)?;
        Ok(self.update_state(prob))
    }
}

pub trait VadProvider {
    fn process(&mut self, samples: &[f32]) -> Result<VadState>;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockVad {
        is_speech: bool,
    }

    impl VadProvider for MockVad {
        fn process(&mut self, _samples: &[f32]) -> Result<VadState> {
            Ok(if self.is_speech { VadState::Speech } else { VadState::Silence })
        }
    }

    #[test]
    fn test_mock_vad() {
        let mut vad = MockVad { is_speech: true };
        assert_eq!(vad.process(&[0.0; 512]).unwrap(), VadState::Speech);
    }

    /// State-machine logic isolated from ONNX. Verifies hysteresis behaviour.
    fn fresh_engine_with_config(config: VadConfig) -> VadEngineNoSession {
        VadEngineNoSession {
            config,
            state: VadState::Silence,
            consecutive_speech_frames: 0,
            silence_ms_accum: 0,
        }
    }

    /// Mirror of `VadEngine` minus the ONNX session — used to unit-test the
    /// hysteresis state machine without a model file.
    struct VadEngineNoSession {
        config: VadConfig,
        state: VadState,
        consecutive_speech_frames: u32,
        silence_ms_accum: u32,
    }
    impl VadEngineNoSession {
        fn frame_ms(&self) -> u32 {
            (SILERO_FRAME_SAMPLES as u32 * 1000) / self.config.sample_rate
        }
        fn update(&mut self, prob: f32) -> VadState {
            let frame_ms = self.frame_ms();
            match self.state {
                VadState::Silence => {
                    if prob >= self.config.start_threshold {
                        self.consecutive_speech_frames += 1;
                        if self.consecutive_speech_frames >= self.config.min_speech_frames {
                            self.state = VadState::Speech;
                            self.silence_ms_accum = 0;
                        }
                    } else {
                        self.consecutive_speech_frames = 0;
                    }
                }
                VadState::Speech => {
                    if prob < self.config.end_threshold {
                        self.silence_ms_accum += frame_ms;
                        if self.silence_ms_accum >= self.config.min_silence_duration_ms {
                            self.state = VadState::Silence;
                            self.consecutive_speech_frames = 0;
                        }
                    } else {
                        self.silence_ms_accum = 0;
                    }
                }
            }
            self.state
        }
    }

    #[test]
    fn hysteresis_requires_consecutive_speech_frames() {
        let mut e = fresh_engine_with_config(VadConfig {
            min_speech_frames: 2,
            ..Default::default()
        });
        assert_eq!(e.update(0.9), VadState::Silence); // 1st frame, not yet
        assert_eq!(e.update(0.9), VadState::Speech); // 2nd consecutive
    }

    #[test]
    fn hysteresis_requires_sustained_silence_to_end_speech() {
        let mut e = fresh_engine_with_config(VadConfig {
            min_speech_frames: 1,
            min_silence_duration_ms: 100, // ~3 frames at 32ms each
            ..Default::default()
        });
        assert_eq!(e.update(0.9), VadState::Speech);
        assert_eq!(e.update(0.1), VadState::Speech); // not yet (~32ms)
        assert_eq!(e.update(0.1), VadState::Speech); // not yet (~64ms)
        assert_eq!(e.update(0.1), VadState::Speech); // not yet (~96ms)
        assert_eq!(e.update(0.1), VadState::Silence); // crossed 100ms
    }

    #[test]
    fn brief_silence_during_speech_does_not_end_turn() {
        let mut e = fresh_engine_with_config(VadConfig {
            min_speech_frames: 1,
            min_silence_duration_ms: 100,
            ..Default::default()
        });
        assert_eq!(e.update(0.9), VadState::Speech);
        assert_eq!(e.update(0.1), VadState::Speech);
        assert_eq!(e.update(0.9), VadState::Speech); // resets silence accumulator
        assert_eq!(e.update(0.1), VadState::Speech); // silence accumulator restarted
    }
}
