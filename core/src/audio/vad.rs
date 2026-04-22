//! Voice Activity Detection via Silero VAD v5 (ONNX).
//!
//! Silero v5 expects 16 kHz mono PCM in 512-sample frames. Each `process()`
//! call ingests one chunk, runs ONNX inference, applies hysteresis, and
//! returns the current `VadState` (Silence/Speech). Transition detection
//! (`SpeechStarted` / `SpeechEnded` events) is performed by the pipeline by
//! comparing successive states.
//!
//! Inputs to the ONNX graph:
//!   - `input`  : float32, shape [1, 512]    — audio samples
//!   - `state`  : float32, shape [2, 1, 128] — recurrent state (carry across calls)
//!   - `sr`     : int64,   shape [1]         — sample rate (16000)
//! Outputs:
//!   - `output` : float32, shape [1, 1]      — speech probability
//!   - `stateN` : float32, shape [2, 1, 128] — new recurrent state

use crate::media::AudioFrame;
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
///
/// Kept for back-compat with external callers; new code should call
/// [`silero_chunk_samples`] which adapts to sample rate. Silero v5
/// only supports two rates (8 kHz, 16 kHz) with FIXED chunk sizes:
/// 256 samples at 8 kHz, 512 at 16 kHz.
pub const SILERO_FRAME_SAMPLES: usize = 512;

/// Chunk size Silero v5 expects for `sample_rate`. `512` at 16 kHz,
/// `256` at 8 kHz. Other rates are not supported by Silero v5 — we
/// fall back to the 16 kHz value (assuming the caller has resampled).
pub fn silero_chunk_samples(sample_rate: u32) -> usize {
    match sample_rate {
        8_000 => 256,
        _ => 512,
    }
}

/// Context size Silero v5 prepends to each chunk. `64` at 16 kHz,
/// `32` at 8 kHz. The context is the LAST `N` samples of the previous
/// chunk; on first call it's zeros. Without this prefix, v5 outputs
/// systematically depressed probabilities (peak ~0.3 for clean speech
/// instead of 0.9+) — the model was trained expecting the context.
/// See <https://github.com/snakers4/silero-vad/discussions/471>.
pub fn silero_context_samples(sample_rate: u32) -> usize {
    match sample_rate {
        8_000 => 32,
        _ => 64,
    }
}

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

pub struct VadEngine {
    session: Session,
    config: VadConfig,
    state: VadState,
    /// Silero LSTM state (h, c) flattened: [2, 1, 128] = 256 floats.
    lstm_state: Vec<f32>,
    /// Silero v5 context buffer — the last `silero_context_samples()`
    /// samples of the previous chunk's input, prepended to the next
    /// chunk before inference. Initialised to zeros for the first
    /// call. v5 was trained expecting this prefix; omitting it is
    /// what produces the "peak prob ~0.3 for clean speech" symptom
    /// that prompted this fix.
    context: Vec<f32>,
    /// Sample accumulator. CPAL callbacks deliver ~10 ms (160 samples
    /// at 16 kHz) per AudioFrame, but Silero's chunk size is 512.
    /// We buffer here and only invoke the model on full chunks; the
    /// previous implementation zero-padded sub-chunk frames, which
    /// (a) gave the model 70% silence per call → depressed scores,
    /// and (b) silently destroyed the v5 context on every call by
    /// saving the trailing zeros as the next prefix.
    pending: Vec<f32>,
    /// Last `VadDecision` produced. When `process()` is called with
    /// audio that doesn't yet add up to a full chunk, we return this
    /// instead of running ONNX or transitioning state — steady-state
    /// is the right answer when we have no new evidence.
    last_decision: VadDecision,
    consecutive_speech_frames: u32,
    silence_ms_accum: u32,
    /// Rolling max probability since the last heartbeat. Emitted at
    /// info-level once per `HEARTBEAT_INTERVAL` so operators can see
    /// "what's my mic telling Silero right now" without enabling
    /// debug logging. Without this, a quiet mic that never crosses
    /// `start_threshold` looks identical to no audio at all.
    window_max_prob: f32,
    /// Rolling max absolute sample amplitude since the last heartbeat.
    /// Logged alongside `max_prob` so operators can distinguish the
    /// two failure modes:
    ///   - peak_amp ~0.5+ but max_prob low → audio is loud but
    ///     non-speech (model is right, mic is fine).
    ///   - peak_amp << 0.1 → audio is too quiet at the source. Apply
    ///     `AudioDriverConfig::gain` or fix mic gain at the OS.
    window_peak_amp: f32,
    /// Wall-clock time of the last heartbeat emission. Time-based
    /// throttle (not frame-count) because callers can be either CPAL
    /// (~10 ms per AudioFrame) or batch-driven (one big frame per
    /// utterance) and a count threshold would be wildly wrong for
    /// either extreme.
    last_heartbeat_at: std::time::Instant,
}

const HEARTBEAT_INTERVAL: std::time::Duration = std::time::Duration::from_millis(1000);

impl VadEngine {
    pub fn new(config: VadConfig) -> Result<Self> {
        let session = Session::builder()?
            .commit_from_file(&config.model_path)
            .context("Failed to load VAD model")?;

        // Silero v5 only natively supports 8 / 16 kHz. Reject
        // anything else at construction so we don't silently fall
        // back to a 16 kHz chunk size against a different actual rate.
        if !matches!(config.sample_rate, 8_000 | 16_000) {
            anyhow::bail!(
                "Silero VAD v5 supports only 8 kHz or 16 kHz; got {} Hz. Resample upstream.",
                config.sample_rate
            );
        }
        let context_len = silero_context_samples(config.sample_rate);
        let chunk_len = silero_chunk_samples(config.sample_rate);
        Ok(Self {
            session,
            config,
            state: VadState::Silence,
            lstm_state: vec![0.0; 2 * 1 * 128],
            context: vec![0.0; context_len],
            pending: Vec::with_capacity(chunk_len * 2),
            last_decision: VadDecision::new(VadState::Silence, 0.0),
            consecutive_speech_frames: 0,
            silence_ms_accum: 0,
            window_max_prob: 0.0,
            window_peak_amp: 0.0,
            last_heartbeat_at: std::time::Instant::now(),
        })
    }

    /// Run one Silero frame and return the speech probability in [0, 1].
    /// Requires `samples.len() == silero_chunk_samples(sample_rate)`.
    /// Mutates `lstm_state` and `context` to carry recurrent + context
    /// state forward into the next call.
    ///
    /// Silero v5 input layout (16 kHz):
    ///   `[ctx_64 | chunk_512]` → tensor shape `[1, 576]`
    /// Silero v5 input layout (8 kHz):
    ///   `[ctx_32 | chunk_256]` → tensor shape `[1, 288]`
    fn score_frame(&mut self, chunk: &[f32]) -> Result<f32> {
        let chunk_n = silero_chunk_samples(self.config.sample_rate);
        let ctx_n = silero_context_samples(self.config.sample_rate);
        debug_assert_eq!(chunk.len(), chunk_n);
        debug_assert_eq!(self.context.len(), ctx_n);

        // 1. Build the model input as `[context | chunk]`. On the
        //    very first call `context` is all zeros; subsequent calls
        //    carry the last `ctx_n` samples of the previous concat.
        let total_n = ctx_n + chunk_n;
        let mut full_input: Vec<f32> = Vec::with_capacity(total_n);
        full_input.extend_from_slice(&self.context);
        full_input.extend_from_slice(chunk);

        // 2. Save the new context BEFORE handing the buffer to ORT.
        self.context
            .copy_from_slice(&full_input[total_n - ctx_n..]);

        // 3. Run the model.
        let input_tensor = Tensor::from_array(([1_i64, total_n as i64], full_input))
            .context("build input tensor")?;
        let state_tensor = Tensor::from_array(([2_i64, 1, 128], self.lstm_state.clone()))
            .context("build state tensor")?;
        let sr_tensor = Tensor::from_array(([1_i64], vec![i64::from(self.config.sample_rate)]))
            .context("build sr tensor")?;

        let outputs = self.session.run(ort::inputs![
            "input" => input_tensor,
            "state" => state_tensor,
            "sr" => sr_tensor,
        ])?;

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
        (silero_chunk_samples(self.config.sample_rate) as u32 * 1000)
            / self.config.sample_rate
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
    fn process(&mut self, frame: &AudioFrame) -> Result<VadDecision> {
        if frame.sample_rate != self.config.sample_rate {
            anyhow::bail!(
                "VadEngine configured for {} Hz, got {} Hz frame",
                self.config.sample_rate,
                frame.sample_rate
            );
        }
        if frame.channels > 1 {
            anyhow::bail!(
                "VadEngine expects mono frames, got {} channels — downmix upstream",
                frame.channels
            );
        }

        // Track peak amplitude over the raw incoming buffer (not the
        // chunked view). One pass; cheap. Distinguishes "mic is quiet"
        // from "audio is loud but non-speech" in the heartbeat below.
        let peak = frame
            .samples
            .iter()
            .fold(0.0_f32, |acc, &s| acc.max(s.abs()));
        self.window_peak_amp = self.window_peak_amp.max(peak);

        // Accumulate samples. CPAL frames at ~10 ms (~160 samples at
        // 16 kHz) are smaller than Silero's required chunk (512), so
        // we buffer until we have at least one full chunk and then
        // drain it. A single AudioFrame can also be larger (huge CPAL
        // buffers, or batch sources) — in that case we run the model
        // multiple times back-to-back.
        self.pending.extend_from_slice(&frame.samples);

        let chunk_n = silero_chunk_samples(self.config.sample_rate);
        let mut produced_decision = false;
        while self.pending.len() >= chunk_n {
            let chunk: Vec<f32> = self.pending.drain(..chunk_n).collect();
            let prob = self.score_frame(&chunk)?;
            let new_state = self.update_state(prob);
            self.last_decision = VadDecision::new(new_state, prob);
            self.window_max_prob = self.window_max_prob.max(prob);
            produced_decision = true;
        }

        // Time-based heartbeat: emit at most once per HEARTBEAT_INTERVAL
        // so the log doesn't drown the rest of the engine output when a
        // chatty source (CPAL ~10 ms/callback, resampler bridge frames,
        // etc.) drives the VAD many times per second.
        let now = std::time::Instant::now();
        if now.duration_since(self.last_heartbeat_at) >= HEARTBEAT_INTERVAL {
            tracing::info!(
                max_prob = format!("{:.3}", self.window_max_prob),
                peak_amp = format!("{:.3}", self.window_peak_amp),
                pending = self.pending.len(),
                state = ?self.state,
                start_thresh = format!("{:.2}", self.config.start_threshold),
                "silero: heartbeat"
            );
            self.window_max_prob = 0.0;
            self.window_peak_amp = 0.0;
            self.last_heartbeat_at = now;
        }

        // Sub-chunk frames: no new evidence; return steady-state.
        // (Silently swallowing into `pending` is the right behavior —
        // the next frame will eventually push us over chunk_n and a
        // real decision will fire.)
        if !produced_decision {
            return Ok(self.last_decision);
        }
        Ok(self.last_decision)
    }
}

pub trait VadProvider {
    fn process(&mut self, frame: &AudioFrame) -> Result<VadDecision>;
}

/// Dependency-free RMS-threshold VAD. Useful for smoke tests and demos
/// where loading Silero ONNX isn't desired. Reuses the same hysteresis
/// logic as `VadEngine` so transition behaviour is consistent.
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

    fn tone_frame(n: usize, rate: u32, amp: f32) -> AudioFrame {
        let step = std::f32::consts::TAU * 440.0 / rate as f32;
        let samples: Vec<f32> = (0..n).map(|i| (i as f32 * step).sin() * amp).collect();
        AudioFrame::new_mono(samples, rate)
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
            (silero_chunk_samples(self.config.sample_rate) as u32 * 1000)
                / self.config.sample_rate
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
