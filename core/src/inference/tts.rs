//! Text-to-Speech abstraction.
//!
//! The pipeline emits `LlmSentence` events as the LLM produces complete
//! sentences; a TTS consumer calls `synthesize(text)` on each one and
//! pushes the returned f32 PCM samples to a `PlaybackHandle`.
//!
//! A real backend (Piper, Kokoro) will replace `SineToneTts`. The
//! `SineToneTts` implementation exists so the end-to-end pipeline can be
//! exercised and heard without any model files.

use crate::media::AudioFrame;
use anyhow::Result;

pub struct TtsConfig {
    pub model_path: String,
    pub sample_rate: u32,
    pub voice: Option<String>,
}

impl Default for TtsConfig {
    fn default() -> Self {
        Self { model_path: String::new(), sample_rate: 16_000, voice: None }
    }
}

pub trait TtsProvider: Send {
    /// Sample rate (Hz) of the audio frames returned by `synthesize`.
    fn sample_rate(&self) -> u32;

    /// Synthesise one chunk of text — typically a sentence — into a
    /// mono `AudioFrame` at `sample_rate()`. Samples are in the
    /// `[-1.0, 1.0]` range.
    fn synthesize(&mut self, text: &str) -> Result<AudioFrame>;
}

/// Development TTS that emits a short, enveloped sine tone. Duration
/// scales with text length so the pipeline's timing can be sanity-checked
/// without a real speech model. Not intended for production.
pub struct SineToneTts {
    sample_rate: u32,
    freq_hz: f32,
    phase: f32,
    ms_per_char: u32,
    amplitude: f32,
}

impl SineToneTts {
    pub fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate,
            freq_hz: 440.0,
            phase: 0.0,
            ms_per_char: 45,
            amplitude: 0.2,
        }
    }

    pub fn with_freq(mut self, freq_hz: f32) -> Self {
        self.freq_hz = freq_hz;
        self
    }

    pub fn with_amplitude(mut self, amp: f32) -> Self {
        self.amplitude = amp.clamp(0.0, 1.0);
        self
    }
}

impl TtsProvider for SineToneTts {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn synthesize(&mut self, text: &str) -> Result<AudioFrame> {
        let char_count = text.chars().count().max(1) as u32;
        let total_samples = (self.sample_rate * char_count * self.ms_per_char / 1000) as usize;
        if total_samples == 0 {
            return Ok(AudioFrame::new_mono(Vec::new(), self.sample_rate));
        }

        let mut out = Vec::with_capacity(total_samples);
        let step = 2.0 * std::f32::consts::PI * self.freq_hz / self.sample_rate as f32;
        let attack = ((self.sample_rate as f32) * 0.02) as usize;

        for i in 0..total_samples {
            let env = if i < attack {
                i as f32 / attack as f32
            } else if i >= total_samples.saturating_sub(attack) {
                (total_samples - i) as f32 / attack as f32
            } else {
                1.0
            };
            out.push(self.phase.sin() * self.amplitude * env);
            self.phase += step;
            if self.phase > std::f32::consts::TAU {
                self.phase -= std::f32::consts::TAU;
            }
        }
        Ok(AudioFrame::new_mono(out, self.sample_rate))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sine_duration_scales_with_text_length() {
        let mut tts = SineToneTts::new(16_000);
        let short = tts.synthesize("hi").unwrap();
        let long = tts.synthesize("hello world from voixtin").unwrap();
        assert!(long.samples.len() > short.samples.len() * 4);
    }

    #[test]
    fn sine_samples_are_in_range() {
        let mut tts = SineToneTts::new(16_000).with_amplitude(0.5);
        let audio = tts.synthesize("test").unwrap();
        assert!(!audio.samples.is_empty());
        assert_eq!(audio.sample_rate, 16_000);
        for s in audio.samples.iter() {
            assert!((-0.5..=0.5).contains(s), "sample out of range: {}", s);
        }
    }

    #[test]
    fn empty_text_still_produces_some_audio() {
        let mut tts = SineToneTts::new(16_000);
        let audio = tts.synthesize("").unwrap();
        assert!(!audio.samples.is_empty());
    }
}
