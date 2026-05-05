//! Text-to-Speech abstraction.
//!
//! The pipeline emits `LlmSentence` events as the LLM produces complete
//! sentences; a TTS consumer calls `synthesize(text)` on each one and
//! pushes the returned f32 PCM samples to a `PlaybackHandle`.
//!
//! A real backend (Piper, Kokoro) will replace `SineToneTts`. The
//! `SineToneTts` implementation exists so the end-to-end pipeline can be
//! exercised and heard without any model files.
//!
//! Backends shipped today:
//!
//! * `SineToneTts` / `ChunkedSineTts` — always available, no model.
//! * `PiperTts` (module [`crate::inference::architectures::piper`]) —
//!   gated behind the `arch-piper` Cargo feature. Runs a Piper
//!   (`rhasspy/piper`) ONNX voice through `ort`, supports voices whose
//!   config declares `phoneme_type == "text"`.

use crate::media::AudioFrame;
use anyhow::Result;

pub struct TtsConfig {
    pub model_path: String,
    pub sample_rate: u32,
    pub voice: Option<String>,
}

impl Default for TtsConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            sample_rate: 16_000,
            voice: None,
        }
    }
}

/// Backend-declared capabilities the engine reads once at construction
/// to self-tune the TTS pipeline. See
pub trait TtsProvider: Send {
    /// Sample rate (Hz) of the audio frames returned by `synthesize`.
    fn sample_rate(&self) -> u32;

    /// Synthesise one chunk of text — typically a sentence — into a
    /// mono `AudioFrame` at `sample_rate()`. Samples are in the
    /// `[-1.0, 1.0]` range.
    fn synthesize(&mut self, text: &str) -> Result<AudioFrame>;

    /// Streaming synthesis. The backend calls `emit(frame)` as each
    /// audio chunk is produced — e.g. Piper can flush a frame per
    /// phoneme batch so the first 3–4 words are audible before the
    /// sentence is fully synthesised. If `emit` returns `false` the
    /// backend must stop producing and return (the caller has decided
    /// the output is no longer wanted, usually because of a barge-in).
    ///
    /// Default implementation: call `synthesize` once and emit the
    /// single resulting frame. Backends with native streaming support
    /// should override to achieve within-sentence overlap.
    fn synthesize_stream(
        &mut self,
        text: &str,
        emit: &mut dyn FnMut(AudioFrame) -> bool,
    ) -> Result<()> {
        let frame = self.synthesize(text)?;
        emit(frame);
        Ok(())
    }

    /// Hot-swap the cloning reference voice without rebuilding the
    /// engine. Default implementation returns an error — non-cloning
    /// engines (Kokoro, Piper, SineToneTts) don't take a reference
    /// recording at synth time and have nothing to swap.
    ///
    /// Cloning architectures (Chatterbox, Chatterbox-Multilingual,
    /// Qwen3-TTS) override to recompute the speaker embedding /
    /// reference-token cache. Cost is roughly the same as the
    /// equivalent encoder pass at engine build (~100-300 ms on Apple
    /// Silicon for the speech encoder), much cheaper than a full
    /// engine reinit.
    ///
    /// Gated on the `voice-reference` feature because the parameter
    /// type lives there. Embedders without that feature compiled
    /// don't carry any cloning architectures, so they have no use
    /// for the method either.
    #[cfg(feature = "voice-reference")]
    fn set_voice(
        &mut self,
        voice: &crate::inference::voice::VoiceReference,
    ) -> Result<()> {
        let _ = voice;
        anyhow::bail!(
            "this TTS engine does not support hot voice swap — \
             use a cloning architecture (Chatterbox, Chatterbox-Multilingual, \
             or Qwen3-TTS) to switch voices without engine reinit"
        )
    }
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

/// Test helper: TTS that emits multiple small frames per sentence so
/// `synthesize_stream` is exercised against the callback contract.
pub struct ChunkedSineTts {
    sample_rate: u32,
    chunk_ms: u32,
    chunks_per_sentence: usize,
}

impl ChunkedSineTts {
    pub fn new(sample_rate: u32, chunks_per_sentence: usize, chunk_ms: u32) -> Self {
        Self {
            sample_rate,
            chunk_ms,
            chunks_per_sentence,
        }
    }
}

impl TtsProvider for ChunkedSineTts {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn synthesize(&mut self, text: &str) -> Result<AudioFrame> {
        // Not used when synthesize_stream is overridden, but trait
        // requires it.
        let samples_per_chunk = (self.sample_rate * self.chunk_ms / 1000) as usize;
        let total = samples_per_chunk * self.chunks_per_sentence;
        let _ = text;
        Ok(AudioFrame::new_mono(vec![0.0; total], self.sample_rate))
    }

    fn synthesize_stream(
        &mut self,
        _text: &str,
        emit: &mut dyn FnMut(AudioFrame) -> bool,
    ) -> Result<()> {
        let samples_per_chunk = (self.sample_rate * self.chunk_ms / 1000) as usize;
        for i in 0..self.chunks_per_sentence {
            let amp = (i + 1) as f32 / self.chunks_per_sentence as f32 * 0.1;
            let chunk = vec![amp; samples_per_chunk];
            if !emit(AudioFrame::new_mono(chunk, self.sample_rate)) {
                return Ok(());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sine_duration_scales_with_text_length() {
        let mut tts = SineToneTts::new(16_000);
        let short = tts.synthesize("hi").unwrap();
        let long = tts.synthesize("hello world from voxtine").unwrap();
        assert!(long.samples.len() > short.samples.len() * 4);
    }

    #[test]
    fn sine_samples_are_in_range() {
        let mut tts = SineToneTts::new(16_000).with_amplitude(0.5);
        let audio = tts.synthesize("test").unwrap();
        assert!(!audio.samples.is_empty());
        assert_eq!(audio.sample_rate, 16_000);
        for s in audio.samples.iter() {
            assert!((-0.5..=0.5).contains(s), "sample out of range: {s}");
        }
    }

    #[test]
    fn empty_text_still_produces_some_audio() {
        let mut tts = SineToneTts::new(16_000);
        let audio = tts.synthesize("").unwrap();
        assert!(!audio.samples.is_empty());
    }

    #[test]
    fn default_synthesize_stream_emits_one_frame() {
        let mut tts = SineToneTts::new(16_000);
        let mut frames = 0;
        tts.synthesize_stream("hi", &mut |_| {
            frames += 1;
            true
        })
        .unwrap();
        assert_eq!(frames, 1, "default impl should emit exactly one frame");
    }

    #[test]
    fn chunked_tts_emits_multiple_frames() {
        let mut tts = ChunkedSineTts::new(16_000, 4, 50);
        let mut frames = 0;
        tts.synthesize_stream("hello world", &mut |_| {
            frames += 1;
            true
        })
        .unwrap();
        assert_eq!(frames, 4);
    }

    #[test]
    fn chunked_tts_stops_when_emit_returns_false() {
        let mut tts = ChunkedSineTts::new(16_000, 10, 50);
        let mut frames = 0;
        tts.synthesize_stream("hello world", &mut |_| {
            frames += 1;
            frames < 3
        })
        .unwrap();
        assert_eq!(frames, 3, "should stop after third frame (returned false)");
    }

}
