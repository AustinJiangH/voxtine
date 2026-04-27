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
//! * `PiperTts` (module [`super::tts_piper`]) — gated behind the
//!   `tts-piper` Cargo feature. Runs a Piper (`rhasspy/piper`) ONNX
//!   voice through `ort`, supports voices whose config declares
//!   `phoneme_type == "text"`.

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
/// `2026-04-26 TTS Pipeline Architecture.md` § "TtsProvider gains a
/// capabilities surface" for rationale.
///
/// All fields are best-effort declarations; backends should report
/// conservative values. `realtime_factor` in particular is a heuristic
/// — actual throughput depends on hardware + model variant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TtsCapabilities {
    /// Sample rate (Hz) of the audio frames the backend produces.
    /// Authoritative — the pipeline resamples to sink rate based on
    /// this when sink rate differs.
    pub native_sample_rate: u32,

    /// Number of channels the backend produces (almost always 1 for
    /// current backends; future spatial-audio backends could be 2).
    pub native_channels: u16,

    /// Whether `synthesize_stream` produces multiple frames per call
    /// (true) or one frame at the end (false).
    ///
    /// `true` enables the engine's per-sentence streaming channel for
    /// minimum first-audio latency. `false` lets the engine skip
    /// channel-allocation overhead and use a one-shot path.
    ///
    /// Examples: Kokoro/Piper/XTTS/Cartesia → true.
    /// SineToneTts (no native streaming) → false.
    pub streaming: bool,

    /// Approximate seconds of audio produced per second of CPU on a
    /// typical mid-range device.
    ///   `> 1.0` = real-time or faster (Cartesia streamed, Kokoro fp16
    ///            on Apple Silicon GPU).
    ///   `1.0`   = real-time exactly.
    ///   `< 1.0` = slower than real-time (Kokoro int8 on a slower CPU).
    /// Used by the filler-audio orchestrator to fire earlier on slow
    /// backends and by the UI to surface a "backend is slow" hint.
    /// Conservative estimate is fine; nothing depends on accuracy.
    pub realtime_factor: f32,

    /// Whether `synthesize_stream`'s callback returning `false`
    /// actually aborts synthesis cleanly within a few hundred ms.
    /// Most backends honor it; some (mock / future cloud streamers)
    /// might not. When `false`, barge-in still flushes the sink and
    /// bumps the generation counter — we just pay the rest of the
    /// CPU and discard the result.
    pub supports_mid_synth_abort: bool,
}

impl TtsCapabilities {
    /// Conservative default: assume the backend streams (true), runs
    /// at real-time (1.0), and honors mid-synth abort (true). Matches
    /// what most modern local TTS backends provide. Pull-through
    /// constructor for backends that have nothing special to declare.
    pub fn streaming_realtime(sample_rate: u32) -> Self {
        Self {
            native_sample_rate: sample_rate,
            native_channels: 1,
            streaming: true,
            realtime_factor: 1.0,
            supports_mid_synth_abort: true,
        }
    }
}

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

    /// Backend-declared capabilities. Default implementation derives a
    /// conservative profile from `sample_rate()` (streaming, real-time,
    /// abort-supported). Backends should override to declare their
    /// real shape — the engine uses this to self-tune the pipeline.
    fn capabilities(&self) -> TtsCapabilities {
        TtsCapabilities::streaming_realtime(self.sample_rate())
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

    fn capabilities(&self) -> TtsCapabilities {
        // Single-frame backend (no native streaming via callback).
        // Effectively instant on any modern CPU — RTF is ~100×.
        // Doesn't support mid-synth abort because there's no
        // mid-synth: synthesize() returns the whole frame at once.
        TtsCapabilities {
            native_sample_rate: self.sample_rate,
            native_channels: 1,
            streaming: false,
            realtime_factor: 100.0,
            supports_mid_synth_abort: false,
        }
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

    fn capabilities(&self) -> TtsCapabilities {
        // Test backend with native streaming (multiple chunks per
        // call). Effectively instant. Honors emit-returning-false.
        TtsCapabilities {
            native_sample_rate: self.sample_rate,
            native_channels: 1,
            streaming: true,
            realtime_factor: 100.0,
            supports_mid_synth_abort: true,
        }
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

    // ---- Capabilities -----------------------------------------

    #[test]
    fn sine_tone_caps_declare_one_shot() {
        let tts = SineToneTts::new(16_000);
        let caps = tts.capabilities();
        assert_eq!(caps.native_sample_rate, 16_000);
        assert_eq!(caps.native_channels, 1);
        assert!(!caps.streaming, "SineToneTts is one-shot");
        assert!(caps.realtime_factor > 1.0, "synth is faster than realtime");
        assert!(!caps.supports_mid_synth_abort);
    }

    #[test]
    fn chunked_sine_caps_declare_streaming() {
        let tts = ChunkedSineTts::new(24_000, 5, 50);
        let caps = tts.capabilities();
        assert_eq!(caps.native_sample_rate, 24_000);
        assert!(caps.streaming, "ChunkedSineTts emits multiple frames");
        assert!(caps.supports_mid_synth_abort);
    }

    /// Smoke test: any backend that doesn't override `capabilities`
    /// gets the conservative default — derived from `sample_rate`,
    /// streaming + realtime + abort-supported.
    #[test]
    fn default_capabilities_derived_from_sample_rate() {
        struct DefaultCapsTts(u32);
        impl TtsProvider for DefaultCapsTts {
            fn sample_rate(&self) -> u32 {
                self.0
            }
            fn synthesize(&mut self, _: &str) -> Result<AudioFrame> {
                Ok(AudioFrame::new_mono(vec![0.0; 100], self.0))
            }
            // No capabilities() override — uses trait default.
        }
        let caps = DefaultCapsTts(48_000).capabilities();
        assert_eq!(caps.native_sample_rate, 48_000);
        assert!(caps.streaming);
        assert_eq!(caps.realtime_factor, 1.0);
        assert!(caps.supports_mid_synth_abort);
    }

    #[test]
    fn streaming_realtime_constructor_sets_sane_defaults() {
        let caps = TtsCapabilities::streaming_realtime(22_050);
        assert_eq!(caps.native_sample_rate, 22_050);
        assert_eq!(caps.native_channels, 1);
        assert!(caps.streaming);
        assert_eq!(caps.realtime_factor, 1.0);
        assert!(caps.supports_mid_synth_abort);
    }
}
