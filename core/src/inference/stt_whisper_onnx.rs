//! Whisper-on-ONNX STT backend (skeleton).
//!
//! Gated behind the `stt-whisper-onnx` Cargo feature, which is on by
//! default. Uses the same `ort` crate already pulled in for Silero VAD,
//! which means it **does not link ggml** and therefore composes with
//! `llm-llama-cpp` in the same process — the problem `stt-whisper-cpp`
//! runs into on MSVC.
//!
//! # Status: skeleton
//!
//! This module ships the *public shape* of the backend so the feature
//! graph, config types, tests, and examples can depend on it. The
//! buffering / `SttProvider` contract is fully wired; what's deferred
//! is the Whisper encoder/decoder loop itself.
//!
//! A real implementation needs all of the following, each of which is
//! easily 100+ lines on its own:
//!
//! 1. **Model loading.** `ort::Session` per encoder + decoder file
//!    (e.g. Xenova's `whisper-tiny.en` split-model export on Hugging
//!    Face). Both files resolved through [`ModelResolver`] via a single
//!    logical model name.
//! 2. **Tokenizer.** Whisper's SentencePiece + special-token vocab,
//!    typically via the `tokenizers` crate. Decoder input starts from
//!    `<|startoftranscript|><|en|><|transcribe|><|notimestamps|>`.
//! 3. **Preprocessing.** 16 kHz mono -> 80-mel log-spectrogram
//!    (30 s window, 25 ms hop, Hann window, same filterbank
//!    OpenAI published). Around 150 lines of DSP to match reference.
//! 4. **Encoder pass.** Single `ort::Session::run` per utterance.
//! 5. **Decoder loop.** Autoregressive greedy decoding until
//!    `<|endoftext|>` or a max-token cap. Takes decoder KV cache I/O
//!    names per model export.
//! 6. **Detokenization + post-processing.** Skip special tokens, strip
//!    timestamp tokens, trim.
//!
//! Until that work lands the backend returns empty transcripts and logs
//! a one-shot warning on first transcribe. The pipeline continues
//! running end-to-end (mock-style), which is enough to unblock the
//! link-collision fix that motivated this branch.
//!
//! [`ModelResolver`]: crate::config::resolver::ModelResolver

#![cfg(feature = "stt-whisper-onnx")]

use crate::inference::stt::{SttConfig, SttProvider, Transcript};
use crate::media::AudioFrame;
use anyhow::Result;

/// Skeleton Whisper-on-ONNX STT.
///
/// Implements the full [`SttProvider`] buffering contract today:
/// `push_audio` accumulates samples, `set_start_offset` marks the
/// utterance start, `clear_buffer` resets, and `transcribe` respects
/// the empty-segment short-circuit. What `transcribe` does **not** yet
/// do is run a real encoder/decoder — see the module docs for the
/// outstanding work. It returns an empty transcript instead (both for
/// partials and finals), so the pipeline keeps moving.
pub struct WhisperOnnxEngine {
    /// Interleaved mono samples at `config.sample_rate`.
    audio_buffer: Vec<f32>,
    /// Index into `audio_buffer` marking the first sample of the
    /// current utterance. Bumped by `set_start_offset`; reset to 0 by
    /// `clear_buffer`.
    start_idx: usize,
    config: SttConfig,
    /// One-shot guard so the "this is a skeleton" warning only prints
    /// the first time someone actually asks for a transcript. A plain
    /// `bool` is enough because `transcribe` takes `&mut self`.
    warned_once: bool,
}

impl WhisperOnnxEngine {
    /// Build the engine. Today this only validates the config — in a
    /// real implementation it would open `ort::Session`s for the
    /// encoder + decoder files found via `config.model_path` and load
    /// the tokenizer.
    pub fn new(config: SttConfig) -> Result<Self> {
        if config.sample_rate == 0 {
            anyhow::bail!(
                "WhisperOnnxEngine requires a non-zero sample_rate (got {})",
                config.sample_rate
            );
        }
        // Intentionally DO NOT fail if `model_path` is empty or
        // non-existent: this is a skeleton, and erroring on an absent
        // model would make every default-feature test that builds an
        // engine require a real Whisper ONNX file on disk. When the
        // real encoder/decoder loader lands, this will become a hard
        // check (matching `WhisperEngine::new`). We log at info so
        // operators grepping their logs can see why no STT fired.
        log::info!(
            "WhisperOnnxEngine: skeleton mode — model_path {:?} not validated, \
             transcripts will be empty",
            config.model_path,
        );
        Ok(Self {
            audio_buffer: Vec::with_capacity(config.sample_rate as usize * 30),
            start_idx: 0,
            config,
            warned_once: false,
        })
    }
}

impl SttProvider for WhisperOnnxEngine {
    fn push_audio(&mut self, frame: &AudioFrame) {
        if frame.sample_rate != self.config.sample_rate {
            log::warn!(
                "WhisperOnnxEngine configured for {} Hz, received {} Hz frame — audio quality will degrade until a resampler is wired in",
                self.config.sample_rate,
                frame.sample_rate
            );
        }
        self.audio_buffer.extend_from_slice(&frame.samples);
        // Cap the ring at 30 s so long silences can't unbound memory.
        let max_samples = (self.config.sample_rate * 30) as usize;
        if self.audio_buffer.len() > max_samples {
            let drain_amount = self.audio_buffer.len() - max_samples;
            self.audio_buffer.drain(0..drain_amount);
            self.start_idx = self.start_idx.saturating_sub(drain_amount);
        }
    }

    fn set_start_offset(&mut self) {
        self.start_idx = self.audio_buffer.len();
    }

    fn clear_buffer(&mut self) {
        self.audio_buffer.clear();
        self.start_idx = 0;
    }

    fn transcribe(&mut self, is_final: bool) -> Result<Transcript> {
        // Honour the normal empty-segment fast path so partials at 200 ms
        // cadence stay cheap.
        if self.start_idx >= self.audio_buffer.len() {
            return Ok(Transcript::now(String::new(), is_final));
        }

        // TODO(stt-whisper-onnx): run the actual encoder/decoder here.
        // See module-level docs for the work list. Until then: emit a
        // single log warning (so operators know why transcripts are
        // empty) and return an empty transcript.
        if !self.warned_once {
            self.warned_once = true;
            log::warn!(
                "WhisperOnnxEngine is a skeleton — returning empty transcripts. \
                 Re-enable whisper.cpp via the `stt-whisper-cpp` feature if you \
                 need real STT today, or implement the encoder/decoder loop in \
                 `inference::stt_whisper_onnx`.",
            );
        }

        Ok(Transcript::now(String::new(), is_final))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_rejects_zero_sample_rate() {
        let cfg = SttConfig {
            model_path: String::new(),
            sample_rate: 0,
            use_gpu: false,
            initial_prompt: None,
        };
        assert!(WhisperOnnxEngine::new(cfg).is_err());
    }

    #[test]
    fn transcribe_without_audio_returns_empty() {
        let engine = WhisperOnnxEngine::new(SttConfig::default());
        let mut engine = engine.expect("skeleton ctor accepts default config");
        let t = engine.transcribe(true).expect("transcribe ok");
        assert_eq!(t.text, "");
        assert!(t.is_final);
    }

    #[test]
    fn push_audio_and_transcribe_is_empty_in_skeleton_mode() {
        let mut engine = WhisperOnnxEngine::new(SttConfig::default()).unwrap();
        let frame = AudioFrame::new_mono(vec![0.0; 16_000], 16_000);
        engine.push_audio(&frame);
        let t = engine.transcribe(false).unwrap();
        // Skeleton mode: buffered audio present but no real decoder yet.
        assert_eq!(t.text, "");
        assert!(!t.is_final);
    }

    #[test]
    fn set_start_offset_moves_window() {
        let mut engine = WhisperOnnxEngine::new(SttConfig::default()).unwrap();
        let frame = AudioFrame::new_mono(vec![0.5; 8_000], 16_000);
        engine.push_audio(&frame);
        engine.set_start_offset();
        // After set_start_offset, the next transcribe call sees no new
        // samples and must short-circuit to an empty transcript without
        // even touching the decoder.
        let t = engine.transcribe(true).unwrap();
        assert_eq!(t.text, "");
    }

    /// Env-gated inference smoke: if `VOIXTIN_WHISPER_MODEL` points at a
    /// Whisper ONNX model, load it and push a silence frame through.
    /// Today the "inference" is a no-op (skeleton), so the assertion is
    /// just "it doesn't panic". When the encoder/decoder lands, tighten
    /// this to check for a non-panicking transcript shape.
    #[test]
    fn env_gated_inference_smoke() {
        let Some(model) = std::env::var_os("VOIXTIN_WHISPER_MODEL") else {
            // Explicitly silent — this is a CI-friendly skip, not a failure.
            return;
        };
        let cfg = SttConfig {
            model_path: model.to_string_lossy().into_owned(),
            sample_rate: 16_000,
            use_gpu: false,
            initial_prompt: None,
        };
        let mut engine =
            WhisperOnnxEngine::new(cfg).expect("engine constructs with a real model path");
        let silence = AudioFrame::new_mono(vec![0.0; 16_000], 16_000);
        engine.push_audio(&silence);
        let t = engine
            .transcribe(true)
            .expect("transcribe returns without panicking");
        // Skeleton: empty is fine. Once real decoding lands, keep this
        // test as a "doesn't panic on silence" smoke and add a second
        // test that feeds a known clip.
        assert!(t.is_final);
        let _ = t.text;
    }
}
