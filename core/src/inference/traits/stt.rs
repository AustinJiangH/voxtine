//! Speech-to-text provider trait and shared types.
//!
//! Concrete backends live in sibling modules gated by Cargo features:
//!
//! * [`crate::inference::architectures::whisper::runtime_cpp`] — whisper.cpp (via the
//!   `whisper-rs` crate). Opt-in via the `arch-whisper-cpp` feature.
//!   Ships a private copy of ggml and therefore **cannot coexist**
//!   with `arch-llama-cpp` in the same binary.
//! * [`crate::inference::architectures::whisper::runtime_onnx`] — Whisper running on the
//!   ONNX Runtime we already use for Silero VAD. Default-on via the
//!   `arch-whisper-onnx` feature. No ggml, so it composes with any LLM
//!   backend. Currently a skeleton; see that module for what's
//!   outstanding.

use crate::media::AudioFrame;
use anyhow::Result;
use std::time::Instant;

pub struct SttConfig {
    pub model_path: String,
    pub sample_rate: u32,
    pub use_gpu: bool,
    /// Initial prompt (a.k.a. context biasing) — improves spelling of niche words.
    pub initial_prompt: Option<String>,
    /// ORT `intra_op_num_threads` for the Whisper encoder + decoder
    /// sessions. `None` = library default. Wired by the runtime
    /// allocator so STT doesn't fight LLM/TTS for cores. See
    /// [[2026-04-27 Hardware Resource Orchestration]].
    pub intra_op_threads: Option<usize>,
    /// Force the Whisper-ONNX encoder onto the CPU EP even when
    /// `use_gpu = true`. Developer / debugging knob honoured only by
    /// `arch-whisper-onnx` on macOS; ignored on other platforms /
    /// backends. Used to be the `VOXTINE_DISABLE_COREML` env var;
    /// promoted to a typed setting so every runtime decision flows
    /// from a `Settings` value the caller built.
    pub disable_coreml: bool,
}

impl Default for SttConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            sample_rate: 16_000,
            use_gpu: false,
            initial_prompt: None,
            intra_op_threads: None,
            disable_coreml: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Transcript {
    pub text: String,
    pub is_final: bool,
    /// When the transcript was produced.
    pub emitted_at: Instant,
}

impl Transcript {
    pub fn now(text: String, is_final: bool) -> Self {
        Self {
            text,
            is_final,
            emitted_at: Instant::now(),
        }
    }
}

pub trait SttProvider {
    fn push_audio(&mut self, frame: &AudioFrame);
    fn transcribe(&mut self, is_final: bool) -> Result<Transcript>;
    fn clear_buffer(&mut self);
    /// Mark the current write position as the start of the active speech segment.
    fn set_start_offset(&mut self);
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockStt {
        buffer_size: usize,
    }

    impl SttProvider for MockStt {
        fn push_audio(&mut self, frame: &AudioFrame) {
            self.buffer_size += frame.samples.len();
        }
        fn clear_buffer(&mut self) {
            self.buffer_size = 0;
        }
        fn set_start_offset(&mut self) {}
        fn transcribe(&mut self, is_final: bool) -> Result<Transcript> {
            Ok(Transcript::now("Mock transcript".to_string(), is_final))
        }
    }

    #[test]
    fn test_mock_stt() {
        let mut mock = MockStt { buffer_size: 0 };
        let frame = AudioFrame::new_mono(vec![0.0; 16_000], 16_000);
        mock.push_audio(&frame);
        assert_eq!(mock.buffer_size, 16_000);

        let transcript = mock.transcribe(true).unwrap();
        assert_eq!(transcript.text, "Mock transcript");
        assert!(transcript.is_final);
    }
}
