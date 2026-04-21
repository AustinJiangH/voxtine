use crate::media::TokenFrame;
use anyhow::Result;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

pub struct LlmConfig {
    pub model_path: String,
    pub n_ctx: u32,
    pub use_gpu: bool,
}

#[derive(Debug, Clone)]
pub enum LlmEvent {
    /// Single token (or token fragment) emitted by the model.
    Token(TokenFrame),
    /// A complete sentence ready to hand to TTS.
    SentenceBoundary(TokenFrame),
    /// Generation reached EOS or aborted.
    Finished,
}

pub trait LlmProvider {
    fn generate_stream(
        &mut self,
        prompt: String,
        tx: mpsc::Sender<LlmEvent>,
        abort_signal: Arc<AtomicBool>,
    ) -> Result<()>;
}

/// Buffers raw tokens until a sentence terminator is seen, then emits a
/// `SentenceBoundary` event. This is what TTS should consume — token-level
/// events are still emitted for UI captions.
pub struct SentenceAccumulator {
    buf: String,
}

impl SentenceAccumulator {
    pub fn new() -> Self {
        Self { buf: String::new() }
    }

    /// Push a token. Returns Some(sentence) if a complete sentence was found.
    pub fn push(&mut self, token: &str) -> Option<String> {
        self.buf.push_str(token);
        if let Some(idx) = self.buf.rfind(|c: char| matches!(c, '.' | '!' | '?')) {
            // Take everything through the terminator, leave the tail (next sentence).
            let cut = idx + 1;
            let sentence: String = self.buf.drain(..cut).collect();
            let trimmed = sentence.trim().to_string();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
        None
    }

    /// Drain anything still buffered (call at Finished).
    pub fn flush(&mut self) -> Option<String> {
        let trimmed = self.buf.trim().to_string();
        self.buf.clear();
        if trimmed.is_empty() { None } else { Some(trimmed) }
    }
}

impl Default for SentenceAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

/// Placeholder LLM engine. Emits a deterministic mock response so the rest of
/// the pipeline (sentence buffering, abort, TTS handoff) can be exercised
/// without a model loaded.
///
/// TODO: replace with a real `mistralrs`-backed engine. The integration needs
/// `MistralRs::new(...)`, a streaming `Request`, and a token receiver loop
/// that respects `abort_signal` on every poll.
pub struct MistralEngine {
    _config: LlmConfig,
}

impl MistralEngine {
    pub fn new(config: LlmConfig) -> Result<Self> {
        Ok(Self { _config: config })
    }
}

impl LlmProvider for MistralEngine {
    fn generate_stream(
        &mut self,
        _prompt: String,
        tx: mpsc::Sender<LlmEvent>,
        abort_signal: Arc<AtomicBool>,
    ) -> Result<()> {
        tokio::spawn(async move {
            let tokens = ["Hello", " world", "!", " How", " can", " I", " help", " you", "?"];
            let mut acc = SentenceAccumulator::new();

            for token in tokens {
                if abort_signal.load(Ordering::Relaxed) {
                    break;
                }
                if tx
                    .send(LlmEvent::Token(TokenFrame::now(token)))
                    .await
                    .is_err()
                {
                    return;
                }
                if let Some(sentence) = acc.push(token) {
                    if tx
                        .send(LlmEvent::SentenceBoundary(TokenFrame::now(sentence)))
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
                tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
            }
            if let Some(tail) = acc.flush() {
                tx.send(LlmEvent::SentenceBoundary(TokenFrame::now(tail)))
                    .await
                    .ok();
            }
            tx.send(LlmEvent::Finished).await.ok();
        });

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentence_accumulator_emits_on_terminator() {
        let mut acc = SentenceAccumulator::new();
        assert!(acc.push("Hello").is_none());
        assert!(acc.push(" world").is_none());
        assert_eq!(acc.push("!").as_deref(), Some("Hello world!"));
        assert!(acc.push(" Next").is_none());
        assert_eq!(acc.flush().as_deref(), Some("Next"));
    }

    #[tokio::test]
    async fn mock_llm_streams_tokens_and_sentences() {
        let mut engine = MistralEngine::new(LlmConfig {
            model_path: String::new(),
            n_ctx: 0,
            use_gpu: false,
        })
        .unwrap();
        let (tx, mut rx) = mpsc::channel(32);
        let abort = Arc::new(AtomicBool::new(false));
        engine.generate_stream("hi".into(), tx, abort).unwrap();

        let mut tokens = String::new();
        let mut sentences: Vec<String> = Vec::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                LlmEvent::Token(t) => tokens.push_str(&t.text),
                LlmEvent::SentenceBoundary(s) => sentences.push(s.text),
                LlmEvent::Finished => break,
            }
        }
        assert_eq!(tokens, "Hello world! How can I help you?");
        assert_eq!(sentences, vec!["Hello world!", "How can I help you?"]);
    }

    #[tokio::test]
    async fn mock_llm_respects_abort() {
        let mut engine = MistralEngine::new(LlmConfig {
            model_path: String::new(),
            n_ctx: 0,
            use_gpu: false,
        })
        .unwrap();
        let (tx, mut rx) = mpsc::channel(32);
        let abort = Arc::new(AtomicBool::new(true));
        engine.generate_stream("hi".into(), tx, abort).unwrap();

        let mut token_count = 0;
        while let Some(ev) = rx.recv().await {
            if let LlmEvent::Token(_) = ev {
                token_count += 1;
            }
            if matches!(ev, LlmEvent::Finished) {
                break;
            }
        }
        assert_eq!(token_count, 0);
    }
}
