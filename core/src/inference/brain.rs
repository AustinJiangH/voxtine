//! Agent-mode response controller.
//!
//! `Brain` is the Agent-mode counterpart to `LlmProvider`'s role in
//! Direct mode. Where a `LlmProvider` generates tokens from a single
//! `GenerationRequest`, a `Brain` is the *response* — it receives the
//! user's final transcript, emits arbitrary text chunks for TTS, and
//! has complete freedom in how it arrives at those chunks. Multiple
//! LLM calls per turn, RAG, filler audio, routing between models —
//! all composition concerns that live inside a Brain.
//!
//! **Direct vs Agent modes:** Direct mode (the default) drives one
//! `LlmProvider` per turn through the pipeline's built-in
//! request-builder + tool-dispatch loop. Agent mode (this trait) hands
//! control over to a user-supplied `Brain` that orchestrates whatever
//! it wants. Pick Direct for a standard conversational agent, Agent
//! for anything that doesn't fit the "one LLM call → tokens → TTS"
//! shape.

use crate::inference::traits::{GenerationRequest, LlmEvent, LlmProvider, Message, SamplingParams};
use anyhow::Result;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use tokio::sync::mpsc;

/// A response controller. Given the user's final transcript, emit
/// text chunks via `tx` that the pipeline will sentence-batch and
/// feed to TTS.
pub trait Brain: Send {
    fn respond(
        &mut self,
        user_text: String,
        tx: mpsc::Sender<String>,
        abort: Arc<AtomicBool>,
    ) -> Result<()>;
}

/// Built-in Brain: wraps an `LlmProvider`, adds a system prompt and
/// cross-turn conversation history. This is what
/// `LlmProvider::as_brain(system_prompt)` returns at the Python SDK
/// layer. For users who want a single-LLM conversational agent
/// without writing a generator.
pub struct LlmBrain<L: LlmProvider + Send + 'static> {
    llm: Arc<tokio::sync::Mutex<L>>,
    system_prompt: Option<String>,
    sampling: SamplingParams,
    /// Rolling history: every user message + assistant reply across
    /// turns. The LLM is re-prompted with the full history each turn.
    /// Callers that want bounded history can swap in a trimming
    /// policy via `with_history_limit`.
    history: Arc<StdMutex<Vec<Message>>>,
    history_limit: Option<usize>,
    /// Forwarded into every `GenerationRequest` we hand the LLM.
    /// `false` (default) suppresses model-side reasoning blocks for
    /// reasoning-capable models so turns stay low-latency. Set
    /// `true` via [`with_thinking`] to let the model emit a
    /// `<think>...</think>` reasoning trace; the runtime separates
    /// it out so the UI can render it without TTS speaking it.
    enable_thinking: bool,
}

impl<L: LlmProvider + Send + 'static> LlmBrain<L> {
    pub fn new(llm: L) -> Self {
        Self {
            llm: Arc::new(tokio::sync::Mutex::new(llm)),
            system_prompt: None,
            sampling: SamplingParams::default(),
            history: Arc::new(StdMutex::new(Vec::new())),
            history_limit: None,
            enable_thinking: false,
        }
    }

    /// Forward `enable_thinking` to every `GenerationRequest` this
    /// brain produces. Default `false`. See `GenerationRequest`'s
    /// field doc for the user-visible behaviour.
    pub fn with_thinking(mut self, enable: bool) -> Self {
        self.enable_thinking = enable;
        self
    }

    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    pub fn with_sampling(mut self, sampling: SamplingParams) -> Self {
        self.sampling = sampling;
        self
    }

    /// Keep at most this many *messages* of history (user + assistant
    /// pairs count as 2). Oldest dropped when the limit is exceeded.
    pub fn with_history_limit(mut self, n: usize) -> Self {
        self.history_limit = Some(n);
        self
    }

    pub fn history_len(&self) -> usize {
        self.history.lock().unwrap().len()
    }
}

impl<L: LlmProvider + Send + 'static> Brain for LlmBrain<L> {
    fn respond(
        &mut self,
        user_text: String,
        tx: mpsc::Sender<String>,
        abort: Arc<AtomicBool>,
    ) -> Result<()> {
        // Build the prompt's message list WITHOUT committing the user
        // message to history yet — if the LLM launch fails we don't
        // want to poison history with an orphan user turn. The
        // message is recorded in the spawned task below, after
        // generate_stream returns Ok.
        let user_message = Message::user(user_text);
        let messages = {
            let history = self.history.lock().unwrap();
            let mut msgs = history.clone();
            msgs.push(user_message.clone());
            if let Some(limit) = self.history_limit {
                if msgs.len() > limit {
                    let drop = msgs.len() - limit;
                    msgs.drain(0..drop);
                }
            }
            msgs
        };
        let request = GenerationRequest {
            messages,
            system_prompt: self.system_prompt.clone(),
            sampling: self.sampling.clone(),
            max_tokens: None,
            stop: Vec::new(),
            tools: Vec::new(),
            enable_thinking: self.enable_thinking,
        };

        let llm = self.llm.clone();
        let history_for_task = self.history.clone();
        let history_limit = self.history_limit;
        tokio::spawn(async move {
            let (llm_tx, mut llm_rx) = mpsc::channel::<LlmEvent>(32);
            {
                let mut guard = llm.lock().await;
                if let Err(e) = guard.generate_stream(request, llm_tx, abort.clone()) {
                    log::warn!("LlmBrain: generate_stream failed: {e}");
                    return;
                }
            }
            // Launch succeeded — now it's safe to commit the user
            // message to history.
            {
                let mut history = history_for_task.lock().unwrap();
                history.push(user_message);
                if let Some(limit) = history_limit {
                    if history.len() > limit {
                        let drop = history.len() - limit;
                        history.drain(0..drop);
                    }
                }
            }
            let mut assistant_text = String::new();
            while let Some(event) = llm_rx.recv().await {
                if abort.load(Ordering::Relaxed) {
                    return;
                }
                match event {
                    LlmEvent::Token(t) => {
                        assistant_text.push_str(&t.text);
                        if tx.send(t.text).await.is_err() {
                            return;
                        }
                    }
                    LlmEvent::SentenceBoundary(_) => {
                        // Don't double-forward; pipeline runs its own
                        // SentenceAccumulator over Brain output.
                    }
                    LlmEvent::ToolCall(_) => {
                        // Agent-mode tool calls: LlmBrain doesn't
                        // auto-dispatch (that's Direct-mode territory).
                        // A tool-aware brain would subclass or compose
                        // this to handle calls inline.
                    }
                    LlmEvent::ThinkingDelta(_) => {
                        // Agent-mode brain: reasoning content is
                        // pipeline-handled in Direct mode. The Agent
                        // path is a simpler text-channel interface,
                        // so we drop reasoning here. Models that need
                        // to surface reasoning through Agent mode
                        // would compose / subclass `LlmBrain`.
                    }
                    LlmEvent::PromptProcessed { .. } => {
                        // Agent-mode doesn't surface KV-reuse metrics
                        // to the pipeline (TurnMetrics comes from the
                        // brain's own cadence, not the LLM's). Ignore.
                    }
                    LlmEvent::Finished { .. } => break,
                }
            }
            // Record the assistant's reply in history for the next
            // turn, then trim.
            if !assistant_text.is_empty() {
                let mut history = history_for_task.lock().unwrap();
                history.push(Message::assistant(assistant_text));
                if let Some(limit) = history_limit {
                    if history.len() > limit {
                        let drop = history.len() - limit;
                        history.drain(0..drop);
                    }
                }
            }
        });
        Ok(())
    }
}

/// Convenience constructor for wrapping an `LlmProvider` as a Brain
/// at the call site.
pub fn llm_as_brain<L: LlmProvider + Send + 'static>(
    llm: L,
    system_prompt: impl Into<String>,
) -> LlmBrain<L> {
    LlmBrain::new(llm).with_system_prompt(system_prompt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::traits::{Capabilities, FinishReason, LlmConfig, MistralEngine};
    use std::time::Duration;

    #[tokio::test]
    async fn llm_brain_emits_string_chunks_from_wrapped_llm() {
        let llm = MistralEngine::new(LlmConfig {
            model_path: String::new(),
            n_ctx: 0,
            use_gpu: false,
        })
        .unwrap();
        let mut brain = LlmBrain::new(llm).with_system_prompt("terse");

        let (tx, mut rx) = mpsc::channel::<String>(32);
        let abort = Arc::new(AtomicBool::new(false));
        brain.respond("hi".into(), tx, abort).unwrap();

        let mut assembled = String::new();
        while let Some(chunk) = rx.recv().await {
            assembled.push_str(&chunk);
        }
        assert_eq!(assembled, "Hello world! How can I help you?");
    }

    #[tokio::test]
    async fn llm_brain_tracks_conversation_history() {
        let llm = MistralEngine::new(LlmConfig {
            model_path: String::new(),
            n_ctx: 0,
            use_gpu: false,
        })
        .unwrap();
        let mut brain = LlmBrain::new(llm);
        assert_eq!(brain.history_len(), 0);

        let (tx, mut rx) = mpsc::channel::<String>(32);
        let abort = Arc::new(AtomicBool::new(false));
        brain.respond("hi".into(), tx, abort).unwrap();
        while rx.recv().await.is_some() {}

        // Give the spawned task a moment to flush history.
        tokio::time::sleep(Duration::from_millis(50)).await;

        // User message + assistant reply = 2 entries.
        assert_eq!(brain.history_len(), 2);
    }

    #[tokio::test]
    async fn llm_brain_respects_abort() {
        let llm = MistralEngine::new(LlmConfig {
            model_path: String::new(),
            n_ctx: 0,
            use_gpu: false,
        })
        .unwrap();
        let mut brain = LlmBrain::new(llm);
        let (tx, mut rx) = mpsc::channel::<String>(32);
        let abort = Arc::new(AtomicBool::new(true));
        brain.respond("hi".into(), tx, abort).unwrap();

        let mut chunks = 0;
        while rx.recv().await.is_some() {
            chunks += 1;
        }
        // MistralEngine checks abort per-token and exits; some chunks
        // may have been emitted before it polled. Just require the
        // stream ends cleanly rather than runs to the full 9 tokens.
        assert!(
            chunks < 9,
            "abort should truncate the output (got {chunks})"
        );
    }

    /// Simple custom Brain: yields canned strings regardless of user
    /// input. Demonstrates that any Send type implementing Brain works.
    struct CannedBrain {
        responses: Vec<&'static str>,
    }
    impl Brain for CannedBrain {
        fn respond(
            &mut self,
            _user_text: String,
            tx: mpsc::Sender<String>,
            abort: Arc<AtomicBool>,
        ) -> Result<()> {
            let responses = self.responses.clone();
            tokio::spawn(async move {
                for r in responses {
                    if abort.load(Ordering::Relaxed) {
                        return;
                    }
                    tx.send(r.to_string()).await.ok();
                }
            });
            Ok(())
        }
    }

    #[tokio::test]
    async fn custom_brain_yields_strings() {
        let mut brain = CannedBrain {
            responses: vec!["Hello ", "world!"],
        };
        let (tx, mut rx) = mpsc::channel::<String>(8);
        let abort = Arc::new(AtomicBool::new(false));
        brain.respond("hi".into(), tx, abort).unwrap();
        let mut collected = String::new();
        while let Some(chunk) = rx.recv().await {
            collected.push_str(&chunk);
        }
        assert_eq!(collected, "Hello world!");
    }

    #[test]
    fn unused_finish_reason_import_compiles() {
        // Silences unused-import warnings in test scaffolding.
        let _ = FinishReason::EndOfStream;
        let _ = Capabilities {
            backend: "x",
            model_name: String::new(),
            context_length: 0,
            device: String::new(),
            supports_tools: false,
        };
    }

    /// LlmProvider whose `generate_stream` always returns `Err`.
    /// Simulates a backend that refuses to launch (OOM, model not
    /// loaded, bad request) so we can verify LlmBrain doesn't poison
    /// conversation history with an orphan user message.
    struct FailingLlm;
    impl LlmProvider for FailingLlm {
        fn capabilities(&self) -> Capabilities {
            Capabilities {
                backend: "failing-test",
                model_name: "FailingLlm".into(),
                context_length: 0,
                device: "test".into(),
                supports_tools: false,
            }
        }
        fn generate_stream(
            &mut self,
            _request: GenerationRequest,
            _tx: mpsc::Sender<LlmEvent>,
            _abort: Arc<AtomicBool>,
        ) -> Result<()> {
            anyhow::bail!("backend refused launch")
        }
    }

    #[tokio::test]
    async fn llm_brain_does_not_commit_user_message_on_launch_failure() {
        let mut brain = LlmBrain::new(FailingLlm);
        assert_eq!(brain.history_len(), 0);

        let (tx, mut rx) = mpsc::channel::<String>(8);
        let abort = Arc::new(AtomicBool::new(false));
        brain.respond("first utterance".into(), tx, abort).unwrap();

        // No chunks should arrive.
        assert!(rx.recv().await.is_none());

        // Give the spawned task a moment to run and log its failure.
        tokio::time::sleep(Duration::from_millis(50)).await;

        // History must still be empty — otherwise the next turn would
        // re-prompt with a stale orphan user message.
        assert_eq!(
            brain.history_len(),
            0,
            "history should not carry an orphan user message when launch fails"
        );
    }
}
