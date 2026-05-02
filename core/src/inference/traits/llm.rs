use crate::media::TokenFrame;
use anyhow::Result;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

// ---------------------------------------------------------------------
// LlmConfig — backend-agnostic construction hints. Concrete backends
// take their own per-impl config (model paths, device, KV cache size,
// etc.) and accept this when an aspect generalises across them.
// ---------------------------------------------------------------------

pub struct LlmConfig {
    pub model_path: String,
    pub n_ctx: u32,
    pub use_gpu: bool,
}

// ---------------------------------------------------------------------
// Conversation messages — structured prompt input.
// ---------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// For tool-result messages, the id of the tool call this is
    /// responding to. `None` for everything else. Mirrors the
    /// `tool_call_id` field that OpenAI-shaped APIs expect; backends
    /// with their own tool conventions can ignore it.
    pub tool_call_id: Option<String>,
    /// For assistant messages, the tool calls the assistant requested
    /// in this turn. Empty for non-assistant messages and for assistant
    /// messages that didn't invoke any tool. Backends that natively
    /// understand tool calls render this structurally; backends without
    /// native support fall back to embedding `<tool_call>{json}</tool_call>`
    /// markers in `content` at flatten-time so the chat template still
    /// sees the calls (most modern templates accept this shape).
    pub tool_calls: Vec<ToolCall>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            tool_call_id: None,
            tool_calls: Vec::new(),
        }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            tool_call_id: None,
            tool_calls: Vec::new(),
        }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            tool_call_id: None,
            tool_calls: Vec::new(),
        }
    }
    /// Assistant message that invoked one or more tool calls. `content`
    /// is the assistant's free-text reply (often empty when the model
    /// responds entirely through tool calls); `calls` is the list of
    /// invocations the model emitted. Used both within-turn (to build
    /// continuation requests) and cross-turn (the structured history
    /// of what the assistant did in prior turns).
    pub fn assistant_with_tool_calls(content: impl Into<String>, calls: Vec<ToolCall>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            tool_call_id: None,
            tool_calls: calls,
        }
    }
    /// Tool result message. `call_id` matches the `LlmEvent::ToolCall.call_id`
    /// the LLM emitted to request this result.
    pub fn tool(content: impl Into<String>, call_id: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            tool_call_id: Some(call_id.into()),
            tool_calls: Vec::new(),
        }
    }
}

/// Definition of a tool the LLM can choose to invoke. `parameters_schema`
/// is a JSON-encoded JSON Schema; the engine doesn't parse it (deps-free
/// trait surface) — backends that natively support tools forward it
/// verbatim, backends that don't ignore the field.
#[derive(Debug, Clone)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub parameters_schema: String,
}

// ---------------------------------------------------------------------
// Sampling parameters — common across backends.
// ---------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            repetition_penalty: 1.1,
        }
    }
}

// ---------------------------------------------------------------------
// GenerationRequest — the single input shape every backend agrees on.
// Backends that work in flat strings concatenate roles via their own
// chat template internally; backends that natively support structured
// messages use them directly.
// ---------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub messages: Vec<Message>,
    pub system_prompt: Option<String>,
    pub sampling: SamplingParams,
    pub max_tokens: Option<usize>,
    pub stop: Vec<String>,
    /// Tool definitions the LLM may invoke. Empty for a tool-less
    /// generation. Backends that don't support tools ignore the field.
    /// `Capabilities::supports_tools` advertises whether a backend
    /// will actually act on this.
    pub tools: Vec<ToolDef>,
    /// When `false` (the default), the engine appends a Qwen3-style
    /// `<think>\n\n</think>\n\n` suppression marker after the
    /// chat-template-rendered prompt so reasoning-capable models
    /// skip the thinking step entirely. Models without
    /// thinking-mode treat the marker as part of the assistant
    /// turn and behave normally.
    ///
    /// When `true`, the prompt is left alone — the model emits its
    /// reasoning trace inside `<think>...</think>` markers. The
    /// runtime's [`crate::inference::runtimes::llama_cpp::ThinkParser`]
    /// splits that off into a separate event stream so the UI can
    /// render reasoning in its own bubble and TTS skips it.
    pub enable_thinking: bool,
}

impl GenerationRequest {
    /// Construct a single-turn user request with default sampling.
    /// The pipeline uses this when launching the LLM on a final
    /// transcript with no conversation history.
    pub fn from_user(text: impl Into<String>) -> Self {
        Self {
            messages: vec![Message::user(text)],
            system_prompt: None,
            sampling: SamplingParams::default(),
            max_tokens: None,
            stop: Vec::new(),
            tools: Vec::new(),
            enable_thinking: false,
        }
    }

    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    pub fn with_sampling(mut self, sampling: SamplingParams) -> Self {
        self.sampling = sampling;
        self
    }

    pub fn with_max_tokens(mut self, n: usize) -> Self {
        self.max_tokens = Some(n);
        self
    }

    pub fn with_stop(mut self, stop: Vec<String>) -> Self {
        self.stop = stop;
        self
    }

    pub fn with_tools(mut self, tools: Vec<ToolDef>) -> Self {
        self.tools = tools;
        self
    }
}

// ---------------------------------------------------------------------
// Capabilities — what a backend reports about itself for the GUI's
// settings page, the latency HUD, and any selection logic.
// ---------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Capabilities {
    pub backend: &'static str,
    pub model_name: String,
    pub context_length: usize,
    pub device: String,
    pub supports_tools: bool,
}

// ---------------------------------------------------------------------
// FinishReason — why generation stopped. Distinguishes EOS from
// MaxTokens from Aborted (barge-in) so the UI can react appropriately
// and TurnMetrics can record the outcome.
// ---------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize),
    // Adjacently-tagged (`{"type": ..., "value": ...}`) rather than
    // internally-tagged: serde's internally-tagged format can't encode
    // newtype variants carrying a primitive (the `Error(String)` arm).
    // Adjacent tagging handles unit + newtype variants uniformly —
    // frontends see `{"type":"error","value":"boom"}` for errors and
    // `{"type":"max_tokens"}` for unit variants.
    serde(tag = "type", content = "value", rename_all = "snake_case")
)]
pub enum FinishReason {
    EndOfStream,
    MaxTokens,
    Aborted,
    /// Generation paused because the LLM emitted one or more tool
    /// calls. Caller is expected to dispatch them, append the results
    /// to the conversation as `Message::tool(...)`, and re-launch the
    /// LLM via a new `generate_stream` call.
    ToolCall,
    Error(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ToolCall {
    /// Stable id the LLM assigned to this call. Matches the
    /// `tool_call_id` on the resulting `Message::tool(...)`.
    pub call_id: String,
    pub name: String,
    /// JSON-encoded arguments object. The engine doesn't parse it;
    /// downstream tool dispatchers do.
    pub arguments: String,
}

#[derive(Debug, Clone)]
pub enum LlmEvent {
    Token(TokenFrame),
    SentenceBoundary(TokenFrame),
    /// LLM has decided to invoke a tool. Followed by `Finished` with
    /// `FinishReason::ToolCall`.
    ToolCall(ToolCall),
    /// Streaming reasoning content from a `<think>...</think>`
    /// block. Only emitted when `GenerationRequest.enable_thinking
    /// == true`. The runtime's `ThinkParser` strips the opening /
    /// closing markers themselves; the `text` carries pure
    /// reasoning content (may include leading/trailing whitespace
    /// the model emitted just inside the markers).
    ///
    /// Downstream contract:
    ///
    /// * The synth worker MUST NOT feed this to TTS.
    /// * No `SentenceBoundary` is emitted for reasoning content —
    ///   it never reaches the sentence segmenter.
    /// * Pipelines forward this as `PipelineEvent::ThinkingDelta`
    ///   → `EngineEvent::ThinkingDelta` so the UI can render
    ///   reasoning in its own chat bubble.
    ThinkingDelta(TokenFrame),
    /// Emitted by backends that can quantify prompt-side KV reuse
    /// (llama.cpp does this via its longest-common-prefix check;
    /// backends without a cache emit `reused_tokens = 0`). Fires once
    /// per `generate_stream` invocation, after prompt decode completes
    /// and before the first `Token`. Pipeline stamps `TurnMetrics` with
    /// these values so observers can see how much re-tokenisation the
    /// cache saved turn-over-turn.
    PromptProcessed {
        /// Tokens that matched the backend's stored KV state and
        /// therefore skipped decode.
        reused_tokens: usize,
        /// Tokens that had to be freshly decoded this turn.
        new_tokens: usize,
    },
    Finished {
        reason: FinishReason,
    },
}

pub trait LlmProvider {
    fn capabilities(&self) -> Capabilities;
    fn generate_stream(
        &mut self,
        request: GenerationRequest,
        tx: mpsc::Sender<LlmEvent>,
        abort_signal: Arc<AtomicBool>,
    ) -> Result<()>;

    /// Reset any accumulated conversational state. After this call, the
    /// next `generate_stream` must be processed as a fresh conversation
    /// (e.g. a backend that caches KV across turns must drop that cache).
    ///
    /// Default: no-op, which is correct for backends that re-tokenise
    /// the full prompt on every call and carry no inter-call state
    /// (the mock, for instance).
    ///
    /// TODO(follow-up): the pipeline doesn't yet call this. Wiring it
    /// into `PipelineBuilder::end_conversation` / the handoff between
    /// barge-in turns is tracked separately; the trait default keeps
    /// this change purely additive for now.
    fn reset_conversation(&mut self) {}

    /// Pre-decode a representative request so the backend's KV cache
    /// warms with the expensive prompt prefix (system prompt + tools
    /// section + chat-template scaffolding). On the first real turn,
    /// the longest-common-prefix match skips re-decoding that prefix
    /// and the model produces its first token in <1 s instead of
    /// 10-15 s.
    ///
    /// Engines should:
    /// 1. Run the provided request through `generate_stream` (the
    ///    `max_tokens` is already clamped small by the caller — 1 is
    ///    enough to complete the sampling loop).
    /// 2. Drain the event stream until `Finished`.
    /// 3. **NOT** reset the KV cache afterwards — the whole point is
    ///    to leave the prefix in place. `reset_conversation` remains
    ///    the correct escape hatch when a fresh context is needed.
    ///
    /// Default: no-op. Backends that don't cache across calls have
    /// nothing to prime; backends with KV caches should override.
    /// Returns a result so backends can surface real errors (bad
    /// prompt, worker crash), but the caller will treat a failure
    /// as non-fatal — the first real turn just pays the cold cost.
    fn prime(&mut self, _request: GenerationRequest) -> Result<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------------
// Sentence accumulator — small helper backends can use to bucket
// tokens into sentences for TTS handoff.
// ---------------------------------------------------------------------

pub struct SentenceAccumulator {
    buf: String,
}

/// Hard sentence terminators. A flush at one of these is unconditional
/// once the buffer past the boundary clears `MIN_LEN_TERMINAL`.
///
/// `\n` is deliberately NOT a terminator: this accumulator feeds the
/// TTS path, and models routinely soft-wrap long sentences mid-line
/// in their plaintext output. A mid-sentence newline split becomes
/// two TTS calls and an audible gap. Newlines are stripped on push
/// (replaced with a space) so any remaining word boundaries survive
/// while the formatting-only cue disappears.
const FLUSH_TERMINAL: &[char] = &['.', '!', '?'];
/// Soft clause boundaries. Flush only if we haven't flushed at a
/// hard terminator already AND the buffer past the boundary clears
/// `MIN_LEN_SOFT`. Lets phrases like "Sure," ship to TTS without
/// waiting for the trailing period.
///
/// Colon (`:`) is intentionally excluded — it's almost always part
/// of a time / ratio / namespace ("10:30", "key: value", "std::io")
/// rather than a sentence break. Same call as voixful
/// (`voixful/src/voixful/text.py:6`).
const FLUSH_SOFT: &[char] = &[',', ';'];
/// Minimum buffer length (chars) required before a hard terminator
/// triggers a flush. Filters single-letter false-positives like "I."
/// without losing real sentences.
const MIN_LEN_TERMINAL: usize = 5;
/// Minimum buffer length (chars) required before a soft boundary
/// triggers a flush. Prevents noise like ", " from cutting micro-
/// fragments. Mirrors `voixful/text.py:9-10`.
const MIN_LEN_SOFT: usize = 3;

impl SentenceAccumulator {
    pub fn new() -> Self {
        Self { buf: String::new() }
    }

    /// Push a token. Returns a sentence-or-clause to ship to TTS
    /// when one boundary materialises in the buffer.
    ///
    /// Boundary policy mirrors voixful (`voixful/src/voixful/text.py`
    /// + `llm/mlx.py:288-296`): flush at `,`, `;`, `:`, `.`, `!`,
    /// `?`, `\n` once the run-up clears a small minimum. Conversational
    /// LLM output is full of clause boundaries, and waiting for the
    /// trailing period before any TTS work begins is the single
    /// largest contributor to per-response latency on the live path.
    /// See [[2026-04-26 Per-Response Streaming Latency]].
    pub fn push(&mut self, token: &str) -> Option<String> {
        // Strip newlines as we accumulate. They're formatting cues
        // for the UI text bubble (which sees `LlmEvent::Token` raw)
        // but pure noise for the TTS path. Replacing with a space
        // preserves word boundaries; collapsing runs would be
        // gratuitous.
        for ch in token.chars() {
            if matches!(ch, '\n' | '\r') {
                self.buf.push(' ');
            } else {
                self.buf.push(ch);
            }
        }
        let cut = Self::find_flush_point(&self.buf)?;
        let sentence: String = self.buf.drain(..cut).collect();
        let trimmed = sentence.trim().to_string();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }

    /// Locate the byte index *after* the boundary character to drain
    /// up to (exclusive). Prefer the latest hard terminator if any
    /// clears `MIN_LEN_TERMINAL`; otherwise the latest soft boundary
    /// if it clears `MIN_LEN_SOFT`. Length is measured in chars (not
    /// bytes) so multi-byte UTF-8 doesn't get short-changed.
    fn find_flush_point(buf: &str) -> Option<usize> {
        let viable = |idx: usize, min: usize| -> Option<usize> {
            // idx is the byte offset of the boundary char; cut is
            // the byte offset just past it.
            let cut = idx + buf[idx..].chars().next()?.len_utf8();
            if buf[..cut].chars().count() >= min {
                Some(cut)
            } else {
                None
            }
        };
        if let Some(idx) = buf.rfind(FLUSH_TERMINAL) {
            if let Some(cut) = viable(idx, MIN_LEN_TERMINAL) {
                return Some(cut);
            }
        }
        if let Some(idx) = buf.rfind(FLUSH_SOFT) {
            return viable(idx, MIN_LEN_SOFT);
        }
        None
    }

    pub fn flush(&mut self) -> Option<String> {
        let trimmed = self.buf.trim().to_string();
        self.buf.clear();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }
}

impl Default for SentenceAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------
// MistralEngine — placeholder mock backend. Emits a deterministic
// response so the rest of the pipeline can be exercised without a
// model. Real backends (`llama_cpp`, `mlx`, `openvino`) will live in
// sibling modules under their own Cargo features.
// ---------------------------------------------------------------------

pub struct MistralEngine {
    _config: LlmConfig,
}

impl MistralEngine {
    pub fn new(config: LlmConfig) -> Result<Self> {
        Ok(Self { _config: config })
    }
}

impl LlmProvider for MistralEngine {
    fn capabilities(&self) -> Capabilities {
        #[allow(clippy::used_underscore_binding)]
        Capabilities {
            backend: "mock",
            model_name: "mistral-mock".into(),
            context_length: self._config.n_ctx as usize,
            device: "CPU".into(),
            supports_tools: false,
        }
    }

    fn generate_stream(
        &mut self,
        _request: GenerationRequest,
        tx: mpsc::Sender<LlmEvent>,
        abort_signal: Arc<AtomicBool>,
    ) -> Result<()> {
        tokio::spawn(async move {
            let tokens = [
                "Hello", " world", "!", " How", " can", " I", " help", " you", "?",
            ];
            let mut acc = SentenceAccumulator::new();
            let mut aborted = false;

            for token in tokens {
                if abort_signal.load(Ordering::Relaxed) {
                    aborted = true;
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
            if !aborted {
                if let Some(tail) = acc.flush() {
                    tx.send(LlmEvent::SentenceBoundary(TokenFrame::now(tail)))
                        .await
                        .ok();
                }
            }
            let reason = if aborted {
                FinishReason::Aborted
            } else {
                FinishReason::EndOfStream
            };
            tx.send(LlmEvent::Finished { reason }).await.ok();
        });

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn message_constructors() {
        assert_eq!(Message::user("hi").role, Role::User);
        assert_eq!(Message::system("p").role, Role::System);
        assert_eq!(Message::assistant("ok").role, Role::Assistant);
        let tool_msg = Message::tool("r", "call_123");
        assert_eq!(tool_msg.role, Role::Tool);
        assert_eq!(tool_msg.tool_call_id.as_deref(), Some("call_123"));
    }

    #[test]
    fn generation_request_builder() {
        let req = GenerationRequest::from_user("hello")
            .with_system_prompt("you are X")
            .with_max_tokens(64);
        assert_eq!(req.messages.len(), 1);
        assert_eq!(req.messages[0].role, Role::User);
        assert_eq!(req.system_prompt.as_deref(), Some("you are X"));
        assert_eq!(req.max_tokens, Some(64));
    }

    #[test]
    fn sentence_accumulator_emits_on_terminator() {
        let mut acc = SentenceAccumulator::new();
        assert!(acc.push("Hello").is_none());
        assert!(acc.push(" world").is_none());
        assert_eq!(acc.push("!").as_deref(), Some("Hello world!"));
        assert!(acc.push(" Next").is_none());
        assert_eq!(acc.flush().as_deref(), Some("Next"));
    }

    #[test]
    fn sentence_accumulator_flushes_at_comma_clause() {
        // The headline Phase F behaviour: a soft boundary ships the
        // leading clause to TTS without waiting for the period.
        let mut acc = SentenceAccumulator::new();
        assert_eq!(
            acc.push("Sure,").as_deref(),
            Some("Sure,"),
            "comma after a 5-char clause should flush",
        );
        assert!(acc.push(" let me check").is_none());
        assert_eq!(
            acc.push(" that for you.").as_deref(),
            Some("let me check that for you."),
        );
    }

    #[test]
    fn sentence_accumulator_respects_soft_min_length() {
        // Below MIN_LEN_SOFT the comma is held — prevents micro-
        // fragments like ", " from cutting on noise.
        let mut acc = SentenceAccumulator::new();
        assert!(acc.push(",").is_none());
        assert!(acc.push("a").is_none());
        // "ab," is 3 chars including the comma → flush.
        assert_eq!(acc.push("b,").as_deref(), Some(",ab,"));
    }

    #[test]
    fn sentence_accumulator_respects_terminal_min_length() {
        // A bare "." with nothing meaningful in front shouldn't
        // ship a 1-char "sentence". MIN_LEN_TERMINAL is 5.
        let mut acc = SentenceAccumulator::new();
        assert!(acc.push("Hi").is_none());
        assert!(acc.push(".").is_none(), "Hi. is below MIN_LEN_TERMINAL");
        assert_eq!(
            acc.push(" there.").as_deref(),
            Some("Hi. there."),
        );
    }

    #[test]
    fn sentence_accumulator_prefers_terminal_over_soft() {
        // When both kinds of boundary are present, the latest hard
        // terminator wins so multi-clause sentences aren't split mid-
        // phrase when the period has already arrived.
        let mut acc = SentenceAccumulator::new();
        assert_eq!(
            acc.push("First clause, second clause.").as_deref(),
            Some("First clause, second clause."),
        );
    }

    #[test]
    fn sentence_accumulator_does_not_flush_on_newline() {
        // Newlines are formatting noise for TTS: a mid-sentence
        // soft-wrap from the model used to flush here and produce
        // two TTS calls (audible gap). The accumulator now treats
        // `\n` as a space and waits for a real terminator.
        let mut acc = SentenceAccumulator::new();
        assert!(acc.push("Dolphins use them while digging\nin").is_none());
        assert_eq!(
            acc.push(" the sand.").as_deref(),
            Some("Dolphins use them while digging in the sand."),
        );
    }

    #[test]
    fn sentence_accumulator_flushes_on_terminator_after_newline() {
        // A `\n` followed by a terminator still flushes — the `.`
        // (or `!`/`?`) is what triggers, the newline is just a space.
        let mut acc = SentenceAccumulator::new();
        assert_eq!(
            acc.push("Line one\nstill the same sentence.").as_deref(),
            Some("Line one still the same sentence."),
        );
    }

    #[test]
    fn sentence_accumulator_does_not_split_on_colon() {
        // Voixful intentionally excludes `:` from soft enders so
        // "10:30", "key: value", "std::io" don't fragment. Confirm.
        let mut acc = SentenceAccumulator::new();
        assert!(acc.push("Meeting at 10:30").is_none());
        assert!(acc.push(" sharp").is_none());
        assert_eq!(
            acc.push(".").as_deref(),
            Some("Meeting at 10:30 sharp."),
        );
    }

    #[test]
    fn sentence_accumulator_empty_token_push() {
        let mut acc = SentenceAccumulator::new();
        assert!(acc.push("").is_none());
        assert!(acc.push("Hi").is_none());
        assert!(acc.push("").is_none());
        assert_eq!(acc.push(" there.").as_deref(), Some("Hi there."));
    }

    #[test]
    fn sentence_accumulator_handles_multibyte_utf8() {
        // MIN_LEN_* counts chars, not bytes, so a clause with multi-
        // byte glyphs still flushes at the right point.
        let mut acc = SentenceAccumulator::new();
        // "Привет," is 7 chars (Cyrillic + comma) — well above
        // MIN_LEN_SOFT.
        assert_eq!(acc.push("Привет,").as_deref(), Some("Привет,"));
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
        engine
            .generate_stream(GenerationRequest::from_user("hi"), tx, abort)
            .unwrap();

        let mut tokens = String::new();
        let mut sentences: Vec<String> = Vec::new();
        let mut finish_reason: Option<FinishReason> = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                LlmEvent::Token(t) => tokens.push_str(&t.text),
                LlmEvent::SentenceBoundary(s) => sentences.push(s.text),
                LlmEvent::ToolCall(_) => {}
                LlmEvent::ThinkingDelta(_) => {}
                LlmEvent::PromptProcessed { .. } => {}
                LlmEvent::Finished { reason } => {
                    finish_reason = Some(reason);
                    break;
                }
            }
        }
        assert_eq!(tokens, "Hello world! How can I help you?");
        assert_eq!(sentences, vec!["Hello world!", "How can I help you?"]);
        assert_eq!(finish_reason, Some(FinishReason::EndOfStream));
    }

    #[tokio::test]
    async fn mock_llm_respects_abort_and_reports_aborted() {
        let mut engine = MistralEngine::new(LlmConfig {
            model_path: String::new(),
            n_ctx: 0,
            use_gpu: false,
        })
        .unwrap();
        let (tx, mut rx) = mpsc::channel(32);
        let abort = Arc::new(AtomicBool::new(true));
        engine
            .generate_stream(GenerationRequest::from_user("hi"), tx, abort)
            .unwrap();

        let mut token_count = 0;
        let mut finish_reason: Option<FinishReason> = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                LlmEvent::Token(_) => token_count += 1,
                LlmEvent::Finished { reason } => {
                    finish_reason = Some(reason);
                    break;
                }
                _ => {}
            }
        }
        assert_eq!(token_count, 0);
        assert_eq!(finish_reason, Some(FinishReason::Aborted));
    }

    #[test]
    fn mock_capabilities() {
        let engine = MistralEngine::new(LlmConfig {
            model_path: String::new(),
            n_ctx: 4096,
            use_gpu: false,
        })
        .unwrap();
        let caps = engine.capabilities();
        assert_eq!(caps.backend, "mock");
        assert_eq!(caps.context_length, 4096);
        assert!(!caps.supports_tools);
    }
}
