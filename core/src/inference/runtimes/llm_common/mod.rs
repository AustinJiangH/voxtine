//! Backend-agnostic LLM runtime helpers.
//!
//! Compiled when **any** real LLM runtime feature is on (today
//! `arch-llama-cpp` and / or `llm-mlx`). Contains pieces that every
//! Hermes/Qwen-style chat-template backend needs the same way:
//!
//! * [`prompt`] — flattens a [`GenerationRequest`](crate::inference::traits::GenerationRequest)
//!   into role-tagged turns, injects the Hermes/Qwen `<tools>` section
//!   into the system message, renders assistant turns whose
//!   `tool_calls` need to be encoded as inline `<tool_call>` markers,
//!   and a plain `role: content\n` fallback prompt.
//! * [`kv`] — `longest_common_prefix` for tokeniser-output KV-cache
//!   reuse. Works on any token type (`PartialEq`).
//! * [`tool_call_parser`] — streaming parser that turns inline
//!   `<tool_call>{json}</tool_call>` markers in a generated text stream
//!   into structured [`ToolCall`](crate::inference::traits::ToolCall)
//!   events. Designed to handle pieces split across `push` calls so the
//!   marker boundaries never leak into TTS output.
//!
//! ## Why this lives at the runtime layer (not the trait layer)
//!
//! These helpers describe **how a particular family of chat templates
//! is rendered into a flat prompt + parsed back out of the model's
//! reply**. They're a runtime-shaped concern, not part of the engine's
//! public `LlmProvider` contract. A backend that uses a different
//! template family (say, native Llama-3.1 special tokens, or a JSON-
//! mode-only API like OpenAI's responses) would NOT use these — it'd
//! have its own renderer + parser.
//!
//! Today every real backend voixtin ships (llama.cpp via Qwen3, the
//! upcoming MLX runtime via the same Qwen-family weights re-quantised
//! to MLX format) is in this family, so the sharing is a pure win.

pub mod kv;
pub mod prompt;
pub mod tool_call_parser;

pub use kv::longest_common_prefix;
pub use prompt::{
    fallback_prompt, flatten_messages, render_assistant_with_tool_calls, render_tools_section,
    role_str,
};
pub use tool_call_parser::{ParsedEvent, ToolCallParser};
