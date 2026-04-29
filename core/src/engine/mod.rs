//! Engine module — owns both the Direct-mode and Agent-mode engines
//! plus their corresponding pipelines.
//!
//! Two parallel engine implementations live here:
//!
//! - [`direct`] — LLM-driven response path. The engine owns the
//!   `LlmProvider`, runs pipeline-level speculation, and dispatches
//!   tool calls itself (via the optional MCP registry).
//! - [`agent`] — Brain-driven response path. The caller supplies a
//!   `Brain` that owns its own conversation memory, tool dispatch,
//!   and output cadence.
//!
//! The two share the audio I/O, event broadcast, TTS worker, and
//! `AgentHandler` dispatch machinery — only the response-generation
//! half differs. They are NOT yet unified into shared types; that
//! semantic dedup is tracked as follow-up work.

pub mod agent;
pub mod direct;
pub(crate) mod event_router;
pub mod pipeline;
pub(crate) mod synth_worker;
pub(crate) mod voice_ux;

// Direct-mode is the canonical "engine" surface — re-export its public
// API at the module root so existing `crate::engine::EngineBuilder`
// import paths keep resolving without churn.
pub use direct::{AgentHandler, EngineBuilder, NoOpHandler, RunningEngine, RunningEngineCore};
