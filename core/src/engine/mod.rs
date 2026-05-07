//! Engine module — owns both the Direct-mode and Agent-mode engines
//! plus their corresponding pipelines, with the shared scaffolding
//! both engines spawn.
//!
//! ## Two engine kinds
//!
//! - [`direct`] — LLM-driven response path. The engine owns the
//!   `LlmProvider`, runs pipeline-level speculation, and dispatches
//!   tool calls itself (via the optional MCP registry).
//! - [`agent`] — Brain-driven response path. The caller supplies a
//!   `Brain` that owns its own conversation memory, tool dispatch,
//!   and output cadence.
//!
//! The only legitimate architectural difference between the two is
//! who owns the LLM. Everything else — TTS pipeline, event routing,
//! greeting / filler / thinking-sound — is shared.
//!
//! ## Shared scaffolding
//!
//! - [`handler`] — `AgentHandler` trait + `NoOpHandler` impl. Both
//!   engines drive the same handler from the same event router.
//! - [`synth_worker`] — pipelined TTS synth + playback split. Two-task
//!   model: synth produces frames into a per-sentence channel,
//!   playback drains. `spawn_blocking` for the synth call so the
//!   async runtime doesn't block on CPU-heavy TTS.
//! - [`event_router`] — the `PipelineEvent` → `AgentHandler` +
//!   `EngineEvent` broadcast loop. Same `try_send` backpressure
//!   semantics on the synth queue for both engines.
//! - [`voice_ux`] — `greeting` (boot-time prerender + runtime
//!   cache lookup), `filler` (orchestrator that fills awkward silence
//!   between SpeechEnded and TtsChunkReady), `thinking_sound` (soft
//!   ambient loop until the first TTS frame lands).
//!
//! Adding new behaviour that should appear in BOTH engines: drop a
//! file in the relevant shared module, both engine builders pick it up
//! at build time. Don't re-implement in `direct.rs` and `agent.rs`
//! separately — that's the divergence pattern Phases A–D unwound.

pub mod agent;
pub mod cue_parser;
pub mod direct;
pub(crate) mod event_router;
pub(crate) mod handler;
pub mod pipeline;
pub(crate) mod synth_worker;
pub mod text_processor;
pub(crate) mod voice_ux;

// Re-export the shared engine surface at the module root so
// `crate::engine::AgentHandler`, `crate::engine::EngineBuilder` etc.
// continue to resolve for external callers without churn.
pub use direct::{EngineBuilder, RunningEngine, RunningEngineCore};
pub use handler::{AgentHandler, NoOpHandler};
pub use text_processor::{ProcessorCtx, SynthTextProcessor};
