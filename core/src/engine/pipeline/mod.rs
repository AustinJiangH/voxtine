//! Pipeline module — Direct-mode and Agent-mode response pipelines.
//!
//! Mirrors the `engine` split:
//!
//! - [`direct`] — drives an `LlmProvider`, owns pipeline-level
//!   speculation and the engine-side tool-call dispatch loop.
//! - [`agent`] — drives a caller-supplied `Brain`; the Brain owns
//!   its own memory and tool dispatch.
//!
//! Types are NOT yet shared between the two — the Direct-mode
//! `PipelineEvent` / `TurnMetrics` are also re-used by Agent-mode
//! today, but the pipelines themselves remain distinct.

pub mod agent;
pub mod direct;
pub(crate) mod transcription;
