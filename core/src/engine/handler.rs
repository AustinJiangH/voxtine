//! `AgentHandler` trait + `NoOpHandler` impl.
//!
//! Lives in its own module so both `direct` and `agent` engines can
//! import it without cross-pollution. Pre-Phase-B (engine unification)
//! both engines imported `AgentHandler` from `engine::direct` even though
//! it was a shared concern — moved here for symmetry.
//!
//! Re-exported at `engine::AgentHandler` / `engine::NoOpHandler` so
//! external callers don't see the move.

use crate::engine::pipeline::direct::TurnMetrics;

/// Observational hooks fired as the pipeline processes a conversation.
/// Tool dispatch is NOT a handler hook — it's handled exclusively by
/// the MCP dispatcher (when the `mcp` feature is on and a registry is
/// configured). App-internal tools that aren't MCP-shaped can be
/// surfaced as an in-process MCP server adapter rather than a separate
/// handler entry point.
pub trait AgentHandler: Send + 'static {
    fn on_speech_started(&mut self) {}
    fn on_speech_ended(&mut self) {}
    fn on_partial_transcript(&mut self, _text: &str) {}
    fn on_final_transcript(&mut self, _text: &str) {}
    fn on_token(&mut self, _text: &str) {}
    fn on_sentence(&mut self, _text: &str) {}
    fn on_turn_metrics(&mut self, _metrics: &TurnMetrics) {}
}

/// Default no-op handler for callers that just want the engine to run
/// without observing any events.
pub struct NoOpHandler;
impl AgentHandler for NoOpHandler {}
