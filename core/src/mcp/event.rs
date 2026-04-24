//! Pipeline-internal MCP events. Forwarded by the engine onto the
//! `EngineEvent` broadcast surface so external subscribers (UI,
//! metrics, logs) see MCP server lifecycle and dispatch progression.
//!
//! Voice agents care about latency and confirmation flow, so this
//! event set leans on the dispatch path. Server connection lifecycle
//! events fire less frequently (one per server per day, typically)
//! but matter for the UI's "connected" indicator.

use std::time::{Duration, Instant};

/// MCP-side events the engine surfaces. Engine maps these onto
/// concrete `EngineEvent` variants (see `event.rs::EngineEvent`).
#[derive(Debug, Clone)]
pub enum McpEvent {
    /// A configured server finished its handshake and is ready.
    /// `tool_count` is the count after the initial `tools/list`.
    ServerConnected {
        server: String,
        tool_count: usize,
        at: Instant,
    },
    /// A server's connection went away. `reason` is the best-available
    /// description (transport error, server crashed, voluntary
    /// shutdown). The dispatcher will start surfacing
    /// `McpError::Transport` for this server's tools until reconnect
    /// (M2 work — M1 doesn't reconnect).
    ServerDisconnected {
        server: String,
        reason: String,
        at: Instant,
    },
    /// Server announced its tool list changed (via
    /// `notifications/tools/list_changed`); the registry has refreshed
    /// the cached snapshot. `tool_count` is the new count.
    ToolsChanged {
        server: String,
        tool_count: usize,
        at: Instant,
    },
    /// Dispatcher started a tool call.
    DispatchStarted {
        turn_id: u64,
        call_id: String,
        server: String,
        tool: String,
        at: Instant,
    },
    /// Tool call completed successfully.
    DispatchCompleted {
        turn_id: u64,
        call_id: String,
        server: String,
        tool: String,
        result_bytes: usize,
        duration: Duration,
        at: Instant,
    },
    /// Tool call failed (transport error, server error response,
    /// timeout, schema mismatch, tool-not-found, etc.).
    DispatchFailed {
        turn_id: u64,
        call_id: String,
        /// Empty when the failure is "tool not found" (no server
        /// owned the call).
        server: String,
        tool: String,
        error: String,
        duration: Duration,
        at: Instant,
    },
}
