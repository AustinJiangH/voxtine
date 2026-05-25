//! MCP error types.

use std::fmt;

/// Errors surfaced by the MCP client / dispatcher layer. Always
/// presented to the LLM as a `Message::tool { content: "error: ..." }`
/// so the model can self-correct on the next continuation; never
/// propagated up as panics.
#[derive(Debug, Clone)]
pub enum McpError {
    /// The client failed to establish or maintain its connection to
    /// the server.
    Transport(String),
    /// The server returned an error response to a request.
    Server { code: i64, message: String },
    /// Attempted to call a tool the dispatcher doesn't know about.
    ToolNotFound { name: String },
    /// Tool dispatch exceeded its configured timeout.
    Timeout { tool: String, after_ms: u64 },
    /// Tool's `arguments` JSON could not be parsed or didn't match the
    /// declared schema. Currently surfaced verbatim — schema validation
    /// is delegated to the server, so the client trusts the rmcp error
    /// and forwards it up to the LLM as a tool-result message.
    BadArguments(String),
    /// Catch-all for everything that doesn't fit a more specific
    /// variant. Kept as a string so error sites don't have to invent a
    /// new variant for every novel failure mode the rmcp surface
    /// throws.
    Other(String),
}

impl fmt::Display for McpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            McpError::Transport(m) => write!(f, "transport error: {m}"),
            McpError::Server { code, message } => {
                write!(f, "server error {code}: {message}")
            }
            McpError::ToolNotFound { name } => write!(f, "tool '{name}' not found"),
            McpError::Timeout { tool, after_ms } => {
                write!(f, "tool '{tool}' timed out after {after_ms} ms")
            }
            McpError::BadArguments(m) => write!(f, "bad arguments: {m}"),
            McpError::Other(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for McpError {}
