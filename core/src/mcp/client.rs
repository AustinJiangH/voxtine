//! `McpClient` trait + tool-definition shape.
//!
//! Backends implement this trait; the rest of the MCP module talks
//! exclusively through it. Today there's `RmcpClient` (the real one,
//! built on rmcp 1.x) and `MockMcpClient` for tests.

use super::error::McpError;
use async_trait::async_trait;

/// What the client reports about a single tool the server exposes.
/// Independent of any specific backend (rmcp, custom HTTP, whatever).
/// Not the same as `crate::inference::traits::ToolDef` — that's the LLM
/// trait's wire shape; this is the MCP layer's view, with the source
/// server's namespace identity baked in.
#[derive(Debug, Clone)]
pub struct McpToolDef {
    /// Server-local tool name as the MCP server reports it. May
    /// collide with names from other servers; the registry resolves
    /// collisions by prefixing with the server's namespace.
    pub name: String,
    /// Human-readable description the LLM sees. May include the
    /// latency-tier hint per the architecture doc (e.g.
    /// "[slow tool] fetch a URL"); the registry doesn't add the hint
    /// itself, the server's own description does.
    pub description: String,
    /// JSON Schema for the tool's parameters, serialised as a string.
    /// The MCP client doesn't parse it — backends that want validation
    /// do their own.
    pub parameters_schema: String,
    /// Tool annotations from the MCP spec's annotation surface
    /// (`destructiveHint`, `readOnlyHint`, `idempotentHint`,
    /// `openWorldHint`). Empty when the server doesn't ship them or
    /// the client backend doesn't surface them.
    pub annotations: ToolAnnotations,
}

/// Tool-call annotations used by the voice UX layer to decide
/// confirmation requirements. Destructive / write-side tools require
/// a verbal "yes" from the user before dispatch when the trust policy
/// is strict; read-only tools fire automatically.
#[derive(Debug, Clone, Default)]
pub struct ToolAnnotations {
    /// True if the server claims the tool may have destructive
    /// side-effects (delete, drop, send, etc.). Voice confirmation is
    /// required when the user-supplied trust policy says so.
    pub destructive: bool,
    /// True if the server claims the tool only reads — no side
    /// effects. Confirmation can be skipped under permissive policies.
    pub read_only: bool,
    /// True if calling the tool with the same arguments twice is
    /// safe (no extra side-effects on the second call).
    pub idempotent: bool,
    /// True if the tool reaches outside the server's local sandbox
    /// (network, foreign filesystem, etc.).
    pub open_world: bool,
}

/// Output of a single `call_tool` invocation. The dispatcher maps
/// this onto a `Message::tool { content }` body.
#[derive(Debug, Clone)]
pub struct ToolCallOutput {
    /// Server's textual response. Multi-content responses are
    /// concatenated; image/audio content surfaces as a placeholder
    /// today (we don't pipe non-text into the conversation yet).
    pub text: String,
    /// True if the server marked the response as an error. The
    /// dispatcher renders these as `error: ...` so the LLM can
    /// self-correct.
    pub is_error: bool,
}

/// What every concrete MCP client must do. Async because every
/// useful backend is async (subprocess I/O, HTTP, etc.); not
/// `?Send` because the registry holds clients across `.await`
/// boundaries on the engine task.
#[async_trait]
pub trait McpClient: Send + Sync {
    /// Stable label for this server (the `label` field from
    /// `McpServerConfig`). Used in logs and `EngineEvent::Mcp*`
    /// events — never changes for the lifetime of the client.
    fn label(&self) -> &str;

    /// Tools this server currently exposes. Cached snapshot — the
    /// registry calls `refresh_tools` to re-pull when the server
    /// emits `notifications/tools/list_changed`.
    fn tools(&self) -> Vec<McpToolDef>;

    /// Re-fetch the tool list from the server. Replaces the cached
    /// snapshot. Returns the new list. Called by the registry on its
    /// own schedule — clients should not auto-refresh.
    async fn refresh_tools(&self) -> Result<Vec<McpToolDef>, McpError>;

    /// Invoke a tool by its server-local name. `arguments_json` is the
    /// raw JSON string the LLM emitted (already validated as parseable
    /// by the tool-call parser; not validated against the tool's
    /// schema — the server does that).
    async fn call_tool(&self, name: &str, arguments_json: &str)
        -> Result<ToolCallOutput, McpError>;

    /// Best-effort graceful shutdown. Called when the engine is
    /// dropped. Implementations should be idempotent and never panic.
    async fn shutdown(&self);
}
