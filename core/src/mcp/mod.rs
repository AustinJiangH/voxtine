//! Model Context Protocol (MCP) client integration.
//!
//! Behind the `mcp` Cargo feature. When on, the engine connects
//! outwards to MCP servers and merges their tool definitions into the
//! `GenerationRequest.tools` field on every LLM call. When the LLM
//! emits an `LlmEvent::ToolCall`, the dispatcher routes it to the
//! owning server, awaits the result, and submits it back via the
//! existing pipeline tool-result bus — completing the same loop the
//! pipeline already runs for tool dispatch.
//!
//! The module is self-contained: nothing in `core::` outside this
//! tree references rmcp or any MCP type. Tool-call dispatch from the
//! pipeline goes through the [`McpToolDispatcher`] trait so unit
//! tests can swap in a mock without touching the real client.
//!
//! ## Public surface
//!
//! - [`McpClient`] — trait every concrete client implements (real
//!   `RmcpClient`, `MockMcpClient` in tests).
//! - [`McpServerConfig`] — what the user configures per server (label,
//!   transport, env vars, namespace policy).
//! - [`McpServerRegistry`] — owns N connected clients, exposes a
//!   merged tool list and a route-by-name lookup.
//! - [`McpToolDispatcher`] — given a `ToolCall`, dispatches to the
//!   right server and converts the result to a `Message::tool` body.
//! - [`McpEvent`] — pipeline-internal event the engine forwards to the
//!   broadcast `EngineEvent` stream so subscribers (UI, metrics) see
//!   server lifecycle + dispatch progression.
//!
//! ## Architecture in one paragraph
//!
//! `EngineBuilder::with_mcp_registry(registry)` plants a constructed
//! registry on the engine. `Pipeline` reads `registry.tool_defs()` at
//! turn launch and merges them into `GenerationRequest.tools`. When
//! `LlmEvent::ToolCall` arrives, the pipeline calls
//! `dispatcher.dispatch(call) -> Message::tool` (async), then submits
//! that message via the existing [`crate::engine::pipeline::direct::ToolResultBus`].
//! The dispatcher emits [`McpEvent`]s along the way for observability.
//!
//! See `2026-04-23 MCP Client Architecture.md` for the full design.

pub mod client;
pub mod config;
pub mod dispatcher;
pub mod error;
pub mod event;
pub mod registry;

// Concrete client built on rmcp's stdio transport. Lives behind its
// own module but not feature-gated further since the whole `mcp`
// crate-root is already behind `cfg(feature = "mcp")`.
pub mod rmcp_client;

pub use client::{McpClient, McpToolDef};
pub use config::{McpServerConfig, McpStdioTransport, McpTransportConfig};
pub use dispatcher::{DispatchOutcome, McpToolDispatcher};
pub use error::McpError;
pub use event::McpEvent;
pub use registry::{McpServerRegistry, McpServerRegistryBuilder, ToolOrigin};
