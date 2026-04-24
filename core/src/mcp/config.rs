//! User-facing configuration for an MCP server.
//!
//! `McpServerConfig` is what the embedding application constructs and
//! hands to `McpServerRegistryBuilder`. Mirrors the Claude Desktop
//! config shape (label, transport, env vars) so users can paste their
//! existing configs in.

use std::collections::HashMap;
use std::time::Duration;

/// One MCP server configuration.
#[derive(Debug, Clone)]
pub struct McpServerConfig {
    /// Stable label for this server — used in logs, in `EngineEvent`
    /// payloads, and as the namespace prefix on tool names if a
    /// collision forces qualified addressing. Should be a short
    /// `kebab-case` identifier (`filesystem`, `github-readonly`).
    pub label: String,
    /// How the client connects to the server. M1 ships stdio only;
    /// `StreamableHttp` lands in M3.
    pub transport: McpTransportConfig,
    /// Optional list of tool names to expose. Empty = expose
    /// everything the server reports. Names match the server-local
    /// tool name (before any namespace prefix).
    pub enabled_tools: Vec<String>,
    /// Maximum time for a single tool call before the dispatcher
    /// surfaces a `McpError::Timeout`.
    pub default_tool_timeout: Duration,
}

impl McpServerConfig {
    /// Convenience: a stdio server with the given label + command.
    pub fn stdio(label: impl Into<String>, command: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            transport: McpTransportConfig::Stdio(McpStdioTransport {
                command: command.into(),
                args: Vec::new(),
                env: HashMap::new(),
                working_dir: None,
            }),
            enabled_tools: Vec::new(),
            default_tool_timeout: Duration::from_secs(30),
        }
    }
}

/// Transport-specific configuration. M1: only Stdio. M3: HTTP.
#[derive(Debug, Clone)]
pub enum McpTransportConfig {
    /// Subprocess-launched server speaking JSON-RPC over stdin/stdout.
    Stdio(McpStdioTransport),
}

/// Stdio transport details. The client spawns `command args...` with
/// the given environment + working directory and connects to its
/// stdin/stdout.
#[derive(Debug, Clone)]
pub struct McpStdioTransport {
    /// Executable to run. Resolved against `PATH` if not absolute.
    /// Common values: `npx`, `python`, `node`, an absolute path to a
    /// compiled MCP server.
    pub command: String,
    /// Arguments passed to the subprocess.
    pub args: Vec<String>,
    /// Extra environment variables. Merged into the parent process's
    /// env — does NOT replace it.
    pub env: HashMap<String, String>,
    /// Working directory for the subprocess. `None` inherits the
    /// parent's CWD.
    pub working_dir: Option<std::path::PathBuf>,
}

impl McpStdioTransport {
    /// Builder-style helper: append arguments.
    pub fn with_args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.args.extend(args.into_iter().map(|a| a.into()));
        self
    }

    /// Builder-style helper: set one env var.
    pub fn with_env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(key.into(), value.into());
        self
    }

    /// Builder-style helper: set the working directory.
    pub fn with_working_dir(mut self, dir: impl Into<std::path::PathBuf>) -> Self {
        self.working_dir = Some(dir.into());
        self
    }
}
