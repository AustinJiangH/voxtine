//! MCP settings — list of servers the engine connects to on boot.
//!
//! Kept deliberately minimal in M1: plain data, no `serde` derives yet
//! (those land with `feat/settings-persistence`), no auto-connect from
//! `Settings::to_engine_config()` (M1 demos call
//! [`McpSettings::build_registry`] explicitly from async context).
//! M2 adds the translator integration + serde so a config.toml can
//! declare MCP servers alongside audio/vad/stt/tts/llm.

#[cfg(feature = "mcp")]
use crate::mcp::{McpServerConfig, McpServerRegistry, McpStdioTransport, McpTransportConfig};
#[cfg(feature = "mcp")]
use std::sync::Arc;

/// User-facing MCP configuration. One entry per server.
///
/// Default is an empty list — MCP off, no tool dispatch. The engine
/// works as a pure chatbot without any MCP servers wired.
#[derive(Debug, Clone, Default)]
pub struct McpSettings {
    pub servers: Vec<McpServerSettings>,
}

/// One MCP server the engine should connect to. Mirrors the Claude
/// Desktop config shape (label, transport, env) so users can bring
/// their existing configs.
#[derive(Debug, Clone)]
pub struct McpServerSettings {
    /// Stable label (`filesystem`, `github`, ...). Used for logs,
    /// events, and namespace prefixing on tool-name collisions.
    pub label: String,
    /// Transport kind. M1: stdio only.
    pub transport: McpTransportKind,
    /// Optional list of server-local tool names to expose; empty =
    /// expose everything the server reports.
    pub enabled_tools: Vec<String>,
    /// Per-tool-call timeout. Default 30 s. Dispatcher uses this to
    /// surface `McpError::Timeout` when a server stalls.
    pub timeout_secs: u64,
}

/// Transport-specific config. The split (kind vs config) is what
/// enables serde-friendly shapes in M2 — each variant is a simple
/// struct serialisable as a JSON object tagged by the variant name.
#[derive(Debug, Clone)]
pub enum McpTransportKind {
    /// Subprocess speaking JSON-RPC over stdin/stdout.
    Stdio {
        command: String,
        args: Vec<String>,
        env: std::collections::HashMap<String, String>,
        working_dir: Option<std::path::PathBuf>,
    },
}

impl McpServerSettings {
    /// Convenience: build a stdio server settings block.
    pub fn stdio(label: impl Into<String>, command: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            transport: McpTransportKind::Stdio {
                command: command.into(),
                args: Vec::new(),
                env: std::collections::HashMap::new(),
                working_dir: None,
            },
            enabled_tools: Vec::new(),
            timeout_secs: 30,
        }
    }

    /// Builder-style: append arguments to the stdio command. The
    /// `match` will grow match arms when non-stdio transports land in
    /// M3; until then it's a tautological if-let on the only variant.
    #[allow(irrefutable_let_patterns)]
    pub fn with_args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        if let McpTransportKind::Stdio { args: a, .. } = &mut self.transport {
            a.extend(args.into_iter().map(|s| s.into()));
        }
        self
    }

    /// Builder-style: restrict to a specific set of tool names.
    pub fn with_enabled_tools<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.enabled_tools = names.into_iter().map(|s| s.into()).collect();
        self
    }

    /// Builder-style: override the default per-call timeout.
    pub fn with_timeout_secs(mut self, secs: u64) -> Self {
        self.timeout_secs = secs;
        self
    }
}

#[cfg(feature = "mcp")]
impl McpServerSettings {
    /// Translate into the `mcp::McpServerConfig` shape the client
    /// constructor consumes.
    pub(crate) fn to_config(&self) -> McpServerConfig {
        let transport = match &self.transport {
            McpTransportKind::Stdio {
                command,
                args,
                env,
                working_dir,
            } => McpTransportConfig::Stdio(McpStdioTransport {
                command: command.clone(),
                args: args.clone(),
                env: env.clone(),
                working_dir: working_dir.clone(),
            }),
        };
        McpServerConfig {
            label: self.label.clone(),
            transport,
            enabled_tools: self.enabled_tools.clone(),
            default_tool_timeout: std::time::Duration::from_secs(self.timeout_secs),
        }
    }
}

#[cfg(feature = "mcp")]
impl McpSettings {
    /// Connect every configured server and build an
    /// [`crate::mcp::McpServerRegistry`]. Returns `None` when the
    /// settings list is empty (caller skips passing a registry to the
    /// builder, engine runs without MCP). Returns `Err` when any
    /// server fails to connect.
    ///
    /// M1: sequential connects. M2 can parallelise if engine-boot time
    /// becomes noticeable with many servers.
    pub async fn build_registry(
        &self,
    ) -> Result<Option<Arc<McpServerRegistry>>, crate::mcp::McpError> {
        if self.servers.is_empty() {
            return Ok(None);
        }
        let mut builder = McpServerRegistry::builder();
        for s in &self.servers {
            let cfg = s.to_config();
            let client = crate::mcp::rmcp_client::RmcpClient::connect(&cfg).await?;
            builder = builder.add_client(client);
        }
        Ok(Some(Arc::new(builder.build())))
    }
}
