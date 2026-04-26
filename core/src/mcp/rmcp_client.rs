//! Concrete `McpClient` built on rmcp 1.x's stdio transport.
//!
//! Spawns an MCP server subprocess (`npx @modelcontextprotocol/server-
//! filesystem /path`, for example), drives the `initialize` handshake
//! via rmcp's `.serve()`, caches the initial `tools/list`, and routes
//! `call_tool` through rmcp's typed client API.
//!
//! This is the only spot in voixtin that touches rmcp directly — the
//! rest of the MCP module talks to this client through the
//! [`super::client::McpClient`] trait.

use std::sync::{Arc, RwLock};

use async_trait::async_trait;
use rmcp::{
    model::CallToolRequestParams,
    service::{RoleClient, RunningService, ServiceExt},
    transport::{ConfigureCommandExt, TokioChildProcess},
};
use tokio::process::Command;
use tokio::sync::Mutex as TokioMutex;

use super::client::{McpClient, McpToolDef, ToolAnnotations, ToolCallOutput};
use super::config::{McpServerConfig, McpStdioTransport, McpTransportConfig};
use super::error::McpError;

/// Production MCP client backed by rmcp 1.x. One per configured
/// [`McpServerConfig`]. Owns its subprocess — dropping the client
/// shuts the subprocess down.
pub struct RmcpClient {
    label: String,
    /// rmcp's running service. Wrapped in a Mutex because the rmcp
    /// client surface isn't `Sync` and we need to call it from the
    /// dispatcher on any async task.
    service: TokioMutex<Option<RunningService<RoleClient, ()>>>,
    /// Cached tool snapshot (post-whitelist filter). Refreshed via
    /// `refresh_tools`.
    tools: RwLock<Vec<McpToolDef>>,
    /// Whitelist of server-local tool names that the client will
    /// surface. Empty = expose everything. Applied both at connect
    /// time and on every `refresh_tools`; also enforced at
    /// `call_tool` time as a defence-in-depth check against a server
    /// offering a tool post-init that wasn't in the original list.
    enabled_tools: Vec<String>,
}

impl RmcpClient {
    /// Connect to an MCP server per `config`. Runs the `initialize`
    /// handshake and caches the initial tool list. Returns an error
    /// only if the subprocess fails to spawn or the handshake fails —
    /// a successful return means the server is ready for tool calls.
    pub async fn connect(config: &McpServerConfig) -> Result<Arc<Self>, McpError> {
        let stdio = match &config.transport {
            McpTransportConfig::Stdio(s) => s,
        };
        let service = Self::spawn_and_serve(stdio).await?;
        let all_tools = list_tools(&service).await?;
        let initial_tools = apply_whitelist(all_tools, &config.enabled_tools);

        let client = Arc::new(Self {
            label: config.label.clone(),
            service: TokioMutex::new(Some(service)),
            tools: RwLock::new(initial_tools),
            enabled_tools: config.enabled_tools.clone(),
        });
        tracing::info!(
            server = %client.label,
            tool_count = client.tools.read().expect("tools RwLock poisoned").len(),
            whitelist_size = client.enabled_tools.len(),
            "rmcp: server connected"
        );
        Ok(client)
    }

    async fn spawn_and_serve(
        stdio: &McpStdioTransport,
    ) -> Result<RunningService<RoleClient, ()>, McpError> {
        let command = Command::new(&stdio.command);
        let command = command.configure(|cmd| {
            for arg in &stdio.args {
                cmd.arg(arg);
            }
            for (k, v) in &stdio.env {
                cmd.env(k, v);
            }
            if let Some(dir) = &stdio.working_dir {
                cmd.current_dir(dir);
            }
            // Stderr handling — the rmcp default is `Stdio::inherit()`
            // which works for CLI / debug runs (terminal present)
            // but is broken on a Windows release GUI build because
            // the host process has no console attached. Inherited
            // writes to fd 2 fail silently; some servers crash on
            // such errors. Send to /dev/null on the broken
            // configuration to avoid the issue. Other targets keep
            // inherit so devs see server diagnostics in their
            // terminal.
            #[cfg(all(target_os = "windows", not(debug_assertions)))]
            {
                cmd.stderr(std::process::Stdio::null());
            }

            // Kill the spawned process when the `Child` handle is
            // dropped. Important for the connect-timeout path:
            // when our caller drops the connect future after, say,
            // 30 s of no-response, this ensures the immediate
            // subprocess (e.g. `npx.cmd`) is terminated rather
            // than leaking forever.
            //
            // **Known limitation on Windows**: descendants of the
            // killed process are NOT killed automatically. If
            // `npx.cmd` has already spawned `node.exe`, the latter
            // becomes an orphan. A proper fix wraps the spawn in a
            // `JobObject` (via `process_wrap`) so the whole tree
            // dies as a unit; rmcp 1.5's `TokioChildProcess::new`
            // doesn't expose that hook today. Tracked in the
            // roadmap as `feat/mcp-job-object` — for the dev
            // preview, the partial mitigation is acceptable
            // because the only orphan path is "MCP server hangs
            // during handshake" (rare) and orphans clear on
            // logout.
            cmd.kill_on_drop(true);

            // On Windows, suppress the flash of a console window
            // when the spawned subprocess is a CLI tool (npx.cmd,
            // python.exe, etc.). Without this flag every MCP
            // server pops a black cmd.exe window on top of the app
            // — disruptive on a desktop GUI install. The flag is
            // CREATE_NO_WINDOW = 0x08000000 (winapi
            // PROCESS_CREATION_FLAGS). `creation_flags` is an
            // inherent method on `tokio::process::Command` on
            // Windows targets — no `CommandExt` trait import
            // required.
            #[cfg(target_os = "windows")]
            {
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }
        });

        let transport = TokioChildProcess::new(command)
            .map_err(|e| McpError::Transport(format!("spawn {:?}: {e}", stdio.command)))?;

        ()
            .serve(transport)
            .await
            .map_err(|e| McpError::Transport(format!("rmcp handshake: {e}")))
    }
}

/// Pull the server's tool list and translate to our `McpToolDef`
/// shape. Separated out so `connect` and `refresh_tools` share it.
async fn list_tools(
    service: &RunningService<RoleClient, ()>,
) -> Result<Vec<McpToolDef>, McpError> {
    let tools = service
        .list_all_tools()
        .await
        .map_err(|e| McpError::Other(format!("list_tools: {e}")))?;

    Ok(tools
        .into_iter()
        .map(|t| {
            let parameters_schema = serde_json::to_string(&t.input_schema)
                .unwrap_or_else(|_| "{}".to_string());
            // Annotations: rmcp's Tool struct exposes them via
            // `annotations` (Option<ToolAnnotations>). Translate the
            // bool hints — missing fields default to false which is
            // correct (server didn't make a claim).
            let ann = t.annotations.as_ref();
            let annotations = ToolAnnotations {
                destructive: ann.and_then(|a| a.destructive_hint).unwrap_or(false),
                read_only: ann.and_then(|a| a.read_only_hint).unwrap_or(false),
                idempotent: ann.and_then(|a| a.idempotent_hint).unwrap_or(false),
                open_world: ann.and_then(|a| a.open_world_hint).unwrap_or(false),
            };
            McpToolDef {
                name: t.name.to_string(),
                description: t
                    .description
                    .as_ref()
                    .map(|d| d.to_string())
                    .unwrap_or_default(),
                parameters_schema,
                annotations,
            }
        })
        .collect())
}

#[async_trait]
impl McpClient for RmcpClient {
    fn label(&self) -> &str {
        &self.label
    }

    fn tools(&self) -> Vec<McpToolDef> {
        self.tools
            .read()
            .expect("tools RwLock poisoned")
            .clone()
    }

    async fn refresh_tools(&self) -> Result<Vec<McpToolDef>, McpError> {
        let guard = self.service.lock().await;
        let service = guard
            .as_ref()
            .ok_or_else(|| McpError::Transport("service already shut down".into()))?;
        let fresh_all = list_tools(service).await?;
        drop(guard);
        let fresh = apply_whitelist(fresh_all, &self.enabled_tools);
        *self.tools.write().expect("tools RwLock poisoned") = fresh.clone();
        tracing::info!(
            server = %self.label,
            tool_count = fresh.len(),
            "rmcp: tool list refreshed"
        );
        Ok(fresh)
    }

    async fn call_tool(
        &self,
        name: &str,
        arguments_json: &str,
    ) -> Result<ToolCallOutput, McpError> {
        // Defence-in-depth: if the server grew a tool we didn't
        // whitelist, the registry should already have filtered it out
        // of `tool_defs()` — so the LLM shouldn't know about it. But
        // a drifting model or an exposed-name prefix mismatch could
        // conceivably reach here with an unlisted name.
        if !self.enabled_tools.is_empty()
            && !self.enabled_tools.iter().any(|n| n == name)
        {
            return Err(McpError::ToolNotFound {
                name: format!("{} (not in enabled_tools whitelist)", name),
            });
        }

        let guard = self.service.lock().await;
        let service = guard
            .as_ref()
            .ok_or_else(|| McpError::Transport("service already shut down".into()))?;

        // Parse the LLM's JSON into a serde_json::Map (what rmcp's
        // `with_arguments` wants).
        let parsed: serde_json::Value = serde_json::from_str(arguments_json)
            .map_err(|e| McpError::BadArguments(format!("JSON parse: {e}")))?;
        let args_map = match parsed {
            serde_json::Value::Object(m) => m,
            // Empty-args tool calls: allow `{}` implicitly by
            // accepting a null / missing arguments case too. Callers
            // that pass an array / string are malformed by the MCP
            // tool call spec.
            serde_json::Value::Null => serde_json::Map::new(),
            other => {
                return Err(McpError::BadArguments(format!(
                    "arguments must be a JSON object, got {}",
                    match other {
                        serde_json::Value::Bool(_) => "bool",
                        serde_json::Value::Number(_) => "number",
                        serde_json::Value::String(_) => "string",
                        serde_json::Value::Array(_) => "array",
                        _ => "unknown",
                    }
                )));
            }
        };

        let params = CallToolRequestParams::new(name.to_string()).with_arguments(args_map);

        let result = service
            .call_tool(params)
            .await
            .map_err(|e| McpError::Other(format!("call_tool {name}: {e}")))?;

        // Flatten content Vec<Content> → a single text string. Today
        // we surface Text content only; Image / Audio / Resource
        // content renders as a short marker so the model sees SOMETHING
        // rather than a silent drop.
        let text = flatten_content(&result.content);
        let is_error = result.is_error.unwrap_or(false);

        Ok(ToolCallOutput { text, is_error })
    }

    async fn shutdown(&self) {
        let mut guard = self.service.lock().await;
        if let Some(service) = guard.take() {
            if let Err(e) = service.cancel().await {
                tracing::warn!(
                    server = %self.label,
                    error = %e,
                    "rmcp: shutdown cancel failed"
                );
            }
        }
    }
}

/// Apply the `enabled_tools` whitelist. Empty list = pass-through;
/// non-empty list = keep only tools whose server-local name is in the
/// list. Preserves original ordering.
fn apply_whitelist(tools: Vec<McpToolDef>, whitelist: &[String]) -> Vec<McpToolDef> {
    if whitelist.is_empty() {
        return tools;
    }
    tools
        .into_iter()
        .filter(|t| whitelist.iter().any(|w| w == &t.name))
        .collect()
}

fn flatten_content(contents: &[rmcp::model::Content]) -> String {
    let mut out = String::new();
    for c in contents {
        use rmcp::model::RawContent;
        match &c.raw {
            RawContent::Text(t) => {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(&t.text);
            }
            RawContent::Image(_) => {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str("[image content — not rendered for TTS in M1]");
            }
            RawContent::Audio(_) => {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str("[audio content — not rendered for TTS in M1]");
            }
            RawContent::Resource(_) => {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str("[resource reference — not rendered for TTS in M1]");
            }
            RawContent::ResourceLink(link) => {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str("[resource link: ");
                out.push_str(&link.uri);
                out.push(']');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::client::ToolAnnotations;
    use super::*;

    fn tool(name: &str) -> McpToolDef {
        McpToolDef {
            name: name.to_string(),
            description: format!("{name} tool"),
            parameters_schema: "{}".to_string(),
            annotations: ToolAnnotations::default(),
        }
    }

    #[test]
    fn empty_whitelist_passes_everything_through() {
        let tools = vec![tool("a"), tool("b"), tool("c")];
        let out = apply_whitelist(tools, &[]);
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn non_empty_whitelist_filters_to_allowed_only() {
        let tools = vec![tool("read_file"), tool("write_file"), tool("delete_file")];
        let whitelist = vec!["read_file".to_string()];
        let out = apply_whitelist(tools, &whitelist);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].name, "read_file");
    }

    #[test]
    fn whitelist_preserves_original_order() {
        let tools = vec![tool("c"), tool("a"), tool("b")];
        let whitelist = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let out = apply_whitelist(tools, &whitelist);
        let names: Vec<&str> = out.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, vec!["c", "a", "b"], "whitelist filtering should NOT reorder");
    }

    #[test]
    fn whitelist_with_no_matches_returns_empty() {
        let tools = vec![tool("read_file"), tool("write_file")];
        let whitelist = vec!["nonexistent".to_string()];
        let out = apply_whitelist(tools, &whitelist);
        assert!(out.is_empty());
    }
}
