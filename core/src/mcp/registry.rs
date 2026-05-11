//! `McpServerRegistry` — owns N connected clients, exposes a merged
//! tool list, and routes tool-name → owning client.
//!
//! Tool namespacing policy (per the architecture doc): flat by default;
//! if two or more servers expose the same tool name, all collisions on
//! that name get prefixed with `<server-label>.` for disambiguation.
//! Non-colliding tool names pass through unchanged.

use std::collections::HashMap;
use std::sync::Arc;

use super::client::{McpClient, McpToolDef};

/// Which server a tool lives on + the tool's original server-local
/// name. Used by the dispatcher to route calls.
#[derive(Debug, Clone)]
pub struct ToolOrigin {
    pub server_label: String,
    pub local_name: String,
    /// The exposed name (what the LLM sees). Equal to `local_name`
    /// when there's no collision; equal to `server_label.local_name`
    /// otherwise.
    pub exposed_name: String,
}

/// Immutable snapshot of connected MCP servers. Built via
/// [`McpServerRegistryBuilder`] — once built, the registry is shared
/// across the engine's tasks as `Arc<McpServerRegistry>` and doesn't
/// mutate. `tools/list_changed` handling (server adds/removes a tool
/// mid-conversation) is M2 work and will require swapping the Arc via
/// `ArcSwap` or equivalent; M1 snapshots once at `with_mcp_registry`
/// time.
pub struct McpServerRegistry {
    /// `label → client`. The registry owns its clients.
    clients: HashMap<String, Arc<dyn McpClient>>,
    /// `exposed_name → origin`. Rebuilt on every registry build.
    routes: HashMap<String, ToolOrigin>,
    /// Merged tool-defs in the shape the LLM sees. Exposed name is
    /// applied; local name is stored on the origin for dispatch.
    tool_defs: Vec<crate::inference::traits::ToolDef>,
}

impl McpServerRegistry {
    /// Start building a registry. Add clients via
    /// [`McpServerRegistryBuilder::add_client`], then call `build`.
    pub fn builder() -> McpServerRegistryBuilder {
        McpServerRegistryBuilder::default()
    }

    /// Tool definitions as the LLM sees them (with exposed names).
    /// The pipeline merges these into `GenerationRequest.tools` on
    /// every turn.
    pub fn tool_defs(&self) -> &[crate::inference::traits::ToolDef] {
        &self.tool_defs
    }

    /// Find the origin of a tool by its exposed name. Returns `None`
    /// when the name is unknown — the dispatcher surfaces this as
    /// `McpError::ToolNotFound`.
    pub fn lookup(&self, exposed_name: &str) -> Option<&ToolOrigin> {
        self.routes.get(exposed_name)
    }

    /// Fetch a client by server label. Used by the dispatcher once it
    /// has an `ToolOrigin`. Public for visibility from `mcp::dispatcher`
    /// in the same crate; not intended for external callers.
    pub fn client(&self, server_label: &str) -> Option<&Arc<dyn McpClient>> {
        self.clients.get(server_label)
    }

    /// Iterate all clients (for lifecycle events / shutdown).
    pub fn clients(&self) -> impl Iterator<Item = &Arc<dyn McpClient>> {
        self.clients.values()
    }

    /// Shutdown every client best-effort. Called on engine drop.
    pub async fn shutdown_all(&self) {
        for client in self.clients.values() {
            client.shutdown().await;
        }
    }
}

/// Builder for [`McpServerRegistry`]. Accumulates clients, then
/// resolves tool-name collisions and freezes the registry.
#[derive(Default)]
pub struct McpServerRegistryBuilder {
    clients: Vec<Arc<dyn McpClient>>,
}

impl McpServerRegistryBuilder {
    /// Add a connected client. The client's `tools()` snapshot is
    /// read at build time — call this after the client has finished
    /// its initial `tools/list`.
    pub fn add_client(mut self, client: Arc<dyn McpClient>) -> Self {
        self.clients.push(client);
        self
    }

    /// Freeze the registry. Resolves tool-name collisions per the
    /// namespacing policy.
    pub fn build(self) -> McpServerRegistry {
        // First pass: count how many servers expose each tool name.
        let mut name_counts: HashMap<String, usize> = HashMap::new();
        let mut client_tools: Vec<(String, Vec<McpToolDef>)> = Vec::new();
        for client in &self.clients {
            let tools = client.tools();
            for t in &tools {
                *name_counts.entry(t.name.clone()).or_insert(0) += 1;
            }
            client_tools.push((client.label().to_string(), tools));
        }

        // Second pass: build the routes + tool_defs with collision
        // resolution. A tool name exposed by exactly one server keeps
        // its flat name; a name exposed by multiple gets every instance
        // prefixed with `<server>.<tool>`.
        let mut routes: HashMap<String, ToolOrigin> = HashMap::new();
        let mut tool_defs: Vec<crate::inference::traits::ToolDef> = Vec::new();
        for (label, tools) in &client_tools {
            for t in tools {
                let collided = name_counts.get(&t.name).copied().unwrap_or(0) > 1;
                let exposed_name = if collided {
                    format!("{label}.{tool}", tool = t.name)
                } else {
                    t.name.clone()
                };
                // Cross-client collision on the EXPOSED name (possible
                // if one server has a tool literally named `fs.read`
                // and another server's label is `fs` with a `read`
                // tool). Skip the later one with a warning — the user
                // can rename the server's label to disambiguate.
                if routes.contains_key(&exposed_name) {
                    log::warn!(
                        "mcp registry: duplicate exposed tool name {exposed_name:?} from \
                         server {label:?}; skipping (rename the server label to disambiguate)"
                    );
                    continue;
                }
                routes.insert(
                    exposed_name.clone(),
                    ToolOrigin {
                        server_label: label.clone(),
                        local_name: t.name.clone(),
                        exposed_name: exposed_name.clone(),
                    },
                );
                tool_defs.push(crate::inference::traits::ToolDef {
                    name: exposed_name,
                    description: t.description.clone(),
                    parameters_schema: t.parameters_schema.clone(),
                });
            }
        }

        let clients = self
            .clients
            .into_iter()
            .map(|c| (c.label().to_string(), c))
            .collect();

        McpServerRegistry {
            clients,
            routes,
            tool_defs,
        }
    }
}

// ---------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::super::client::ToolAnnotations;
    use super::*;
    use async_trait::async_trait;

    struct FakeClient {
        label: String,
        tools: Vec<McpToolDef>,
    }
    #[async_trait]
    impl McpClient for FakeClient {
        fn label(&self) -> &str {
            &self.label
        }
        fn tools(&self) -> Vec<McpToolDef> {
            self.tools.clone()
        }
        async fn refresh_tools(&self) -> Result<Vec<McpToolDef>, super::super::McpError> {
            Ok(self.tools.clone())
        }
        async fn call_tool(
            &self,
            _name: &str,
            _arguments_json: &str,
        ) -> Result<super::super::client::ToolCallOutput, super::super::McpError> {
            unimplemented!("fake client not exercised for dispatch")
        }
        async fn shutdown(&self) {}
    }

    fn tool(name: &str) -> McpToolDef {
        McpToolDef {
            name: name.to_string(),
            description: format!("{name} tool"),
            parameters_schema: "{}".to_string(),
            annotations: ToolAnnotations::default(),
        }
    }

    fn client(label: &str, tool_names: &[&str]) -> Arc<dyn McpClient> {
        Arc::new(FakeClient {
            label: label.to_string(),
            tools: tool_names.iter().map(|n| tool(n)).collect(),
        })
    }

    #[test]
    fn no_collision_keeps_flat_names() {
        let reg = McpServerRegistry::builder()
            .add_client(client("fs", &["read_file", "write_file"]))
            .add_client(client("github", &["open_issue"]))
            .build();
        let names: Vec<&str> = reg.tool_defs().iter().map(|t| t.name.as_str()).collect();
        assert!(names.contains(&"read_file"));
        assert!(names.contains(&"write_file"));
        assert!(names.contains(&"open_issue"));
    }

    #[test]
    fn collision_prefixes_all_occurrences_with_server_label() {
        let reg = McpServerRegistry::builder()
            .add_client(client("local_fs", &["read_file"]))
            .add_client(client("remote_fs", &["read_file"]))
            .build();
        let names: Vec<&str> = reg.tool_defs().iter().map(|t| t.name.as_str()).collect();
        assert!(names.contains(&"local_fs.read_file"));
        assert!(names.contains(&"remote_fs.read_file"));
        assert!(
            !names.contains(&"read_file"),
            "collided name should be gone"
        );
    }

    #[test]
    fn lookup_resolves_exposed_name_to_origin() {
        let reg = McpServerRegistry::builder()
            .add_client(client("fs", &["read_file"]))
            .build();
        let origin = reg.lookup("read_file").expect("known tool");
        assert_eq!(origin.server_label, "fs");
        assert_eq!(origin.local_name, "read_file");
        assert_eq!(origin.exposed_name, "read_file");
    }

    #[test]
    fn lookup_resolves_prefixed_name_back_to_local() {
        let reg = McpServerRegistry::builder()
            .add_client(client("a", &["read_file"]))
            .add_client(client("b", &["read_file"]))
            .build();
        let origin = reg.lookup("a.read_file").expect("prefixed tool");
        assert_eq!(origin.server_label, "a");
        assert_eq!(
            origin.local_name, "read_file",
            "dispatch must use the server-local name, not the prefixed exposed name"
        );
    }

    #[test]
    fn unknown_tool_returns_none() {
        let reg = McpServerRegistry::builder()
            .add_client(client("fs", &["read_file"]))
            .build();
        assert!(reg.lookup("nonexistent").is_none());
    }

    #[test]
    fn empty_registry_is_empty() {
        let reg = McpServerRegistry::builder().build();
        assert!(reg.tool_defs().is_empty());
        assert!(reg.lookup("anything").is_none());
    }
}
