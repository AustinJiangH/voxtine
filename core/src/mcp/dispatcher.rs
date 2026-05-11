//! `McpToolDispatcher` — given an LLM `ToolCall`, routes it to the
//! owning server via the registry, awaits the result (with timeout),
//! and returns a `Message::tool` body the pipeline submits on the tool-
//! result bus.
//!
//! Emits [`McpEvent`]s on a broadcast-style channel so the engine can
//! forward them onto `EngineEvent`. Forward-fails non-fatal — a
//! dropped subscriber doesn't abort the call.

use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::mpsc;

use super::event::McpEvent;
use super::registry::McpServerRegistry;
use super::McpError;
use crate::inference::traits::{Message, ToolCall};

/// The outcome of dispatching a tool call.
pub struct DispatchOutcome {
    /// The `Message::tool` body to submit back to the pipeline. Always
    /// present — even on error we produce a message with
    /// `content: "error: ..."` so the LLM can self-correct.
    pub tool_message: Message,
    /// The inner outcome for metrics / logs.
    pub result: Result<DispatchSuccess, McpError>,
}

/// Normal-path metadata when dispatch succeeded.
#[derive(Debug, Clone)]
pub struct DispatchSuccess {
    pub server: String,
    pub tool: String,
    pub result_bytes: usize,
    pub duration: Duration,
}

/// Dispatcher: owns the registry handle + the event sender. Not a
/// trait — there's only one production implementation and tests can
/// swap the registry (not the dispatcher). Tests for the dispatcher
/// itself inject a mock `McpClient` into the registry.
pub struct McpToolDispatcher {
    registry: Arc<McpServerRegistry>,
    events: Option<mpsc::UnboundedSender<McpEvent>>,
    /// Default per-tool timeout when the server's `McpServerConfig`
    /// didn't specify one. 30 s matches the existing
    /// `EngineBuilder::with_tool_timeout`.
    default_timeout: Duration,
}

impl McpToolDispatcher {
    pub fn new(
        registry: Arc<McpServerRegistry>,
        events: Option<mpsc::UnboundedSender<McpEvent>>,
    ) -> Self {
        Self {
            registry,
            events,
            default_timeout: Duration::from_secs(30),
        }
    }

    pub fn with_default_timeout(mut self, timeout: Duration) -> Self {
        self.default_timeout = timeout;
        self
    }

    /// The merged tool-defs the LLM should see this turn. Thin pass-
    /// through; kept on the dispatcher so the pipeline only has to
    /// hold one handle.
    pub fn tool_defs(&self) -> &[crate::inference::traits::ToolDef] {
        self.registry.tool_defs()
    }

    /// True iff the registry has at least one tool exposed. The
    /// pipeline uses this to decide whether to surface a system-prompt
    /// addendum about tool availability (future work).
    pub fn has_tools(&self) -> bool {
        !self.registry.tool_defs().is_empty()
    }

    /// Dispatch a single tool call. Always returns a
    /// [`DispatchOutcome`] — error paths produce a `Message::tool`
    /// with an error body so the LLM's continuation can read it.
    pub async fn dispatch(&self, turn_id: u64, call: &ToolCall) -> DispatchOutcome {
        let started_at = Instant::now();

        // 1. Route by exposed tool name.
        let origin = match self.registry.lookup(&call.name) {
            Some(o) => o.clone(),
            None => {
                let err = McpError::ToolNotFound {
                    name: call.name.clone(),
                };
                self.emit(McpEvent::DispatchFailed {
                    turn_id,
                    call_id: call.call_id.clone(),
                    server: String::new(),
                    tool: call.name.clone(),
                    error: err.to_string(),
                    duration: started_at.elapsed(),
                    at: Instant::now(),
                });
                return DispatchOutcome {
                    tool_message: Message::tool(format!("error: {err}"), &call.call_id),
                    result: Err(err),
                };
            }
        };

        let client = match self.registry.client(&origin.server_label) {
            Some(c) => Arc::clone(c),
            None => {
                // Shouldn't happen — the registry always has a client
                // for every route. Defence-in-depth.
                let err = McpError::Other(format!(
                    "registry route {:?} referenced missing server {:?}",
                    call.name, origin.server_label
                ));
                self.emit(McpEvent::DispatchFailed {
                    turn_id,
                    call_id: call.call_id.clone(),
                    server: origin.server_label.clone(),
                    tool: call.name.clone(),
                    error: err.to_string(),
                    duration: started_at.elapsed(),
                    at: Instant::now(),
                });
                return DispatchOutcome {
                    tool_message: Message::tool(format!("error: {err}"), &call.call_id),
                    result: Err(err),
                };
            }
        };

        self.emit(McpEvent::DispatchStarted {
            turn_id,
            call_id: call.call_id.clone(),
            server: origin.server_label.clone(),
            tool: origin.local_name.clone(),
            at: Instant::now(),
        });

        // 2. Call the tool with a timeout.
        let call_fut = client.call_tool(&origin.local_name, &call.arguments);
        let result = match tokio::time::timeout(self.default_timeout, call_fut).await {
            Ok(Ok(output)) => {
                let content = if output.is_error {
                    format!("error: {}", output.text)
                } else {
                    output.text.clone()
                };
                let result_bytes = content.len();
                let duration = started_at.elapsed();
                let tool_message = Message::tool(content, &call.call_id);
                self.emit(McpEvent::DispatchCompleted {
                    turn_id,
                    call_id: call.call_id.clone(),
                    server: origin.server_label.clone(),
                    tool: origin.local_name.clone(),
                    result_bytes,
                    duration,
                    at: Instant::now(),
                });
                return DispatchOutcome {
                    tool_message,
                    result: Ok(DispatchSuccess {
                        server: origin.server_label,
                        tool: origin.local_name,
                        result_bytes,
                        duration,
                    }),
                };
            }
            Ok(Err(e)) => e,
            Err(_elapsed) => McpError::Timeout {
                tool: origin.local_name.clone(),
                after_ms: self.default_timeout.as_millis() as u64,
            },
        };

        // Error path.
        let err_msg = result.to_string();
        self.emit(McpEvent::DispatchFailed {
            turn_id,
            call_id: call.call_id.clone(),
            server: origin.server_label.clone(),
            tool: origin.local_name.clone(),
            error: err_msg.clone(),
            duration: started_at.elapsed(),
            at: Instant::now(),
        });
        DispatchOutcome {
            tool_message: Message::tool(format!("error: {err_msg}"), &call.call_id),
            result: Err(result),
        }
    }

    fn emit(&self, event: McpEvent) {
        if let Some(tx) = &self.events {
            let _ = tx.send(event);
        }
    }
}

// ---------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::super::client::{McpClient, McpToolDef, ToolAnnotations, ToolCallOutput};
    use super::super::registry::McpServerRegistry;
    use super::*;
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex as StdMutex;

    /// Client that records every call it receives + returns a canned
    /// response. For dispatcher tests.
    struct MockClient {
        label: String,
        tools: Vec<McpToolDef>,
        invocations: Arc<StdMutex<Vec<(String, String)>>>,
        response: ToolCallOutput,
        call_count: Arc<AtomicUsize>,
    }
    #[async_trait]
    impl McpClient for MockClient {
        fn label(&self) -> &str {
            &self.label
        }
        fn tools(&self) -> Vec<McpToolDef> {
            self.tools.clone()
        }
        async fn refresh_tools(&self) -> Result<Vec<McpToolDef>, McpError> {
            Ok(self.tools.clone())
        }
        async fn call_tool(
            &self,
            name: &str,
            arguments_json: &str,
        ) -> Result<ToolCallOutput, McpError> {
            self.call_count.fetch_add(1, Ordering::Relaxed);
            self.invocations
                .lock()
                .unwrap()
                .push((name.to_string(), arguments_json.to_string()));
            Ok(self.response.clone())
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

    fn build_dispatcher_with(
        clients: Vec<Arc<dyn McpClient>>,
    ) -> (McpToolDispatcher, mpsc::UnboundedReceiver<McpEvent>) {
        let mut builder = McpServerRegistry::builder();
        for c in clients {
            builder = builder.add_client(c);
        }
        let registry = Arc::new(builder.build());
        let (tx, rx) = mpsc::unbounded_channel();
        (McpToolDispatcher::new(registry, Some(tx)), rx)
    }

    #[tokio::test]
    async fn dispatches_to_the_owning_server() {
        let invocations: Arc<StdMutex<Vec<(String, String)>>> = Arc::new(StdMutex::new(Vec::new()));
        let call_count = Arc::new(AtomicUsize::new(0));
        let mock: Arc<dyn McpClient> = Arc::new(MockClient {
            label: "fs".into(),
            tools: vec![tool("read_file")],
            invocations: invocations.clone(),
            response: ToolCallOutput {
                text: "hello world".into(),
                is_error: false,
            },
            call_count: call_count.clone(),
        });
        let (dispatcher, _rx) = build_dispatcher_with(vec![mock]);

        let call = ToolCall {
            call_id: "call_0".into(),
            name: "read_file".into(),
            arguments: r#"{"path":"/tmp/x"}"#.into(),
        };
        let outcome = dispatcher.dispatch(1, &call).await;

        assert!(
            outcome.result.is_ok(),
            "expected success, got {:?}",
            outcome.result
        );
        assert_eq!(call_count.load(Ordering::Relaxed), 1);
        let invs = invocations.lock().unwrap();
        assert_eq!(invs[0].0, "read_file");
        assert_eq!(invs[0].1, r#"{"path":"/tmp/x"}"#);
        // Tool-message content should carry the server's text verbatim.
        assert_eq!(outcome.tool_message.content, "hello world");
        assert_eq!(outcome.tool_message.tool_call_id.as_deref(), Some("call_0"));
    }

    #[tokio::test]
    async fn unknown_tool_returns_error_message_not_panic() {
        let (dispatcher, mut rx) = build_dispatcher_with(vec![]);
        let call = ToolCall {
            call_id: "call_0".into(),
            name: "nonexistent".into(),
            arguments: "{}".into(),
        };
        let outcome = dispatcher.dispatch(1, &call).await;
        assert!(outcome.result.is_err());
        assert!(
            outcome.tool_message.content.starts_with("error:"),
            "content should carry error prefix so LLM can self-correct, got {:?}",
            outcome.tool_message.content
        );
        // Should have emitted a DispatchFailed event.
        let ev = rx.try_recv().expect("dispatch failed event");
        assert!(matches!(ev, McpEvent::DispatchFailed { .. }));
    }

    #[tokio::test]
    async fn is_error_output_renders_with_error_prefix() {
        let mock: Arc<dyn McpClient> = Arc::new(MockClient {
            label: "fs".into(),
            tools: vec![tool("read_file")],
            invocations: Arc::new(StdMutex::new(Vec::new())),
            response: ToolCallOutput {
                text: "file not found".into(),
                is_error: true,
            },
            call_count: Arc::new(AtomicUsize::new(0)),
        });
        let (dispatcher, _rx) = build_dispatcher_with(vec![mock]);
        let call = ToolCall {
            call_id: "call_0".into(),
            name: "read_file".into(),
            arguments: "{}".into(),
        };
        let outcome = dispatcher.dispatch(1, &call).await;
        assert!(
            outcome.result.is_ok(),
            "server-reported errors are still successful dispatches — the server spoke to us"
        );
        assert_eq!(outcome.tool_message.content, "error: file not found");
    }

    #[tokio::test]
    async fn dispatch_emits_started_and_completed_events() {
        let mock: Arc<dyn McpClient> = Arc::new(MockClient {
            label: "fs".into(),
            tools: vec![tool("read_file")],
            invocations: Arc::new(StdMutex::new(Vec::new())),
            response: ToolCallOutput {
                text: "ok".into(),
                is_error: false,
            },
            call_count: Arc::new(AtomicUsize::new(0)),
        });
        let (dispatcher, mut rx) = build_dispatcher_with(vec![mock]);
        let call = ToolCall {
            call_id: "call_0".into(),
            name: "read_file".into(),
            arguments: "{}".into(),
        };
        let _ = dispatcher.dispatch(7, &call).await;
        match rx.try_recv().unwrap() {
            McpEvent::DispatchStarted { turn_id, .. } => assert_eq!(turn_id, 7),
            other => panic!("expected DispatchStarted, got {other:?}"),
        }
        match rx.try_recv().unwrap() {
            McpEvent::DispatchCompleted { turn_id, .. } => assert_eq!(turn_id, 7),
            other => panic!("expected DispatchCompleted, got {other:?}"),
        }
    }

    /// Slow client: returns success only after waiting longer than
    /// the dispatcher timeout.
    struct SlowClient {
        delay: Duration,
    }
    #[async_trait]
    impl McpClient for SlowClient {
        fn label(&self) -> &str {
            "slow"
        }
        fn tools(&self) -> Vec<McpToolDef> {
            vec![tool("slow_tool")]
        }
        async fn refresh_tools(&self) -> Result<Vec<McpToolDef>, McpError> {
            Ok(self.tools())
        }
        async fn call_tool(
            &self,
            _name: &str,
            _arguments_json: &str,
        ) -> Result<ToolCallOutput, McpError> {
            tokio::time::sleep(self.delay).await;
            Ok(ToolCallOutput {
                text: "late".into(),
                is_error: false,
            })
        }
        async fn shutdown(&self) {}
    }

    #[tokio::test(flavor = "current_thread")]
    async fn timeout_surfaces_as_error_message() {
        // Delay must be longer than the dispatcher timeout we set
        // below (100 ms); 500 ms keeps the test fast while still
        // exercising the real timeout path rather than tokio's paused
        // clock (which would need the `test-util` feature).
        let slow = Arc::new(SlowClient {
            delay: Duration::from_millis(500),
        });
        let mut builder = McpServerRegistry::builder();
        builder = builder.add_client(slow as Arc<dyn McpClient>);
        let registry = Arc::new(builder.build());
        let (tx, mut rx) = mpsc::unbounded_channel();
        let dispatcher = McpToolDispatcher::new(registry, Some(tx))
            .with_default_timeout(Duration::from_millis(100));
        let call = ToolCall {
            call_id: "call_0".into(),
            name: "slow_tool".into(),
            arguments: "{}".into(),
        };
        let outcome = dispatcher.dispatch(1, &call).await;
        assert!(matches!(outcome.result, Err(McpError::Timeout { .. })));
        assert!(
            outcome
                .tool_message
                .content
                .starts_with("error: tool 'slow_tool' timed out"),
            "unexpected tool_message: {:?}",
            outcome.tool_message.content
        );
        // Started then Failed.
        assert!(matches!(
            rx.try_recv().unwrap(),
            McpEvent::DispatchStarted { .. }
        ));
        assert!(matches!(
            rx.try_recv().unwrap(),
            McpEvent::DispatchFailed { .. }
        ));
    }
}
