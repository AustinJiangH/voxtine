//! Prompt building for Hermes/Qwen-style chat templates.
//!
//! Every real LLM runtime voixtin ships today (llama.cpp via Qwen3,
//! the upcoming MLX runtime via the same Qwen-family weights) renders
//! its prompt by:
//!
//! 1. Flattening [`GenerationRequest`] into an ordered
//!    `(role, content)` list, with the optional system prompt at the
//!    front and the Hermes/Qwen `<tools>...</tools>` section appended
//!    to the system message when `request.tools` is non-empty.
//! 2. Encoding any `Message::assistant_with_tool_calls` content as the
//!    assistant's free text plus inline `<tool_call>{...}</tool_call>`
//!    markers — the lowest-common-denominator encoding that all
//!    Hermes/Qwen-trained models recognise even when their chat
//!    template doesn't carry structured tool_calls fields.
//! 3. Either running the result through the model's embedded chat
//!    template (backend-specific — llama.cpp via `apply_chat_template`,
//!    MLX via the HF tokeniser's `chat_template` field), or falling
//!    back to a plain `role: content\n…assistant: ` concatenation when
//!    no template is available.
//!
//! Step 3 is backend-specific (each runtime knows how to call its own
//! template engine) and stays in the runtime crate; steps 1 + 2 are
//! pure data transformations and live here.

use crate::inference::traits::{GenerationRequest, Role, ToolCall, ToolDef};

/// Flatten a request into an ordered `(role, content)` list, with the
/// optional system prompt pushed to the front.
///
/// For assistant messages that carry `tool_calls`, the calls are
/// appended to the content as JSON-shaped `<tool_call>{...}</tool_call>`
/// markers. This is the lowest-common-denominator encoding for chat
/// templates that don't support structured tool_calls fields directly
/// (every chat template we use today is in that bucket — none of the
/// llama-cpp template paths thread tool_calls through, and the MLX-side
/// HF tokenisers we target similarly bake assistant content as a flat
/// string). The marker shape matches what Hermes-2/3 and Llama-3.1+ use
/// natively, so the model recognises it. For models that don't
/// natively understand the markers, they degrade to plain text the
/// model can still read.
///
/// Empty assistant content with tool_calls is rendered as just the
/// markers (no leading newline) — matches the convention where an
/// assistant turn that responds *only* through tool calls has no
/// free-text reply.
pub fn flatten_messages(request: &GenerationRequest) -> Vec<(&'static str, String)> {
    let mut flat: Vec<(&'static str, String)> = Vec::with_capacity(request.messages.len() + 1);

    // Build the effective system message. Most chat templates we render
    // through (llama.cpp's `apply_chat_template` and the HF tokeniser's
    // `chat_template` rendered by MLX-side tooling alike) don't accept a
    // `tools` parameter, so the model never sees `request.tools` via the
    // template's normal path. We work around this by manually injecting
    // a Hermes/Qwen-shaped tools section into the system message — this
    // is the format Qwen3, Qwen2.5, Hermes-3, and Llama-3.1+ models are
    // trained to expect. For models trained on a different format the
    // section is harmless free-form text the model can still read.
    let tools_section = if request.tools.is_empty() {
        None
    } else {
        Some(render_tools_section(&request.tools))
    };
    let effective_system = match (request.system_prompt.as_ref(), tools_section.as_ref()) {
        (None, None) => None,
        (Some(s), None) => Some(s.clone()),
        (None, Some(t)) => Some(t.clone()),
        (Some(s), Some(t)) => Some(format!("{s}\n\n{t}")),
    };
    if let Some(sys) = effective_system {
        flat.push(("system", sys));
    }

    for m in &request.messages {
        let content = if m.role == Role::Assistant && !m.tool_calls.is_empty() {
            render_assistant_with_tool_calls(&m.content, &m.tool_calls)
        } else {
            m.content.clone()
        };
        flat.push((role_str(m.role), content));
    }
    flat
}

/// Render the `request.tools` list into the Hermes/Qwen-shaped
/// `<tools>...</tools>` system-message section. This is what
/// Qwen2.5/3 and Hermes models are trained to produce `<tool_call>`
/// markers in response to.
///
/// Each tool becomes one JSON line inside the `<tools>` block:
/// `{"name": "...", "description": "...", "parameters": {<schema>}}`.
/// The trailing prose tells the model the response format.
///
/// Note we don't go through any chat template here — this is raw text
/// that the per-template renderer treats as the system message.
pub fn render_tools_section(tools: &[ToolDef]) -> String {
    let mut out = String::from(
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>",
    );
    for t in tools {
        // Parse parameters_schema as JSON so we can re-embed it as a
        // proper JSON value (not a quoted string). If the schema isn't
        // valid JSON, fall back to an empty object — the LLM will see
        // a usable signature minus the param hints.
        let parameters: serde_json::Value = serde_json::from_str(&t.parameters_schema)
            .unwrap_or_else(|_| {
                tracing::warn!(
                    tool = %t.name,
                    "parameters_schema is not valid JSON; rendering with empty parameters"
                );
                serde_json::Value::Object(serde_json::Map::new())
            });
        let entry = serde_json::json!({
            "name": t.name,
            "description": t.description,
            "parameters": parameters,
        });
        out.push('\n');
        // Compact JSON — the model just needs the structure, not pretty
        // print. Saves tokens.
        out.push_str(&serde_json::to_string(&entry).unwrap_or_default());
    }
    out.push_str(
        "\n</tools>\n\n\
         For each function call, return a json object with function name and arguments \
         within <tool_call></tool_call> XML tags:\n\
         <tool_call>\n\
         {\"name\": <function-name>, \"arguments\": <args-json-object>}\n\
         </tool_call>",
    );
    out
}

/// Render an assistant message's free-text content + its tool_calls
/// into a single string the chat template will pass through. Format:
///
/// ```text
/// <free text, if any>
/// <tool_call>{"name":"<name>","arguments":<arguments>}</tool_call>
/// <tool_call>{...}</tool_call>
/// ```
///
/// `arguments` is inlined verbatim because it's already a JSON-encoded
/// string (per `ToolCall::arguments` docs). If a backend ever produces
/// non-JSON arguments the marker still parses as text — the model just
/// sees the raw string.
pub fn render_assistant_with_tool_calls(text: &str, calls: &[ToolCall]) -> String {
    let mut out = String::with_capacity(text.len() + calls.len() * 64);
    out.push_str(text);
    for call in calls {
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str("<tool_call>{\"name\":\"");
        // Escape only what the tool_call marker structurally needs: name
        // is a bare JSON string. Names containing quotes or backslashes
        // are pathological and not produced by any spec-conforming tool
        // schema, but escape them anyway so the marker stays parseable.
        for c in call.name.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                _ => out.push(c),
            }
        }
        out.push_str("\",\"arguments\":");
        // The contract (`ToolCall::arguments` docs) is that this field
        // is already JSON-encoded — typically an object literal. Inline
        // verbatim when the first non-whitespace char looks like a
        // JSON container; otherwise wrap it as an escaped JSON string
        // so the surrounding marker stays structurally parseable. This
        // is a cheap guardrail against backends that accidentally emit
        // bare strings or malformed payloads; the model still sees the
        // content, just inside a string literal rather than breaking
        // the marker.
        let args_trim = call.arguments.trim_start();
        let first = args_trim.chars().next();
        if matches!(first, Some('{' | '[')) {
            out.push_str(&call.arguments);
        } else {
            out.push('"');
            for c in call.arguments.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    _ => out.push(c),
                }
            }
            out.push('"');
        }
        out.push_str("}</tool_call>");
    }
    out
}

/// Plain `role: content\n` concatenation that ends in `assistant: `.
/// Used when the model has no embedded chat template, or when the
/// template rejected one of our messages (null bytes, etc.).
pub fn fallback_prompt(flat: &[(&'static str, String)]) -> String {
    let mut out = String::with_capacity(flat.iter().map(|(_, c)| c.len() + 16).sum());
    for (role, content) in flat {
        out.push_str(role);
        out.push_str(": ");
        out.push_str(content);
        out.push('\n');
    }
    out.push_str("assistant: ");
    out
}

pub fn role_str(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::traits::{Message, SamplingParams};

    #[test]
    fn role_str_covers_all_roles() {
        assert_eq!(role_str(Role::System), "system");
        assert_eq!(role_str(Role::User), "user");
        assert_eq!(role_str(Role::Assistant), "assistant");
        assert_eq!(role_str(Role::Tool), "tool");
    }

    #[test]
    fn flatten_messages_prepends_system_prompt() {
        let req = GenerationRequest {
            messages: vec![Message::user("hello")],
            system_prompt: Some("be brief".into()),
            sampling: SamplingParams::default(),
            max_tokens: None,
            stop: Vec::new(),
            tools: Vec::new(),
        };
        let flat = flatten_messages(&req);
        assert_eq!(flat.len(), 2);
        assert_eq!(flat[0].0, "system");
        assert_eq!(flat[0].1, "be brief");
        assert_eq!(flat[1].0, "user");
        assert_eq!(flat[1].1, "hello");
    }

    #[test]
    fn flatten_messages_without_system_keeps_messages_in_order() {
        let req = GenerationRequest::from_user("hi");
        let flat = flatten_messages(&req);
        assert_eq!(flat.len(), 1);
        assert_eq!(flat[0].0, "user");
        assert_eq!(flat[0].1, "hi");
    }

    #[test]
    fn flatten_messages_injects_tools_section_into_system_message() {
        let req = GenerationRequest {
            messages: vec![Message::user("list files")],
            system_prompt: Some("be concise".into()),
            sampling: SamplingParams::default(),
            max_tokens: None,
            stop: Vec::new(),
            tools: vec![
                ToolDef {
                    name: "list_directory".into(),
                    description: "List files in a directory.".into(),
                    parameters_schema:
                        r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}"#
                            .into(),
                },
                ToolDef {
                    name: "read_file".into(),
                    description: "Read the contents of a text file.".into(),
                    parameters_schema:
                        r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}"#
                            .into(),
                },
            ],
        };
        let flat = flatten_messages(&req);
        assert_eq!(flat[0].0, "system");
        let sys = &flat[0].1;
        assert!(sys.starts_with("be concise"));
        assert!(sys.contains("# Tools"));
        assert!(sys.contains("<tools>"));
        assert!(sys.contains("</tools>"));
        assert!(sys.contains("\"name\":\"list_directory\""));
        assert!(sys.contains("\"name\":\"read_file\""));
        assert!(sys.contains("<tool_call>"));
        assert!(sys.contains("</tool_call>"));
        assert_eq!(flat[1].0, "user");
        assert_eq!(flat[1].1, "list files");
    }

    #[test]
    fn flatten_messages_tools_section_without_user_system_prompt() {
        let req = GenerationRequest {
            messages: vec![Message::user("hi")],
            system_prompt: None,
            sampling: SamplingParams::default(),
            max_tokens: None,
            stop: Vec::new(),
            tools: vec![ToolDef {
                name: "ping".into(),
                description: "Ping.".into(),
                parameters_schema: "{}".into(),
            }],
        };
        let flat = flatten_messages(&req);
        assert_eq!(flat[0].0, "system");
        assert!(flat[0].1.contains("# Tools"));
        assert!(flat[0].1.contains("\"name\":\"ping\""));
    }

    #[test]
    fn flatten_messages_no_tools_no_system_produces_no_system_entry() {
        let req = GenerationRequest::from_user("hi");
        let flat = flatten_messages(&req);
        assert_eq!(flat.len(), 1);
        assert_eq!(flat[0].0, "user");
    }

    #[test]
    fn flatten_messages_renders_assistant_tool_calls_into_content() {
        let assistant = Message::assistant_with_tool_calls(
            "let me check",
            vec![ToolCall {
                call_id: "c1".into(),
                name: "get_weather".into(),
                arguments: r#"{"city":"Paris"}"#.into(),
            }],
        );
        let req = GenerationRequest {
            messages: vec![Message::user("weather"), assistant],
            system_prompt: None,
            sampling: SamplingParams::default(),
            max_tokens: None,
            stop: Vec::new(),
            tools: Vec::new(),
        };
        let flat = flatten_messages(&req);
        assert_eq!(flat.len(), 2);
        assert_eq!(flat[1].0, "assistant");
        assert!(flat[1].1.starts_with("let me check"));
        assert!(flat[1]
            .1
            .contains(r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#));
    }

    #[test]
    fn flatten_messages_renders_empty_text_with_only_tool_calls() {
        let assistant = Message::assistant_with_tool_calls(
            "",
            vec![ToolCall {
                call_id: "c1".into(),
                name: "search".into(),
                arguments: r#"{"q":"rust"}"#.into(),
            }],
        );
        let req = GenerationRequest {
            messages: vec![assistant],
            system_prompt: None,
            sampling: SamplingParams::default(),
            max_tokens: None,
            stop: Vec::new(),
            tools: Vec::new(),
        };
        let flat = flatten_messages(&req);
        assert_eq!(flat.len(), 1);
        assert_eq!(
            flat[0].1,
            r#"<tool_call>{"name":"search","arguments":{"q":"rust"}}</tool_call>"#
        );
    }

    #[test]
    fn flatten_messages_renders_multiple_tool_calls_separated_by_newlines() {
        let assistant = Message::assistant_with_tool_calls(
            "looking up both",
            vec![
                ToolCall {
                    call_id: "c1".into(),
                    name: "get_weather".into(),
                    arguments: r#"{"city":"Paris"}"#.into(),
                },
                ToolCall {
                    call_id: "c2".into(),
                    name: "get_weather".into(),
                    arguments: r#"{"city":"Tokyo"}"#.into(),
                },
            ],
        );
        let req = GenerationRequest {
            messages: vec![assistant],
            system_prompt: None,
            sampling: SamplingParams::default(),
            max_tokens: None,
            stop: Vec::new(),
            tools: Vec::new(),
        };
        let flat = flatten_messages(&req);
        let content = &flat[0].1;
        assert!(content.starts_with("looking up both\n"), "got: {content}");
        let marker_count = content.matches("<tool_call>").count();
        assert_eq!(marker_count, 2, "expected 2 tool_call markers, got: {content}");
        let paris_pos = content.find("Paris").expect("Paris marker");
        let tokyo_pos = content.find("Tokyo").expect("Tokyo marker");
        assert!(paris_pos < tokyo_pos);
    }

    #[test]
    fn flatten_messages_skips_tool_call_marker_when_calls_empty() {
        let assistant = Message::assistant("plain reply");
        let req = GenerationRequest {
            messages: vec![assistant],
            system_prompt: None,
            sampling: SamplingParams::default(),
            max_tokens: None,
            stop: Vec::new(),
            tools: Vec::new(),
        };
        let flat = flatten_messages(&req);
        assert_eq!(flat[0].1, "plain reply");
        assert!(!flat[0].1.contains("<tool_call>"));
    }

    #[test]
    fn fallback_prompt_ends_with_assistant_primer() {
        let flat = vec![("user", "what is 2+2?".into())];
        let out = fallback_prompt(&flat);
        assert!(out.ends_with("assistant: "), "got: {out:?}");
        assert!(out.contains("user: what is 2+2?\n"), "got: {out:?}");
    }

    #[test]
    fn fallback_prompt_concatenates_turns_in_order() {
        let flat = vec![
            ("system", "be brief".into()),
            ("user", "hi".into()),
            ("assistant", "hello".into()),
            ("user", "again".into()),
        ];
        let out = fallback_prompt(&flat);
        let expected = "system: be brief\nuser: hi\nassistant: hello\nuser: again\nassistant: ";
        assert_eq!(out, expected);
    }
}
