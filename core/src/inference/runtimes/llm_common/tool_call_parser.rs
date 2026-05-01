//! Streaming `<tool_call>{json}</tool_call>` marker parser.
//!
//! Backends like llama.cpp emit tool calls inline in their text token
//! stream — the model's chat template asks it to wrap calls in
//! `<tool_call>{...}</tool_call>` markers, and the runtime gives us
//! those markers as ordinary tokens. This parser pulls the markers out
//! of the token stream so the engine can fire structured
//! [`super::LlmEvent::ToolCall`] events instead of letting marker text
//! leak into the TTS pipeline.
//!
//! ## Behavioural contract
//!
//! - Push pieces of LLM-emitted text into the parser via
//!   [`ToolCallParser::push`]; receive a list of [`ParsedEvent`]s — each
//!   either plain `Text` to forward as a `LlmEvent::Token`, or a
//!   structured `ToolCall` to forward as `LlmEvent::ToolCall`.
//! - Hold back only the suffix of the buffer that could *still* be the
//!   start of a marker — at most ~12 chars. Everything earlier flushes
//!   immediately, so per-token latency stays tight.
//! - On stream end call [`ToolCallParser::flush`] to drain whatever is
//!   left in the buffer; if a marker was opened but never closed the
//!   buffered marker text emits as raw `Text` (not silently dropped).
//! - On a malformed marker (JSON fails to parse) emit the original
//!   marker — including the `<tool_call>` / `</tool_call>` wrappers —
//!   as `Text`. This makes the failure visible to the model on the next
//!   continuation rather than silently swallowing a botched call.
//! - Tool-call IDs are assigned in emission order: `call_0`, `call_1`,
//!   etc. The parser assigns them; callers route them as-is.
//! - [`ToolCallParser::had_tool_calls`] is true iff at least one
//!   well-formed `ToolCall` has been emitted this run; backends use it
//!   to decide whether the turn's `FinishReason` should be
//!   [`super::FinishReason::ToolCall`].
//!
//! ## What this parser does NOT do
//!
//! - Validate `arguments` against any tool's JSON Schema (engine
//!   responsibility — the parser surfaces the raw JSON string verbatim
//!   for the dispatcher to forward).
//! - Recognise alternate marker conventions (Hermes-style `<tool_use>`,
//!   raw function-call JSON without wrappers, etc.). Single-format
//!   parser by design — the chat template we render on the input side
//!   uses `<tool_call>` markers, so models trained against that
//!   template will emit them back. Other models need their own parser.
//! - Buffer across multiple `push` calls beyond the marker-prefix
//!   suffix. Memory bounded at ~tens of bytes for normal output, plus
//!   the size of an in-flight marker (a few hundred bytes typically).

use crate::inference::traits::ToolCall;

const OPEN_MARKER: &str = "<tool_call>";
const CLOSE_MARKER: &str = "</tool_call>";

/// Output of [`ToolCallParser::push`] / [`ToolCallParser::flush`].
#[derive(Debug, Clone, PartialEq)]
pub enum ParsedEvent {
    /// Plain text the caller should forward as `LlmEvent::Token`.
    Text(String),
    /// A structured tool-call ready to forward as `LlmEvent::ToolCall`.
    ToolCall(ToolCall),
}

/// Stateful parser. One instance per turn.
pub struct ToolCallParser {
    /// Pending text held back because it could be the start of a marker
    /// (in `Outside` state) or the start of a closing marker (in
    /// `Inside` state).
    held: String,
    /// Marker content accumulated between `<tool_call>` and
    /// `</tool_call>` once we're sure we're inside one.
    marker_buf: String,
    state: State,
    /// Number of well-formed tool calls emitted so far. Drives `call_id`
    /// generation and `had_tool_calls()`.
    next_call_index: usize,
    had_tool_calls: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Forwarding text, watching for `<tool_call>`.
    Outside,
    /// Accumulating marker content, watching for `</tool_call>`.
    Inside,
}

impl ToolCallParser {
    pub fn new() -> Self {
        Self {
            held: String::new(),
            marker_buf: String::new(),
            state: State::Outside,
            next_call_index: 0,
            had_tool_calls: false,
        }
    }

    /// True iff this parser has emitted at least one well-formed
    /// tool call. Backends use this to decide finish reason.
    pub fn had_tool_calls(&self) -> bool {
        self.had_tool_calls
    }

    /// Push a fresh piece of LLM output. Returns whatever is now safe
    /// to forward downstream.
    pub fn push(&mut self, piece: &str) -> Vec<ParsedEvent> {
        if piece.is_empty() {
            return Vec::new();
        }
        self.held.push_str(piece);
        let mut out = Vec::new();
        loop {
            match self.state {
                State::Outside => {
                    if let Some(idx) = self.held.find(OPEN_MARKER) {
                        // Flush text BEFORE the marker, then enter Inside.
                        if idx > 0 {
                            out.push(ParsedEvent::Text(self.held[..idx].to_string()));
                        }
                        let after = idx + OPEN_MARKER.len();
                        // Anything past the open marker is the start of
                        // marker content; move it into marker_buf.
                        let leftover = self.held[after..].to_string();
                        self.marker_buf.clear();
                        self.marker_buf.push_str(&leftover);
                        self.held.clear();
                        self.state = State::Inside;
                        continue;
                    }
                    // No complete marker. Hold back a tail that could
                    // still match the start of one; flush the rest.
                    let safe_len = self.held.len() - longest_prefix_match(&self.held, OPEN_MARKER);
                    if safe_len > 0 {
                        out.push(ParsedEvent::Text(self.held[..safe_len].to_string()));
                        self.held.drain(..safe_len);
                    }
                    break;
                }
                State::Inside => {
                    // Glue any newly-pushed text onto the marker buffer
                    // first — we accumulated `held` from the new push,
                    // and inside a marker every character belongs to
                    // the marker until we see `</tool_call>`.
                    if !self.held.is_empty() {
                        let chunk = std::mem::take(&mut self.held);
                        self.marker_buf.push_str(&chunk);
                    }
                    if let Some(idx) = self.marker_buf.find(CLOSE_MARKER) {
                        let json_slice = self.marker_buf[..idx].to_string();
                        let leftover = self.marker_buf[idx + CLOSE_MARKER.len()..].to_string();
                        self.marker_buf.clear();
                        // Emit the parsed call (or fall back to raw text
                        // on bad JSON).
                        match parse_tool_call_json(&json_slice, self.next_call_index) {
                            Ok(call) => {
                                self.next_call_index += 1;
                                self.had_tool_calls = true;
                                out.push(ParsedEvent::ToolCall(call));
                            }
                            Err(e) => {
                                tracing::warn!(
                                    "tool_call_parser: malformed tool call JSON ({e}); \
                                     forwarding marker as text so the model can self-correct"
                                );
                                let mut raw = String::with_capacity(
                                    OPEN_MARKER.len() + json_slice.len() + CLOSE_MARKER.len(),
                                );
                                raw.push_str(OPEN_MARKER);
                                raw.push_str(&json_slice);
                                raw.push_str(CLOSE_MARKER);
                                out.push(ParsedEvent::Text(raw));
                            }
                        }
                        // Whatever followed the close marker re-enters
                        // the buffer for normal Outside processing.
                        self.held.push_str(&leftover);
                        self.state = State::Outside;
                        continue;
                    }
                    // No close marker yet. Hold back a tail that could
                    // still match the start of `</tool_call>`; the rest
                    // stays buffered as marker content.
                    let safe_len =
                        self.marker_buf.len() - longest_prefix_match(&self.marker_buf, CLOSE_MARKER);
                    // marker_buf already has everything; we just need to
                    // make sure we don't ship a truncated close marker
                    // back through. There's nothing to emit downstream
                    // mid-marker — marker content is opaque.
                    let _ = safe_len; // intentionally unused; kept for clarity
                    break;
                }
            }
        }
        out
    }

    /// End of stream. Drain anything still buffered. After `flush`,
    /// `push` may not be called again.
    pub fn flush(&mut self) -> Vec<ParsedEvent> {
        let mut out = Vec::new();
        match self.state {
            State::Outside => {
                if !self.held.is_empty() {
                    out.push(ParsedEvent::Text(std::mem::take(&mut self.held)));
                }
            }
            State::Inside => {
                // Stream ended mid-marker. Reconstruct the original
                // marker text (including the opening tag and whatever
                // marker content accumulated) so the user / model sees
                // *something* rather than silently losing a botched
                // call. The closing tag never arrived, so don't fake
                // one.
                let mut raw = String::with_capacity(OPEN_MARKER.len() + self.marker_buf.len());
                raw.push_str(OPEN_MARKER);
                raw.push_str(&self.marker_buf);
                if !self.held.is_empty() {
                    raw.push_str(&self.held);
                }
                self.marker_buf.clear();
                self.held.clear();
                out.push(ParsedEvent::Text(raw));
                self.state = State::Outside;
            }
        }
        out
    }
}

impl Default for ToolCallParser {
    fn default() -> Self {
        Self::new()
    }
}

/// Length of the longest suffix of `haystack` that's also a prefix of
/// `needle`. Used to decide how much of `held` is safe to flush vs how
/// much we need to keep around in case the next push completes the
/// marker. O(needle.len()) — needles here are 11-12 chars so the
/// quadratic-on-length cost is negligible.
fn longest_prefix_match(haystack: &str, needle: &str) -> usize {
    let max = haystack.len().min(needle.len());
    // Iterate from longest possible match down to zero. The first match
    // wins. For our short needles this terminates in <12 iterations.
    for n in (1..=max).rev() {
        if haystack.as_bytes()[haystack.len() - n..] == needle.as_bytes()[..n] {
            return n;
        }
    }
    0
}

/// Parse a single `<tool_call>...</tool_call>` payload's JSON content.
/// The content must be a JSON object with at least a `name` field
/// (string) and may include an `arguments` field (any JSON value, defaults
/// to `{}` when missing). `index` becomes the suffix of the synthesised
/// `call_id`.
///
/// Uses `serde_json::Value` directly rather than a `Deserialize` derive
/// to avoid pulling `serde` into the core dep tree just for this one
/// struct shape — `serde_json` is already a dep of the `arch-llama-cpp`
/// feature.
fn parse_tool_call_json(json_text: &str, index: usize) -> Result<ToolCall, ParseError> {
    let value: serde_json::Value =
        serde_json::from_str(json_text.trim()).map_err(ParseError::Json)?;
    let obj = value.as_object().ok_or(ParseError::NotAnObject)?;
    let name = obj
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or(ParseError::MissingName)?
        .to_string();
    let arguments_value = obj
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));
    // Re-serialise arguments back to a compact JSON string — even if
    // the source was multi-line / pretty-printed, downstream consumers
    // (the MCP dispatcher, in particular) want a wire-shaped string.
    let arguments = serde_json::to_string(&arguments_value).map_err(ParseError::Json)?;
    Ok(ToolCall {
        call_id: format!("call_{index}"),
        name,
        arguments,
    })
}

/// Reasons a tool-call payload can fail to parse. We log the variant
/// for the developer and fall back to forwarding the raw marker as
/// text so the model sees its own error.
#[derive(Debug)]
enum ParseError {
    Json(serde_json::Error),
    NotAnObject,
    MissingName,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParseError::Json(e) => write!(f, "json: {e}"),
            ParseError::NotAnObject => write!(f, "tool call payload is not a JSON object"),
            ParseError::MissingName => {
                write!(f, "tool call payload missing required `name` field")
            }
        }
    }
}

// ---------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: feed the whole input as one piece, return the events.
    fn parse_one(input: &str) -> Vec<ParsedEvent> {
        let mut p = ToolCallParser::new();
        let mut out = p.push(input);
        out.extend(p.flush());
        out
    }

    /// Helper: feed input one char at a time. Stress-tests the
    /// hold-back / cross-push behaviour.
    fn parse_char_by_char(input: &str) -> Vec<ParsedEvent> {
        let mut p = ToolCallParser::new();
        let mut out = Vec::new();
        for ch in input.chars() {
            out.extend(p.push(&ch.to_string()));
        }
        out.extend(p.flush());
        out
    }

    #[test]
    fn plain_text_passes_through() {
        let out = parse_one("Hello, how can I help you today?");
        assert_eq!(
            out,
            vec![ParsedEvent::Text("Hello, how can I help you today?".to_string())]
        );
    }

    #[test]
    fn empty_push_is_noop() {
        let mut p = ToolCallParser::new();
        assert!(p.push("").is_empty());
        assert!(p.flush().is_empty());
        assert!(!p.had_tool_calls());
    }

    #[test]
    fn well_formed_tool_call_parses() {
        let out = parse_one(
            r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#,
        );
        assert_eq!(out.len(), 1);
        match &out[0] {
            ParsedEvent::ToolCall(c) => {
                assert_eq!(c.call_id, "call_0");
                assert_eq!(c.name, "get_weather");
                assert_eq!(c.arguments, r#"{"city":"Paris"}"#);
            }
            _ => panic!("expected ToolCall, got {:?}", out[0]),
        }
    }

    #[test]
    fn text_before_and_after_marker_split_correctly() {
        let out = parse_one(
            r#"Let me check. <tool_call>{"name":"f","arguments":{}}</tool_call> Done."#,
        );
        assert_eq!(out.len(), 3);
        assert_eq!(out[0], ParsedEvent::Text("Let me check. ".to_string()));
        match &out[1] {
            ParsedEvent::ToolCall(c) => assert_eq!(c.name, "f"),
            _ => panic!("expected ToolCall middle"),
        }
        assert_eq!(out[2], ParsedEvent::Text(" Done.".to_string()));
    }

    #[test]
    fn marker_split_across_multiple_pushes() {
        let mut p = ToolCallParser::new();
        let mut out = Vec::new();
        out.extend(p.push("<tool"));
        out.extend(p.push("_call>{\"na"));
        out.extend(p.push("me\":\"f\",\"arguments\":{}}</to"));
        out.extend(p.push("ol_call>"));
        out.extend(p.flush());
        let calls: Vec<&ToolCall> = out
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::ToolCall(c) => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "f");
        // No intermediate Text events should have leaked partial marker.
        for e in &out {
            if let ParsedEvent::Text(t) = e {
                assert!(
                    !t.contains("<tool"),
                    "partial marker leaked as text: {t:?}"
                );
            }
        }
    }

    #[test]
    fn marker_split_one_char_per_push_yields_single_call() {
        let out = parse_char_by_char(
            r#"<tool_call>{"name":"f","arguments":{}}</tool_call>"#,
        );
        let calls: Vec<&ToolCall> = out
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::ToolCall(c) => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "f");
    }

    #[test]
    fn multiple_markers_in_one_stream() {
        let out = parse_one(
            r#"<tool_call>{"name":"a","arguments":{}}</tool_call> and <tool_call>{"name":"b","arguments":{}}</tool_call>"#,
        );
        let calls: Vec<&ToolCall> = out
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::ToolCall(c) => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "a");
        assert_eq!(calls[0].call_id, "call_0");
        assert_eq!(calls[1].name, "b");
        assert_eq!(calls[1].call_id, "call_1");
    }

    #[test]
    fn malformed_json_falls_back_to_text() {
        let mut p = ToolCallParser::new();
        let out = p.push("<tool_call>not even json</tool_call>");
        // The bad marker comes back as raw Text so the model sees its
        // own mistake on the next continuation.
        assert_eq!(out.len(), 1);
        match &out[0] {
            ParsedEvent::Text(t) => {
                assert_eq!(t, "<tool_call>not even json</tool_call>");
            }
            _ => panic!("expected Text fallback for malformed JSON"),
        }
        assert!(!p.had_tool_calls());
    }

    #[test]
    fn marker_with_no_close_at_eos_emits_raw_text() {
        let mut p = ToolCallParser::new();
        let mut out = p.push(r#"<tool_call>{"name":"f""#);
        out.extend(p.flush());
        // Nothing was a complete marker. The accumulated content should
        // come back as raw text including the opening tag.
        assert!(!out.is_empty());
        let combined: String = out
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::Text(t) => Some(t.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            combined.starts_with("<tool_call>"),
            "expected raw marker preserved on incomplete EOS, got {combined:?}"
        );
        assert!(!p.had_tool_calls());
    }

    #[test]
    fn partial_marker_prefix_at_eos_flushes_as_text() {
        // Stream ends with `<tool` — could have been the start of
        // `<tool_call>` but never completed. Should flush as text on
        // close, not be silently lost.
        let mut p = ToolCallParser::new();
        let mut out = p.push("Hello <tool");
        // First push: "Hello " is safe; "<tool" is held back (could
        // still match the open marker).
        let early_text: String = out
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::Text(t) => Some(t.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(early_text, "Hello ");
        out.extend(p.flush());
        // After flush, the held `<tool` should surface as text.
        let combined: String = out
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::Text(t) => Some(t.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(combined, "Hello <tool");
    }

    #[test]
    fn whitespace_inside_marker_tolerated() {
        // Pretty-printed JSON inside the marker — common from some
        // chat templates.
        let out = parse_one(
            "<tool_call>{\n  \"name\": \"get_weather\",\n  \"arguments\": {\"city\": \"Paris\"}\n}</tool_call>",
        );
        let calls: Vec<&ToolCall> = out
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::ToolCall(c) => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        // Arguments compact-serialised on output.
        assert_eq!(calls[0].arguments, r#"{"city":"Paris"}"#);
    }

    #[test]
    fn missing_arguments_field_defaults_to_empty_object() {
        let out = parse_one(r#"<tool_call>{"name":"ping"}</tool_call>"#);
        let calls: Vec<&ToolCall> = out
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::ToolCall(c) => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ping");
        assert_eq!(calls[0].arguments, "{}");
    }

    #[test]
    fn had_tool_calls_reflects_emitted_calls() {
        let mut p = ToolCallParser::new();
        let _ = p.push("plain text only");
        let _ = p.flush();
        assert!(!p.had_tool_calls());

        let mut p = ToolCallParser::new();
        let _ = p.push(r#"<tool_call>{"name":"f","arguments":{}}</tool_call>"#);
        assert!(p.had_tool_calls());
    }

    #[test]
    fn malformed_marker_does_not_set_had_tool_calls() {
        let mut p = ToolCallParser::new();
        let _ = p.push("<tool_call>oops</tool_call>");
        assert!(!p.had_tool_calls());
    }

    #[test]
    fn longest_prefix_match_finds_marker_starts() {
        assert_eq!(longest_prefix_match("hello <tool", "<tool_call>"), 5);
        assert_eq!(longest_prefix_match("hello <", "<tool_call>"), 1);
        assert_eq!(longest_prefix_match("hello world", "<tool_call>"), 0);
        // Full match (haystack ends with the entire needle prefix it can fit).
        assert_eq!(longest_prefix_match("<tool_call", "<tool_call>"), 10);
        // Empty haystack.
        assert_eq!(longest_prefix_match("", "<tool_call>"), 0);
    }

    #[test]
    fn nested_angle_brackets_in_text_are_safe() {
        // Random text containing `<` shouldn't get held back forever.
        let out = parse_one("Use the <em> tag for emphasis.");
        assert_eq!(
            out,
            vec![ParsedEvent::Text("Use the <em> tag for emphasis.".to_string())]
        );
    }

    #[test]
    fn close_marker_split_across_pushes_inside_parser() {
        let mut p = ToolCallParser::new();
        let mut out = Vec::new();
        out.extend(p.push(r#"<tool_call>{"name":"f","arguments":{}}<"#));
        out.extend(p.push("/tool_"));
        out.extend(p.push("call>"));
        out.extend(p.flush());
        let calls: Vec<&ToolCall> = out
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::ToolCall(c) => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "f");
    }
}
