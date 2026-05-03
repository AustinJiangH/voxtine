//! Streaming `<think>...</think>` reasoning-block splitter.
//!
//! Reasoning-capable models (Qwen3 family, etc.) emit a `<think>...
//! </think>` block before their final answer when thinking-mode is
//! enabled. This parser splits the LLM's token stream into two
//! conceptual channels:
//!
//! * `Reasoning` — text that appeared inside a `<think>` block.
//!   The runtime forwards this as a separate event type so the UI
//!   can render it in its own bubble; TTS skips it entirely.
//! * `Answer` — everything outside reasoning blocks. The normal
//!   user-visible response. Goes to TTS and the main response
//!   bubble.
//!
//! Mirrors the streaming-buffering shape of [`super::tool_call_parser`]:
//! pieces of text are pushed in as they arrive from the model;
//! the parser holds back only the suffix that could *still* be the
//! start (or end) of a marker — at most a handful of characters —
//! and flushes everything earlier immediately. Per-token latency
//! stays tight.
//!
//! ## Behavioural contract
//!
//! - Push pieces of LLM-emitted text via [`ThinkParser::push`];
//!   receive a list of [`ParsedEvent`]s. Each event is either
//!   reasoning text or answer text — both are pre-classified so
//!   callers don't need additional state.
//! - On stream end call [`ThinkParser::flush`] to drain whatever
//!   is left in the buffer. If a `<think>` was opened but never
//!   closed (model truncated mid-reasoning) the buffered content
//!   emits as `Reasoning`, not silently dropped.
//! - The opening `<think>` and closing `</think>` markers
//!   themselves are NEVER emitted. Whitespace immediately around
//!   the markers is preserved (typical models emit `<think>\n` so
//!   the leading newline lands in `Reasoning`; the trailing
//!   newline before `</think>` lands in `Reasoning` too).
//!
//! ## What this parser does NOT do
//!
//! - Recognise alternate reasoning markers (`<thinking>`,
//!   `<reasoning>`, etc.). Single-format parser. Models we ship
//!   with use `<think>` (Qwen3 convention).
//! - Validate that reasoning blocks are well-formed (e.g. matched
//!   open/close, no nesting). Models occasionally emit
//!   half-broken blocks under sampling pressure; we route them
//!   conservatively — held content emits as `Reasoning` on
//!   stream-end if we're still inside, and unmatched closers
//!   emit as `Answer` text (no special handling).

const OPEN_MARKER: &str = "<think>";
const CLOSE_MARKER: &str = "</think>";

/// Pre-classified output of [`ThinkParser::push`] / [`ThinkParser::flush`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedEvent {
    /// Text that appeared inside a `<think>` block. Should surface
    /// to the UI in a separate bubble; TTS should skip it.
    Reasoning(String),
    /// Text outside reasoning blocks. The user-visible answer.
    Answer(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Forwarding text as `Answer`, watching for `<think>`.
    Outside,
    /// Forwarding text as `Reasoning`, watching for `</think>`.
    Inside,
}

/// Stateful parser. One instance per turn (or per LLM run).
pub struct ThinkParser {
    /// Pending text we haven't classified yet — held back because
    /// its tail could still be the prefix of a marker.
    held: String,
    state: State,
}

impl ThinkParser {
    pub fn new() -> Self {
        Self {
            held: String::new(),
            state: State::Outside,
        }
    }

    /// Push a fresh piece of LLM output. Returns whatever is now
    /// safe to classify and forward downstream.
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
                        // Emit Answer text up to the marker, drop the
                        // marker itself, switch to Inside.
                        if idx > 0 {
                            out.push(ParsedEvent::Answer(self.held[..idx].to_string()));
                        }
                        let after = idx + OPEN_MARKER.len();
                        self.held = self.held[after..].to_string();
                        self.state = State::Inside;
                        // Loop continues to process whatever comes
                        // after the open marker.
                        continue;
                    }
                    // No open marker found. Hold back any tail that
                    // could be the start of one (longest prefix of
                    // OPEN_MARKER that's a suffix of held); emit the
                    // rest as Answer.
                    let safe_len = held_safe_prefix_len(&self.held, OPEN_MARKER);
                    if safe_len > 0 {
                        out.push(ParsedEvent::Answer(self.held[..safe_len].to_string()));
                        self.held = self.held[safe_len..].to_string();
                    }
                    break;
                }
                State::Inside => {
                    if let Some(idx) = self.held.find(CLOSE_MARKER) {
                        // Emit Reasoning text up to the close marker,
                        // drop the marker itself, switch to Outside.
                        if idx > 0 {
                            out.push(ParsedEvent::Reasoning(self.held[..idx].to_string()));
                        }
                        let after = idx + CLOSE_MARKER.len();
                        self.held = self.held[after..].to_string();
                        self.state = State::Outside;
                        continue;
                    }
                    // No close marker yet. Same suffix-trick on the
                    // close-marker prefix.
                    let safe_len = held_safe_prefix_len(&self.held, CLOSE_MARKER);
                    if safe_len > 0 {
                        out.push(ParsedEvent::Reasoning(self.held[..safe_len].to_string()));
                        self.held = self.held[safe_len..].to_string();
                    }
                    break;
                }
            }
        }
        out
    }

    /// Drain whatever is still buffered. Call on stream end.
    /// Held content classifies as `Answer` if outside, `Reasoning`
    /// if inside (model truncated mid-block).
    pub fn flush(&mut self) -> Vec<ParsedEvent> {
        if self.held.is_empty() {
            return Vec::new();
        }
        let drained = std::mem::take(&mut self.held);
        match self.state {
            State::Outside => vec![ParsedEvent::Answer(drained)],
            State::Inside => vec![ParsedEvent::Reasoning(drained)],
        }
    }
}

impl Default for ThinkParser {
    fn default() -> Self {
        Self::new()
    }
}

/// How much of `buf` is safe to flush right now without potentially
/// chopping the start of `marker`. Returns `n` such that `buf[..n]`
/// is safe to emit immediately and `buf[n..]` is the longest suffix
/// that's a non-empty prefix of `marker` (and so could grow into the
/// marker itself if more text arrives).
///
/// If no suffix of `buf` is a marker prefix, returns `buf.len()` —
/// the whole buffer is safe.
///
/// Walks suffix lengths longest-to-shortest so the longest matching
/// suffix wins (the marker can't start earlier than where the
/// longest match begins).
fn held_safe_prefix_len(buf: &str, marker: &str) -> usize {
    let max_check = marker.len().min(buf.len());
    for suffix_len in (1..=max_check).rev() {
        let suffix_start = buf.len() - suffix_len;
        // UTF-8 safety: only test on char boundaries. A non-boundary
        // suffix can't possibly equal the start of a (UTF-8 valid)
        // marker, but `&buf[..]` would panic.
        if !buf.is_char_boundary(suffix_start) {
            continue;
        }
        let suffix = &buf[suffix_start..];
        if marker.starts_with(suffix) {
            return suffix_start;
        }
    }
    // No suffix is a marker prefix — entire buffer is safe.
    buf.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_pure_answer_when_no_think_block() {
        let mut p = ThinkParser::new();
        assert_eq!(
            p.push("hello world"),
            vec![ParsedEvent::Answer("hello world".to_string())]
        );
        assert_eq!(p.flush(), Vec::new());
    }

    #[test]
    fn extracts_complete_think_block_from_single_push() {
        let mut p = ThinkParser::new();
        let events = p.push("Sure! <think>let me reason</think>The answer is 42.");
        // Order: pre-marker Answer, then Reasoning content, then
        // post-close-marker Answer.
        assert_eq!(
            events,
            vec![
                ParsedEvent::Answer("Sure! ".to_string()),
                ParsedEvent::Reasoning("let me reason".to_string()),
                ParsedEvent::Answer("The answer is 42.".to_string()),
            ]
        );
        assert_eq!(p.flush(), Vec::new());
    }

    #[test]
    fn handles_marker_split_across_pushes() {
        let mut p = ThinkParser::new();
        // Open marker arrives in three pieces.
        assert_eq!(p.push("hi <th"), vec![ParsedEvent::Answer("hi ".into())]);
        assert_eq!(p.push("ink"), Vec::new());
        // The "<think>" marker now completes; everything after is
        // reasoning content held until close-marker arrival.
        let events = p.push(">reasoning here</think>final");
        assert_eq!(
            events,
            vec![
                ParsedEvent::Reasoning("reasoning here".to_string()),
                ParsedEvent::Answer("final".to_string()),
            ]
        );
    }

    #[test]
    fn flush_emits_truncated_reasoning_when_inside() {
        let mut p = ThinkParser::new();
        // Open <think> seen, then stream ends mid-reasoning. The
        // visible reasoning streams via push(); flush() drains the
        // tail held back as a possible close-marker prefix.
        let push_events = p.push("<think>partial reasoning</");
        // Everything except the trailing "</" — which could still be
        // the start of "</think>" — is emitted as Reasoning during
        // push().
        assert_eq!(
            push_events,
            vec![ParsedEvent::Reasoning("partial reasoning".to_string())]
        );
        // Stream truncates with a held-back "</" that never completes.
        // Flush emits it as Reasoning (we're still Inside).
        assert_eq!(p.flush(), vec![ParsedEvent::Reasoning("</".to_string())]);
    }

    #[test]
    fn push_streams_reasoning_without_waiting_for_close() {
        // Reasoning content should flow via push() as soon as it's
        // safe (i.e. not a possible close-marker prefix), not pile up
        // until flush(). This is what makes streaming reasoning to
        // the UI feel live.
        let mut p = ThinkParser::new();
        let events = p.push("<think>thinking out loud");
        assert_eq!(
            events,
            vec![ParsedEvent::Reasoning("thinking out loud".to_string())]
        );
    }

    #[test]
    fn unmatched_close_passes_through_as_answer() {
        // Models occasionally emit </think> without a matching open
        // (sampling pressure). The parser is in Outside state, so
        // the close marker is just suffix-chunked text that flushes
        // as Answer minus the suffix-held tail. The "</think>" string
        // begins with "<", so it gets held back until enough chars
        // arrive to confirm it's NOT actually `<think>` opening.
        let mut p = ThinkParser::new();
        let events = p.push("oops </think> done");
        // The "<" prefix matches OPEN_MARKER prefix until enough
        // chars say otherwise. Once we see "</t" it's clear this
        // isn't OPEN_MARKER — it gets flushed.
        let combined: String = events
            .into_iter()
            .map(|e| match e {
                ParsedEvent::Answer(s) => s,
                ParsedEvent::Reasoning(_) => panic!("should not extract reasoning"),
            })
            .collect();
        assert!(combined.contains("oops"));
        // Flush picks up the trailing held tail.
        let tail: String = p
            .flush()
            .into_iter()
            .map(|e| match e {
                ParsedEvent::Answer(s) => s,
                ParsedEvent::Reasoning(_) => panic!(),
            })
            .collect();
        assert!(format!("{combined}{tail}").contains("done"));
    }

    #[test]
    fn empty_push_returns_nothing() {
        let mut p = ThinkParser::new();
        assert_eq!(p.push(""), Vec::new());
    }

    #[test]
    fn whitespace_around_markers_preserved_in_reasoning() {
        // Typical Qwen3 emission: `<think>\n...\n</think>\n`. The
        // outer newlines belong to Reasoning; only the content
        // between the marker tags counts.
        let mut p = ThinkParser::new();
        let events = p.push("<think>\nthe reasoning\n</think>\nanswer");
        assert_eq!(
            events,
            vec![
                ParsedEvent::Reasoning("\nthe reasoning\n".to_string()),
                ParsedEvent::Answer("\nanswer".to_string()),
            ]
        );
    }
}
