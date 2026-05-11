//! Public event surface for the engine.
//!
//! `EngineEvent` is the superset of everything a frontend (Tauri GUI,
//! web dashboard, CLI logger) cares about as the engine processes a
//! conversation. Consumers attach via `Engine::subscribe()`, which
//! returns a `tokio::sync::broadcast::Receiver<EngineEvent>` — many
//! independent subscribers are fine.
//!
//! `AgentHandler` is one such consumer (an in-process Rust callback
//! adapter); a Tauri bridge would be another (forwarding into
//! `window.emit("voxtine", payload)`); a metrics exporter another;
//! and so on.

use crate::engine::pipeline::direct::{PipelineEvent, TurnMetrics};
use crate::inference::traits::{FinishReason, ToolCall};
use std::time::Instant;

/// Monotonic event timestamp — a transparent `Instant` wrapper.
///
/// `Timestamp` exists so event variants can carry a time value that
/// is (a) usable for cross-event duration math via `Deref<Target =
/// Instant>` and (b) directly `Serialize`-able when the `serde`
/// feature is on. Without this type, every `at: Instant` field on
/// every variant would need its own `#[serde(serialize_with = "...")]`
/// attribute.
///
/// # Precision contract for the serialized form
///
/// The `Serialize` impl calls `SystemTime::now()` at **serialization
/// time** (not at emit time) and emits the result as unix-millis
/// `u64`. Two consequences:
///
/// * **Per-event absolute error is typically <1 ms.** Suitable for
///   UI display ("bot started speaking at 12:34:56") and coarse
///   logging.
/// * **Relative error between events is NOT bounded by emit-time
///   ordering.** Two events produced 1 s apart at the emit site may
///   serialize with wall-clock deltas that differ by the gap between
///   their `serialize` calls. If a subscriber serializes events from
///   a queue that lagged 200 ms, the first event's serialized
///   timestamp is ~200 ms after its emit time, while the most recent
///   event's is ~0 ms after. Do NOT use serialized `at` values for
///   latency calculation or ordering assertions.
///
/// For exact latency measurements, use the `Duration` fields on
/// [`crate::engine::pipeline::direct::TurnMetrics`] — they're computed at the emit
/// site from monotonic `Instant`s and serialize as exact millis.
/// For ordering, use the `turn_id` field that most event variants
/// carry, or sort by emit-site receive order.
///
/// # Invariants
///
/// The inner `Instant` field is not publicly exposed: callers must
/// go through [`Timestamp::now`] or [`From<Instant>`] so a stale
/// `Instant` (one captured seconds or minutes ago) can't land in a
/// struct that serializes assuming the `Instant` is "recent". The
/// `Deref` impl gives read-only access to the inner value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Timestamp(Instant);

impl Timestamp {
    /// Capture the current `Instant` as a `Timestamp`. Equivalent to
    /// `Instant::now().into()`.
    pub fn now() -> Self {
        Self(Instant::now())
    }

    /// Borrow the inner `Instant`. Rarely needed — `Deref` makes
    /// `Instant`'s methods available on `Timestamp` directly — but
    /// exposed for call sites that need `Instant` by value without
    /// copying (cheap: `Instant: Copy`).
    pub fn as_instant(&self) -> Instant {
        self.0
    }
}

impl From<Instant> for Timestamp {
    fn from(i: Instant) -> Self {
        Self(i)
    }
}

impl std::ops::Deref for Timestamp {
    type Target = Instant;
    fn deref(&self) -> &Instant {
        &self.0
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for Timestamp {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        // See the type doc for the precision contract. We emit an
        // approximate wall-clock unix-millis using `SystemTime::now()`
        // at serialization time, not at emit time.
        use std::time::{SystemTime, UNIX_EPOCH};
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        s.serialize_u64(now.as_millis() as u64)
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize),
    serde(tag = "type", rename_all = "snake_case")
)]
pub enum EngineEvent {
    // ---- Lifecycle ------------------------------------------------
    EngineStarted {
        at: Timestamp,
    },
    EngineStopped {
        at: Timestamp,
    },
    EngineError {
        message: String,
        at: Timestamp,
    },

    // ---- VAD ------------------------------------------------------
    /// Continuous speech probability per processed frame. Cadence
    /// matches the audio-frame rate (≈ 50/s for 20 ms frames). Used to
    /// drive a reactive UI (the "Pulse Orb" responsiveness in the GUI
    /// design). Probability is in `[0.0, 1.0]`.
    SpeechProbability {
        value: f32,
        at: Timestamp,
    },
    SpeechStarted {
        at: Timestamp,
    },
    SpeechEnded {
        at: Timestamp,
    },

    // ---- STT ------------------------------------------------------
    PartialTranscript {
        text: String,
        at: Timestamp,
    },
    FinalTranscript {
        text: String,
        at: Timestamp,
    },

    // ---- LLM ------------------------------------------------------
    LlmToken {
        text: String,
        at: Timestamp,
        turn_id: u64,
    },
    LlmSentence {
        text: String,
        at: Timestamp,
        turn_id: u64,
    },
    /// Streaming reasoning content (`<think>...</think>`). Only
    /// emitted when the engine has `enable_thinking = true`. The
    /// frontend renders this in a separate "thinking" chat bubble
    /// distinct from the main response. TTS does NOT speak this —
    /// the LLM runtime never sends reasoning text through the
    /// sentence accumulator that drives synthesis.
    LlmThinkingDelta {
        text: String,
        at: Timestamp,
        turn_id: u64,
    },
    /// LLM is requesting a tool invocation. Subscribers (typically a
    /// dispatcher in the agent layer) are expected to execute the tool
    /// and re-launch generation with the result appended as
    /// `Message::tool(...)`. Engine-side dispatch is not yet wired —
    /// see the [LLM Backend Protocol] design doc for the planned
    /// `AgentContext` extension that closes the loop.
    LlmToolCall {
        call: ToolCall,
        at: Timestamp,
        turn_id: u64,
    },
    LlmFinished {
        at: Timestamp,
        turn_id: u64,
        reason: FinishReason,
    },
    /// Non-verbal emotion / action cue. Frontends drive avatar / orb
    /// expressions off these.
    ///
    /// `voxtine-core` no longer fires this variant from any built-in
    /// pipeline stage — emit it from a
    /// [`crate::engine::SynthTextProcessor`] hook installed via
    /// [`crate::engine::EngineBuilder::with_synth_text_processor`].
    /// The `cue_parser::split_cues` helper is exposed `pub` so a hook
    /// that wants the previous bundled "strip `(…)` from text and
    /// fire one event per cue" behaviour is a few lines of glue. See
    /// the `text_processor` module doc for an example.
    EmotionCue {
        tag: String,
        turn_id: u64,
        at: Timestamp,
    },
    TurnMetrics(TurnMetrics),

    // ---- TTS / Playback ------------------------------------------
    /// TTS worker accepted a sentence and started synthesising.
    TtsSynthesisStarted {
        turn_id: u64,
        sentence: String,
        at: Timestamp,
    },
    /// One chunk of audio was synthesised and pushed to the playback
    /// sink. For one-shot backends, exactly one of these per sentence;
    /// streaming backends emit one per chunk.
    TtsChunkReady {
        turn_id: u64,
        samples: usize,
        duration_ms: u32,
        at: Timestamp,
    },
    /// The TTS worker finished the sentence (synthesis completed
    /// without abort). Frontend can use this to know when the orb's
    /// "Speaking" animation should wind down.
    TtsSentenceCompleted {
        turn_id: u64,
        at: Timestamp,
    },
    /// First audio frame of a bot speaking period reached the
    /// playback sink. Pairs with [`TtsPlaybackEnded`]. A
    /// multi-sentence response emits one `TtsPlaybackStarted` for
    /// the whole period — sentence gaps are debounced inside the
    /// playback task so consumers driving avatar / orb state don't
    /// flap on/off through them. Always fires (no builder gate).
    TtsPlaybackStarted {
        turn_id: u64,
        at: Timestamp,
    },
    /// Bot speaking period ended. Either ~200 ms of silence at the
    /// sink (debounced end-of-utterance, spans inter-sentence gaps)
    /// or barge-in (the user interrupted; fires immediately, no
    /// debounce). Pairs with [`TtsPlaybackStarted`].
    TtsPlaybackEnded {
        turn_id: u64,
        at: Timestamp,
    },
    /// Amplitude sample over a rolling ~20 ms window of TTS playback,
    /// computed at the sink. Fixed cadence (~50 Hz) regardless of the
    /// TTS backend's chunk size — consumers driving lip-sync /
    /// orb-pulse animations don't have to handle variable-rate
    /// frames. `peak` is the max abs sample in the window; `rms` is
    /// the root-mean-square. Both clamped to `[0.0, 1.0]`.
    ///
    /// Gated behind [`crate::engine::EngineBuilder::with_amplitude_stream`]
    /// (high-volume — ~50 events/s during speech). Off by default.
    TtsAmplitude {
        turn_id: u64,
        peak: f32,
        rms: f32,
        at: Timestamp,
    },

    // ---- MCP ------------------------------------------------------
    //
    // Only emitted when the `mcp` Cargo feature is on; the variants
    // compile unconditionally so downstream event handlers don't need
    // to cfg-gate their match arms. With MCP off, these never fire.
    //
    /// A configured MCP server finished its handshake and is ready.
    /// `tool_count` is the initial tool list size.
    McpServerConnected {
        server: String,
        tool_count: usize,
        at: Timestamp,
    },
    /// An MCP server connection dropped. `reason` is a best-available
    /// string (transport error, subprocess exit, voluntary shutdown).
    /// Tool calls targeting this server will surface as
    /// `McpDispatchFailed` until reconnect lands in M2.
    McpServerDisconnected {
        server: String,
        reason: String,
        at: Timestamp,
    },
    /// Server announced `notifications/tools/list_changed`; the
    /// registry has refreshed the cached list. `tool_count` is the new
    /// size. M2 actually wires the notification → refresh path; M1
    /// this variant exists but doesn't fire.
    McpToolsChanged {
        server: String,
        tool_count: usize,
        at: Timestamp,
    },
    /// Dispatcher started a tool call against an MCP server.
    McpDispatchStarted {
        turn_id: u64,
        call_id: String,
        server: String,
        tool: String,
        at: Timestamp,
    },
    /// Tool call completed successfully. `result_bytes` is the size
    /// of the response body submitted back as `Message::tool`.
    McpDispatchCompleted {
        turn_id: u64,
        call_id: String,
        server: String,
        tool: String,
        result_bytes: usize,
        duration_ms: u64,
        at: Timestamp,
    },
    /// Tool call failed (transport error, server error, timeout,
    /// tool-not-found, bad arguments). The `error` string is what
    /// the LLM will see as its `Message::tool { content: "error: ..." }`.
    McpDispatchFailed {
        turn_id: u64,
        call_id: String,
        /// Empty string when the failure was tool-not-found (no
        /// server owned the call).
        server: String,
        tool: String,
        error: String,
        duration_ms: u64,
        at: Timestamp,
    },
}

#[cfg(feature = "mcp")]
impl From<crate::mcp::McpEvent> for EngineEvent {
    fn from(me: crate::mcp::McpEvent) -> Self {
        use crate::mcp::McpEvent as E;
        match me {
            E::ServerConnected {
                server,
                tool_count,
                at,
            } => EngineEvent::McpServerConnected {
                server,
                tool_count,
                at: at.into(),
            },
            E::ServerDisconnected { server, reason, at } => EngineEvent::McpServerDisconnected {
                server,
                reason,
                at: at.into(),
            },
            E::ToolsChanged {
                server,
                tool_count,
                at,
            } => EngineEvent::McpToolsChanged {
                server,
                tool_count,
                at: at.into(),
            },
            E::DispatchStarted {
                turn_id,
                call_id,
                server,
                tool,
                at,
            } => EngineEvent::McpDispatchStarted {
                turn_id,
                call_id,
                server,
                tool,
                at: at.into(),
            },
            E::DispatchCompleted {
                turn_id,
                call_id,
                server,
                tool,
                result_bytes,
                duration,
                at,
            } => EngineEvent::McpDispatchCompleted {
                turn_id,
                call_id,
                server,
                tool,
                result_bytes,
                duration_ms: duration.as_millis() as u64,
                at: at.into(),
            },
            E::DispatchFailed {
                turn_id,
                call_id,
                server,
                tool,
                error,
                duration,
                at,
            } => EngineEvent::McpDispatchFailed {
                turn_id,
                call_id,
                server,
                tool,
                error,
                duration_ms: duration.as_millis() as u64,
                at: at.into(),
            },
        }
    }
}

impl From<PipelineEvent> for EngineEvent {
    fn from(pe: PipelineEvent) -> Self {
        match pe {
            PipelineEvent::SpeechProbability { value, at } => EngineEvent::SpeechProbability {
                value,
                at: at.into(),
            },
            PipelineEvent::SpeechStarted { at } => EngineEvent::SpeechStarted { at: at.into() },
            PipelineEvent::SpeechEnded { at } => EngineEvent::SpeechEnded { at: at.into() },
            PipelineEvent::PartialTranscript { text, at } => EngineEvent::PartialTranscript {
                text,
                at: at.into(),
            },
            PipelineEvent::FinalTranscript { text, at } => EngineEvent::FinalTranscript {
                text,
                at: at.into(),
            },
            PipelineEvent::LlmToken { text, at, turn_id } => EngineEvent::LlmToken {
                text,
                at: at.into(),
                turn_id,
            },
            PipelineEvent::LlmSentence { text, at, turn_id } => EngineEvent::LlmSentence {
                text,
                at: at.into(),
                turn_id,
            },
            PipelineEvent::LlmThinkingDelta { text, at, turn_id } => {
                EngineEvent::LlmThinkingDelta {
                    text,
                    at: at.into(),
                    turn_id,
                }
            }
            PipelineEvent::LlmToolCall { call, at, turn_id } => EngineEvent::LlmToolCall {
                call,
                at: at.into(),
                turn_id,
            },
            PipelineEvent::LlmFinished {
                at,
                turn_id,
                reason,
            } => EngineEvent::LlmFinished {
                at: at.into(),
                turn_id,
                reason,
            },
            PipelineEvent::TurnMetrics(m) => EngineEvent::TurnMetrics(m),
        }
    }
}

#[cfg(test)]
mod timestamp_tests {
    use super::*;
    use std::thread::sleep;
    use std::time::{Duration, Instant};

    #[test]
    fn from_instant_round_trips() {
        let inst = Instant::now();
        let ts: Timestamp = inst.into();
        assert_eq!(ts.as_instant(), inst);
        // `Deref` gives us access to `Instant` methods directly.
        let _ = ts.elapsed();
    }

    #[test]
    fn timestamps_are_ordered_like_instants() {
        // Derives `PartialOrd` + `Ord` so consumers can sort events.
        // Slight sleep to ensure the second timestamp is strictly
        // later even under wall-clock jitter.
        let a = Timestamp::now();
        sleep(Duration::from_millis(2));
        let b = Timestamp::now();
        assert!(a < b, "a={a:?} b={b:?}");
        let mut v = vec![b, a];
        v.sort();
        assert_eq!(v[0], a);
        assert_eq!(v[1], b);
    }

    #[test]
    fn deref_to_instant_enables_subtraction() {
        // Call-site ergonomics check: `ts_a.duration_since(*ts_b)`
        // works via `Deref<Target = Instant>`.
        let a = Instant::now();
        sleep(Duration::from_millis(1));
        let b: Timestamp = Instant::now().into();
        let d = b.duration_since(a);
        assert!(d >= Duration::from_millis(1));
    }
}

#[cfg(all(test, feature = "serde"))]
mod serde_tests {
    use super::*;
    use crate::engine::pipeline::direct::TurnMetrics;
    use crate::inference::traits::{FinishReason, ToolCall};
    use serde_json::{json, Value};
    use std::time::{Duration, Instant};

    /// Parse the JSON and strip the `at`/`*_at` wall-clock values so
    /// tests can assert on the SHAPE of the output without being
    /// flaky on timestamp comparisons. We assert separately that the
    /// timestamp key exists and is a positive integer.
    fn canonicalize(v: &mut Value) {
        match v {
            Value::Object(m) => {
                for (k, val) in m.iter_mut() {
                    if k == "at" || k.ends_with("_at") {
                        if let Value::Number(n) = val {
                            assert!(
                                n.as_u64().unwrap_or(0) > 0,
                                "{k} should be a positive unix-millis value"
                            );
                        } else {
                            panic!("{k} should serialize as a JSON number, got {val:?}");
                        }
                        *val = json!("<ts>");
                    } else {
                        canonicalize(val);
                    }
                }
            }
            Value::Array(a) => a.iter_mut().for_each(canonicalize),
            _ => {}
        }
    }

    fn to_canon_json<T: serde::Serialize>(t: &T) -> Value {
        let mut v = serde_json::to_value(t).expect("serialize");
        canonicalize(&mut v);
        v
    }

    #[test]
    fn speech_started_has_type_and_timestamp() {
        let ev = EngineEvent::SpeechStarted {
            at: Instant::now().into(),
        };
        assert_eq!(
            to_canon_json(&ev),
            json!({"type": "speech_started", "at": "<ts>"})
        );
    }

    #[test]
    fn llm_token_includes_text_and_turn_id() {
        let ev = EngineEvent::LlmToken {
            text: "hello".into(),
            at: Instant::now().into(),
            turn_id: 42,
        };
        assert_eq!(
            to_canon_json(&ev),
            json!({
                "type": "llm_token",
                "text": "hello",
                "turn_id": 42,
                "at": "<ts>",
            })
        );
    }

    #[test]
    fn llm_tool_call_serializes_nested_tool_call() {
        let ev = EngineEvent::LlmToolCall {
            call: ToolCall {
                call_id: "call_1".into(),
                name: "read_file".into(),
                arguments: r#"{"path":"/tmp/x"}"#.into(),
            },
            at: Instant::now().into(),
            turn_id: 1,
        };
        assert_eq!(
            to_canon_json(&ev),
            json!({
                "type": "llm_tool_call",
                "call": {
                    "call_id": "call_1",
                    "name": "read_file",
                    "arguments": r#"{"path":"/tmp/x"}"#,
                },
                "turn_id": 1,
                "at": "<ts>",
            })
        );
    }

    #[test]
    fn llm_finished_tags_finish_reason_variant() {
        let ev = EngineEvent::LlmFinished {
            at: Instant::now().into(),
            turn_id: 7,
            reason: FinishReason::MaxTokens,
        };
        assert_eq!(
            to_canon_json(&ev),
            json!({
                "type": "llm_finished",
                "turn_id": 7,
                "reason": {"type": "max_tokens"},
                "at": "<ts>",
            })
        );

        // `Error(String)` variant carries its payload as a newtype
        // field — verify via a second sample.
        let ev_err = EngineEvent::LlmFinished {
            at: Instant::now().into(),
            turn_id: 8,
            reason: FinishReason::Error("boom".into()),
        };
        let v = serde_json::to_value(&ev_err).unwrap();
        assert_eq!(v["reason"]["type"], "error");
        assert_eq!(v["reason"]["value"], "boom");
    }

    #[test]
    fn turn_metrics_durations_as_ms() {
        let ev = EngineEvent::TurnMetrics(TurnMetrics {
            turn_id: 1,
            speech_started_at: Instant::now().into(),
            speech_ended_at: Instant::now().into(),
            stt_final_latency: Duration::from_millis(120),
            llm_ttft: Some(Duration::from_millis(80)),
            llm_first_sentence: None,
            llm_total: Duration::from_millis(1500),
            speculation_hit: Some(true),
            finish_reason: Some(FinishReason::EndOfStream),
            prompt_tokens_reused: Some(1000),
            prompt_tokens_new: Some(15),
            mcp_dispatch_ms: None,
        });

        let v = serde_json::to_value(&ev).unwrap();
        assert_eq!(v["type"], "turn_metrics");
        assert_eq!(v["turn_id"], 1);
        assert_eq!(v["stt_final_latency_ms"], 120);
        assert_eq!(v["llm_ttft_ms"], 80);
        assert!(v["llm_first_sentence_ms"].is_null());
        assert_eq!(v["llm_total_ms"], 1500);
        assert_eq!(v["speculation_hit"], true);
        assert_eq!(v["finish_reason"]["type"], "end_of_stream");
        assert_eq!(v["prompt_tokens_reused"], 1000);
    }

    #[test]
    fn mcp_dispatch_completed_carries_all_fields() {
        let ev = EngineEvent::McpDispatchCompleted {
            turn_id: 3,
            call_id: "c1".into(),
            server: "filesystem".into(),
            tool: "read_file".into(),
            result_bytes: 512,
            duration_ms: 42,
            at: Instant::now().into(),
        };
        assert_eq!(
            to_canon_json(&ev),
            json!({
                "type": "mcp_dispatch_completed",
                "turn_id": 3,
                "call_id": "c1",
                "server": "filesystem",
                "tool": "read_file",
                "result_bytes": 512,
                "duration_ms": 42,
                "at": "<ts>",
            })
        );
    }

    /// Sanity: the `type` discriminant field covers every variant.
    /// Serializing any event must produce an object with a `type` key
    /// whose value is a non-empty snake_case string.
    #[test]
    fn every_variant_has_type_discriminant() {
        let samples: Vec<EngineEvent> = vec![
            EngineEvent::EngineStarted {
                at: Instant::now().into(),
            },
            EngineEvent::EngineStopped {
                at: Instant::now().into(),
            },
            EngineEvent::EngineError {
                message: "nope".into(),
                at: Instant::now().into(),
            },
            EngineEvent::SpeechProbability {
                value: 0.5,
                at: Instant::now().into(),
            },
            EngineEvent::SpeechStarted {
                at: Instant::now().into(),
            },
            EngineEvent::SpeechEnded {
                at: Instant::now().into(),
            },
            EngineEvent::PartialTranscript {
                text: "p".into(),
                at: Instant::now().into(),
            },
            EngineEvent::FinalTranscript {
                text: "f".into(),
                at: Instant::now().into(),
            },
            EngineEvent::TtsSynthesisStarted {
                turn_id: 1,
                sentence: "hi".into(),
                at: Instant::now().into(),
            },
            EngineEvent::TtsChunkReady {
                turn_id: 1,
                samples: 1,
                duration_ms: 1,
                at: Instant::now().into(),
            },
            EngineEvent::TtsSentenceCompleted {
                turn_id: 1,
                at: Instant::now().into(),
            },
            EngineEvent::TtsPlaybackStarted {
                turn_id: 1,
                at: Instant::now().into(),
            },
            EngineEvent::TtsPlaybackEnded {
                turn_id: 1,
                at: Instant::now().into(),
            },
            EngineEvent::TtsAmplitude {
                turn_id: 1,
                peak: 0.5,
                rms: 0.3,
                at: Instant::now().into(),
            },
            EngineEvent::EmotionCue {
                tag: "sigh".into(),
                turn_id: 1,
                at: Instant::now().into(),
            },
            EngineEvent::McpServerConnected {
                server: "s".into(),
                tool_count: 1,
                at: Instant::now().into(),
            },
        ];
        for ev in &samples {
            let v = serde_json::to_value(ev).unwrap();
            let t = v["type"].as_str().unwrap_or_default();
            assert!(!t.is_empty(), "every variant must tag `type`: {v:?}");
            assert_eq!(
                t,
                t.to_lowercase(),
                "type must be snake_case lowercase: {t}"
            );
        }
    }

    /// Regression guard: the `mcp` Cargo feature composes onto
    /// `serde` (see `core/Cargo.toml`), so enabling `mcp` alone must
    /// still produce serializable events. If someone later swaps
    /// `"serde"` back out of mcp's feature list, this test stops
    /// compiling — which is exactly the signal we want, since Tauri
    /// and Python FFI consumers rely on that transitive pull.
    #[cfg(feature = "mcp")]
    #[test]
    fn mcp_feature_transitively_serializes_mcp_variants() {
        let ev = EngineEvent::McpServerConnected {
            server: "filesystem".into(),
            tool_count: 3,
            at: Instant::now().into(),
        };
        let v = serde_json::to_value(&ev).expect("mcp feature should imply serde");
        assert_eq!(v["type"], "mcp_server_connected");
        assert_eq!(v["server"], "filesystem");
        assert_eq!(v["tool_count"], 3);
    }
}
