//! Wire-format helpers for serializing public event types.
//!
//! Gated on the `serde` feature — when off this module is empty and
//! consumers that try to serialize events get a clear compile error
//! ("`Serialize` is not implemented for `EngineEvent`").
//!
//! ## What lives here
//!
//! Serialization adapters that can't be expressed as `#[derive]`:
//! custom `Duration` → `u64` ms helpers consumed by `TurnMetrics`
//! fields. `Timestamp`'s `Serialize` impl lives on the type itself
//! (see [`crate::event::Timestamp`] — its doc comment has the full
//! precision contract).
//!
//! ## JSON shape
//!
//! `EngineEvent` is internally-tagged (`tag = "type"`) with
//! snake_case variants:
//!
//! ```json
//! {"type": "speech_started", "at": 1735084800123}
//! {"type": "llm_token", "text": "hello", "at": 1735084800125, "turn_id": 42}
//! ```
//!
//! `FinishReason` is adjacently-tagged (`tag = "type", content =
//! "value"`) because internally-tagged can't encode its
//! `Error(String)` variant.
//!
//! Durations serialize as whole milliseconds (`u64`) under renamed
//! keys (`llm_ttft_ms`, `llm_total_ms`, etc.) so JSON consumers
//! don't have to pick apart serde's default `{secs, nanos}` struct.

#![cfg(feature = "serde")]

use serde::Serializer;
use std::time::Duration;

/// Serialize a `Duration` as whole milliseconds (u64).
pub fn serialize_duration_as_ms<S: Serializer>(
    d: &Duration,
    s: S,
) -> Result<S::Ok, S::Error> {
    s.serialize_u64(d.as_millis() as u64)
}

/// Serialize `Option<Duration>` as `Option<u64>` millis.
pub fn serialize_opt_duration_as_ms<S: Serializer>(
    d: &Option<Duration>,
    s: S,
) -> Result<S::Ok, S::Error> {
    match d {
        Some(d) => s.serialize_some(&(d.as_millis() as u64)),
        None => s.serialize_none(),
    }
}
