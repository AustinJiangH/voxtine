//! Wire-format helpers for serializing public event types.
//!
//! Gated on the `serde` feature — when off this module is empty and
//! consumers that try to serialize events get a clear compile error
//! ("`Serialize` is not implemented for `EngineEvent`").
//!
//! ## Timestamp semantics
//!
//! [`Timestamp`](crate::event::Timestamp) (which wraps `Instant`) is
//! serialized as an approximate unix-millis value captured via
//! [`std::time::SystemTime::now`] at **serialization time**. Typical
//! error: <1ms vs event emission. Plenty for driving UI like "bot
//! started speaking at 12:34:56"; NOT suitable for sub-ms latency
//! measurement — for that use the `Duration` fields on
//! [`crate::pipeline::TurnMetrics`], which are computed at the emit
//! site from monotonic `Instant`s and are exact.
//!
//! `Duration` fields are serialized as whole milliseconds (u64) so
//! JSON consumers don't have to pick apart a `{secs, nanos}` struct.
//! This matches the convention already used for `duration_ms` in
//! [`crate::event::EngineEvent::McpDispatchCompleted`] (which keeps
//! that explicit name even when serde is off).
//!
//! ## JSON shape
//!
//! Events use `#[serde(tag = "type", rename_all = "snake_case")]`:
//!
//! ```json
//! {"type": "speech_started", "at": 1735084800123}
//! {"type": "llm_token", "text": "hello", "at": 1735084800125, "turn_id": 42}
//! ```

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
