//! Embedder-installable post-process hook between the LLM and TTS.
//!
//! When the pipeline emits an `LlmSentence` event, the event router
//! has historically run a small chain of fixed transforms on the
//! text before handing it to the synth worker (cue stripping,
//! whitespace normalisation, etc.). That fixed chain made sense
//! when there was exactly one consumer (voxtine) with one set of
//! preferences. With more embedders (voxmochi, future apps) each
//! wanting different rewrites — angle-bracket → square-bracket
//! tag remap, markdown stripping, character-voice substitution —
//! voxtine-core's job collapses to "give the embedder a single
//! place to plug in" and stay out of the policy decisions.
//!
//! That place is this module.
//!
//! # Where it runs
//!
//! ```text
//! LlmSentence (raw)
//!    │
//!    ▼  text_processor::process(text, ctx)   ← embedder's hook
//!    │
//!    ▼  SynthRequest::Synthesize             ← handed to synth worker
//!    │
//!    ▼  Turbo::run_once
//!    │   ├─ normalize_paralinguistic_tags    ← engine-internal
//!    │   └─ punc_norm + encode_text
//!    │
//!    ▼  model
//! ```
//!
//! Runs on the event-router task, synchronously, after partial /
//! token / thinking events have been logged but before the synth
//! `try_send`. Keep the hook cheap — it's not on the audio hot path
//! but it is the path latency to first audio in a turn.
//!
//! # What goes here vs. inside the engine
//!
//! Engine-internal text transforms (Chatterbox-Turbo's paralinguistic
//! tag normaliser, Kokoro's phoneme prep) are model-specific and stay
//! inside the architecture impl. They run after this hook. The
//! hook covers cross-engine, embedder-specific concerns:
//!
//! * Cue parsing (e.g. `(sigh)` round parens → `EmotionCue` events
//!   for an avatar layer). voxtine-core ships `cue_parser::split_cues`
//!   as a pub helper for hooks that want this; the auto-fire used to
//!   live in the router and is now the embedder's responsibility.
//! * Tag-syntax remaps (`<laugh>` → `[laugh]`, `**word**` → `word`).
//! * Unicode normalisation, PII masking, custom abbreviation
//!   expansion, etc.
//!
//! # Safety / context access
//!
//! The hook receives a [`ProcessorCtx`] with the live broadcast
//! sender so it can fire arbitrary [`EngineEvent`]s as a side
//! effect — that's how embedders re-create the previous "auto fire
//! `EmotionCue`" behaviour: parse the cues themselves, send the
//! events, return the cleaned text. No extra channels, no extra
//! tasks.
//!
//! `turn_id` lets emitted events stamp themselves correctly so a
//! consumer can correlate hook-emitted events with the LlmSentence
//! that produced them.

use crate::event::EngineEvent;
use tokio::sync::broadcast;

/// Per-call context passed to [`SynthTextProcessor::process`]. Lives
/// for one invocation; the hook should not retain it.
pub struct ProcessorCtx<'a> {
    /// Engine event broadcast — the same channel
    /// [`crate::RunningEngine::subscribe`] hands subscribers. The
    /// hook can `send` any [`EngineEvent`] variant here as a side
    /// effect (e.g. firing
    /// [`EngineEvent::EmotionCue`](crate::event::EngineEvent::EmotionCue)
    /// after parsing `(...)` cues out of the text).
    ///
    /// `send` errors when there are zero subscribers; treat that as
    /// expected (no UI / handler is listening) rather than a hook
    /// failure. `let _ = ctx.broadcast.send(...)` is the right
    /// pattern.
    pub broadcast: &'a broadcast::Sender<EngineEvent>,
    /// Turn id of the `LlmSentence` that triggered this call. Use it
    /// to stamp emitted events so consumers can correlate them with
    /// the originating sentence.
    pub turn_id: u64,
}

/// Hook signature for the LLM → TTS post-processor. Implemented by a
/// blanket impl over closures so embedders pass plain
/// `|text, ctx| { … }` callbacks; structs can implement directly when
/// they need to hold persistent state across invocations.
///
/// Returns the text the synth worker should tokenise. Identity (return
/// the input unchanged) is a no-op move — the underlying `String` is
/// passed through.
pub trait SynthTextProcessor: Send + Sync + 'static {
    fn process(&self, text: String, ctx: ProcessorCtx<'_>) -> String;
}

impl<F> SynthTextProcessor for F
where
    F: Fn(String, ProcessorCtx<'_>) -> String + Send + Sync + 'static,
{
    fn process(&self, text: String, ctx: ProcessorCtx<'_>) -> String {
        self(text, ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    /// A struct impl exercises the non-closure path to make sure the
    /// trait stays dyn-compatible (we store `Arc<dyn SynthTextProcessor>`
    /// on the engine core, not a generic).
    struct Counter {
        seen: Arc<AtomicUsize>,
    }
    impl SynthTextProcessor for Counter {
        fn process(&self, text: String, _ctx: ProcessorCtx<'_>) -> String {
            self.seen.fetch_add(1, Ordering::SeqCst);
            text
        }
    }

    #[test]
    fn closure_blanket_impl_routes_through() {
        let (tx, _rx) = broadcast::channel::<EngineEvent>(8);
        let f: Box<dyn SynthTextProcessor> =
            Box::new(|t: String, _ctx: ProcessorCtx<'_>| t.replace('<', "[").replace('>', "]"));
        let ctx = ProcessorCtx {
            broadcast: &tx,
            turn_id: 7,
        };
        assert_eq!(
            f.process("<laugh> hi".into(), ctx),
            "[laugh] hi",
        );
    }

    #[test]
    fn struct_impl_is_object_safe() {
        // Boxing a non-closure impl into a `dyn` reference fails to
        // compile if the trait is not object-safe. This test asserts
        // that property at compile time; runtime is just a sanity
        // check.
        let seen = Arc::new(AtomicUsize::new(0));
        let p: Box<dyn SynthTextProcessor> = Box::new(Counter {
            seen: seen.clone(),
        });
        let (tx, _rx) = broadcast::channel::<EngineEvent>(8);
        let ctx = ProcessorCtx {
            broadcast: &tx,
            turn_id: 1,
        };
        let out = p.process("Hello".into(), ctx);
        assert_eq!(out, "Hello");
        assert_eq!(seen.load(Ordering::SeqCst), 1);
    }
}
