//! Barge-in coordination.
//!
//! When the user starts speaking while the bot is mid-response, the system
//! must (1) abort the LLM's token stream and (2) flush any audio queued for
//! playback. This module owns the shared signal that downstream components
//! poll, and a registry of "flushable" sinks (TTS playback buffer, etc.).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Anything that owns audio queued for playback can register a flush hook.
pub trait Flushable: Send + Sync {
    fn flush(&self);
}

/// Shared, cheap-to-clone barge-in controller. Hand a clone to each producer
/// (LLM generator, TTS synthesiser) and a clone to the VAD task that triggers
/// on `SpeechStarted`.
#[derive(Clone)]
pub struct BargeInController {
    inner: Arc<Inner>,
}

struct Inner {
    /// Set to `true` whenever a barge-in is in progress. Producers should
    /// poll this on every loop iteration and stop work immediately.
    /// Held as `Arc<AtomicBool>` so it can be shared with APIs (like the LLM
    /// trait) that take an `Arc<AtomicBool>` directly.
    aborted: Arc<AtomicBool>,
    /// Monotonically increasing id for the current generation. Bump on every
    /// `reset_for_new_generation()` so stale events from a prior generation
    /// can be filtered.
    generation: AtomicU64,
    /// Sinks that hold queued audio and need to be flushed on barge-in.
    flushables: Mutex<Vec<Arc<dyn Flushable>>>,
}

impl BargeInController {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Inner {
                aborted: Arc::new(AtomicBool::new(false)),
                generation: AtomicU64::new(0),
                flushables: Mutex::new(Vec::new()),
            }),
        }
    }

    /// Shared abort flag — pass to LLM generators (or any producer) that wants
    /// to poll a single `Arc<AtomicBool>`. All clones reference the same atom.
    pub fn abort_flag(&self) -> Arc<AtomicBool> {
        self.inner.aborted.clone()
    }

    /// Whether a barge-in is currently active. Uses Acquire so a reader
    /// that observes `true` also observes every write made by the thread
    /// that called `trigger()`.
    pub fn is_aborted(&self) -> bool {
        self.inner.aborted.load(Ordering::Acquire)
    }

    /// Current generation id. Uses Acquire so that a reader who observes
    /// the bumped generation also observes every write made before the
    /// `trigger()` / `reset_for_new_generation()` that bumped it — in
    /// particular the TTS worker's `synth_barge.generation() != turn_id`
    /// check, and the speculation forwarder's `turn_id_slot` load that
    /// follows a `commit_flag` Acquire.
    pub fn generation(&self) -> u64 {
        self.inner.generation.load(Ordering::Acquire)
    }

    /// Register a sink to be flushed on barge-in.
    pub fn register_flushable(&self, sink: Arc<dyn Flushable>) {
        if let Ok(mut sinks) = self.inner.flushables.lock() {
            sinks.push(sink);
        }
    }

    /// Trigger a barge-in: set the abort flag, bump the generation id so
    /// any in-flight producer's events become stale, and flush all sinks.
    ///
    /// Uses Release on both the abort store and the generation bump so
    /// readers on other threads (TTS worker, LLM forwarder) see a
    /// consistent before-barge / after-barge view.
    pub fn trigger(&self) {
        self.inner.aborted.store(true, Ordering::Release);
        self.inner.generation.fetch_add(1, Ordering::Release);
        if let Ok(sinks) = self.inner.flushables.lock() {
            for sink in sinks.iter() {
                sink.flush();
            }
        }
    }

    /// Begin a new generation: clears abort flag and bumps generation id.
    /// Returns the new generation id, which producers should attach to events.
    ///
    /// Does NOT flush registered sinks — that's `trigger`'s job. The normal
    /// flow is `trigger()` on `SpeechStarted` (aborts + flushes), then
    /// `reset_for_new_generation()` at the start of the next bot response
    /// (clears abort so the new generation can run). By the time reset is
    /// called, sinks have already been flushed.
    ///
    /// Release on the generation bump — same rationale as `trigger()`. The
    /// TTS worker's per-frame `barge.generation() != req.turn_id` check is
    /// a cross-thread synchronisation point and Relaxed was not sufficient
    /// to guarantee visibility ordering vs the pipeline task that
    /// published the new turn_id.
    pub fn reset_for_new_generation(&self) -> u64 {
        self.inner.aborted.store(false, Ordering::Release);
        self.inner.generation.fetch_add(1, Ordering::Release) + 1
    }
}

impl Default for BargeInController {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    struct CountingSink(Arc<AtomicU32>);
    impl Flushable for CountingSink {
        fn flush(&self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn trigger_sets_abort_and_flushes_sinks() {
        let controller = BargeInController::new();
        let counter = Arc::new(AtomicU32::new(0));
        controller.register_flushable(Arc::new(CountingSink(counter.clone())));

        assert!(!controller.is_aborted());
        controller.trigger();
        assert!(controller.is_aborted());
        assert_eq!(counter.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn trigger_bumps_generation_so_stale_events_are_detectable() {
        let controller = BargeInController::new();
        let g0 = controller.generation();
        controller.trigger();
        assert_eq!(controller.generation(), g0 + 1);
    }

    #[test]
    fn reset_clears_abort_and_bumps_generation() {
        let controller = BargeInController::new();
        let g0 = controller.generation();
        // trigger + reset is the normal flow between turns.
        controller.trigger(); // generation -> g0 + 1
        let g1 = controller.reset_for_new_generation(); // generation -> g0 + 2
        assert!(!controller.is_aborted());
        assert_eq!(g1, g0 + 2);
    }
}
