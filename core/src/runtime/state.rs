//! Live runtime state — read by workloads to decide between fast
//! and quiet execution paths.
//!
//! Phase V's hard constraint: ORT sessions can't change their
//! `intra_op_num_threads` after construction. So we can't "shift
//! cores" mid-run on a single session. The workable substitute is
//! to build TWO sessions per workload — one fast (full thread
//! count, used when the workload is alone), one quiet (1 thread,
//! used when other workloads are contending) — and pick at dispatch
//! time. This struct carries the picking signal.
//!
//! Owned by the engine, shared via Arc with the workloads that
//! care. Read frequently (per-clause synth call); write rarely
//! (per LLM turn boundary). `AtomicBool` is sufficient.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Debug, Default)]
pub struct RuntimeState {
    /// True when the LLM is currently generating tokens. Workloads
    /// that have a "quiet" execution mode (today: Kokoro TTS via
    /// its second small-thread session) check this and pick the
    /// quiet path so they don't fight llama.cpp's worker threads
    /// for L2/L3 cache.
    ///
    /// Set on `LlmTurnStarted` (or equivalent), cleared on
    /// `LlmTurnFinished`. Off by default — when no event stream is
    /// wired (mock LLM, tests), workloads always pick the fast path.
    llm_busy: AtomicBool,
}

impl RuntimeState {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn llm_busy(&self) -> bool {
        self.llm_busy.load(Ordering::Acquire)
    }

    pub fn set_llm_busy(&self, busy: bool) {
        self.llm_busy.store(busy, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_not_busy() {
        let s = RuntimeState::new();
        assert!(!s.llm_busy());
    }

    #[test]
    fn set_and_get_round_trip() {
        let s = RuntimeState::new();
        s.set_llm_busy(true);
        assert!(s.llm_busy());
        s.set_llm_busy(false);
        assert!(!s.llm_busy());
    }
}
