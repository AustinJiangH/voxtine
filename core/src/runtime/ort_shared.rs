//! Shared ORT environment.
//!
//! Two ORT-using workloads (Whisper STT + Kokoro TTS) running in
//! one process default to *one intra-op pool per session*. Both
//! pools spawn `num_physical_cores` threads, both pools allocate
//! through `BFCArena`, both pools' threads compete for the same
//! cores. The result is exactly the contention this runtime layer
//! exists to eliminate.
//!
//! ORT exposes the fix: `OrtEnv::CreateEnvWithGlobalThreadPools`
//! plus `SessionOptions::DisablePerSessionThreads`. Each session
//! reuses the env's intra-op pool. Documented at
//! https://onnxruntime.ai/docs/api/csharp/api/Microsoft.ML.OnnxRuntime.OrtThreadingOptions.html
//! and discussed at microsoft/onnxruntime#19703.
//!
//! ## Today
//!
//! The Rust `ort` 2.0-rc.12 crate's surface for the global-pool
//! environment is partial. We carry the abstraction (so backends
//! can be ready) but the actual session-builder integration in
//! `ort_ep::apply_allocation_to_session` is best-effort: it sets
//! `intra_threads(n)` per session today, so two sessions still get
//! two pools, but each pool is sized to the workload's allocation
//! and the affinity story still holds (each pool runs on its own
//! pinned cores via the surrounding `Allocation`).
//!
//! Promotion to true shared-pool lands when `ort` exposes the env-
//! level threading options (issue tracked upstream).

use std::sync::Arc;

/// Shared environment handle distributed via `Allocation::ort_env`.
/// Backends pass it to their session builder; the wiring code in
/// `ort_ep::apply_allocation_to_session` reads it.
///
/// Holds zero state today — placeholder for the eventual `OrtEnv`
/// shared with `DisablePerSessionThreads`. Per-session thread
/// counts are still applied via `Allocation::cpu_thread_count`,
/// which is sufficient to prevent oversubscription as long as the
/// pinning is in place.
pub struct OrtSharedEnv {
    /// Total intra-op threads allotted across all sessions sharing
    /// this env. The eventual `OrtThreadingOptions::set_global_intra_op_num_threads`
    /// call uses this.
    pub total_intra_op_threads: usize,
}

impl OrtSharedEnv {
    pub fn new(total_intra_op_threads: usize) -> Arc<Self> {
        Arc::new(Self {
            total_intra_op_threads: total_intra_op_threads.max(1),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_env_clamps_zero_to_one() {
        let env = OrtSharedEnv::new(0);
        assert_eq!(env.total_intra_op_threads, 1);
    }
}
