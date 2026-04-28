//! Workload preference + target request types.
//!
//! Post-cleanup: only CPU requests are real. The cross-vendor
//! `AnyGpu` / `Cuda` / `Rocm` / `DirectMl` / `AppleCoreML` /
//! `OpenVino` variants are gone — accelerated paths go through
//! per-target source trees, not this enum.

#[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
pub enum WorkloadKind {
    Vad,
    Stt,
    Llm,
    Tts,
    Denoise,
}

impl WorkloadKind {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Vad => "vad",
            Self::Stt => "stt",
            Self::Llm => "llm",
            Self::Tts => "tts",
            Self::Denoise => "denoise",
        }
    }
}

/// Latency-vs-throughput hint. macOS QoS classes consult it; other
/// platforms log only.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum QosClass {
    Latency,
    Throughput,
    Background,
}

#[derive(Debug, Clone)]
pub struct WorkloadPreference {
    pub workload: WorkloadKind,
    pub qos: QosClass,
    /// First match wins. **Order is significant.**
    pub fallbacks: Vec<TargetRequest>,
}

impl WorkloadPreference {
    /// Convenience: a workload that's CPU-only and small. VAD-class.
    pub fn pinned_cpu(workload: WorkloadKind, cores: usize) -> Self {
        Self {
            workload,
            qos: QosClass::Latency,
            fallbacks: vec![TargetRequest::PinnedCpu { cores }],
        }
    }
}

#[derive(Debug, Clone)]
pub enum TargetRequest {
    /// "I'm small, give me one core (or N) — pinned, exclusive."
    /// VAD, denoise, hot-path glue.
    PinnedCpu { cores: usize },
    /// "Bulk CPU work — at least `min` physical cores, `prefer` is
    /// the nice-to-have. Exclusive of other PinnedCpu /
    /// DedicatedCpu allocations."
    DedicatedCpu { min: usize, prefer: usize },
    /// "Give me a thread count to use, no pinning, share with
    /// other SharedCpu allocations." Workloads that pick their own
    /// thread strategy (LLM via llama.cpp `n_threads`, Kokoro /
    /// Whisper via `intra_op_threads`) ask for this.
    SharedCpu { threads: usize },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_cpu_helper_builds_single_fallback() {
        let pref = WorkloadPreference::pinned_cpu(WorkloadKind::Vad, 1);
        assert_eq!(pref.workload, WorkloadKind::Vad);
        assert_eq!(pref.qos, QosClass::Latency);
        assert_eq!(pref.fallbacks.len(), 1);
        match &pref.fallbacks[0] {
            TargetRequest::PinnedCpu { cores } => assert_eq!(*cores, 1),
            other => panic!("unexpected fallback variant: {other:?}"),
        }
    }

    #[test]
    fn workload_kind_names_round_trip() {
        for kind in [
            WorkloadKind::Vad,
            WorkloadKind::Stt,
            WorkloadKind::Llm,
            WorkloadKind::Tts,
            WorkloadKind::Denoise,
        ] {
            assert!(!kind.name().is_empty());
        }
    }
}
