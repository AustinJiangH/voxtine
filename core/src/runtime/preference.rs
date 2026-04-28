//! Workload preference + target request types.
//!
//! `WorkloadPreference` is what a backend asks the allocator for. The
//! allocator walks `fallbacks` in order and grants the first
//! satisfiable entry. `qos` is a hint for OS schedulers that support
//! QoS classes (macOS) and for future cross-workload prioritisation
//! (Phase V dynamic shift).

use std::path::PathBuf;
use std::time::Duration;

/// Identity of a workload, used in logs and to key per-workload
/// telemetry. Add a variant when a new backend type lands; `Denoise`
/// is reserved for the future RNNoise / DeepFilterNet path.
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

/// Latency-vs-throughput hint. Influences:
/// * macOS: maps to `dispatch_qos_class_t` on the backing thread pool.
/// * Phase V: per-workload priority during dynamic rebalance.
/// * Telemetry only on other platforms today.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum QosClass {
    /// User-perceptible latency dominates throughput. STT-final,
    /// TTS-streaming, the audio sink.
    Latency,
    /// Throughput dominates latency. LLM-prefill, batch STT.
    Throughput,
    /// Best-effort. Telemetry, background prerender.
    Background,
}

/// macOS Core ML compute-units selector. Mirrors `MLComputeUnits` —
/// kept in this module so `target.rs` and `preference.rs` can both
/// reference it without cyclic deps.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
pub enum AppleComputeUnits {
    CpuOnly,
    CpuAndGpu,
    /// macOS 13+. Lets the system schedule on the Neural Engine.
    CpuAndNeuralEngine,
    All,
}

/// What a backend would like to run on, in priority order. The
/// allocator picks the first entry it can satisfy against the
/// current `HostInventory`.
#[derive(Debug, Clone)]
pub struct WorkloadPreference {
    pub workload: WorkloadKind,
    pub qos: QosClass,
    /// First match wins. **Order is significant.** A common pattern:
    /// `[AnyGpu { min_vram_mb: 1024 }, DedicatedCpu { min: 2, prefer: 4 }]`
    /// = "GPU if available, else 2-4 CPU cores."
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

/// One option in the fallback chain. `PinnedCpu` and `DedicatedCpu`
/// are platform-agnostic; the per-vendor variants are escape hatches
/// that surface backend-specific tuning without polluting the generic
/// trait.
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
    /// other SharedCpu allocations." Phase V-friendly: workloads
    /// like LLM and TTS that have a "quiet" execution mode (or
    /// that natively serialise via the OS scheduler when only one
    /// is active) ask for all cores without depleting the
    /// disjoint-partition allocator. The contention story is
    /// handled by the workloads themselves via `RuntimeState`.
    SharedCpu { threads: usize },
    /// "I want the discrete GPU if there is one. Vendor doesn't
    /// matter to me." `min_vram_mb` is a coarse fitness check.
    AnyGpu { min_vram_mb: u32 },
    /// CUDA-specific. Gated; available only with the matching
    /// vendor feature. `ordinal: None` = pick the first capable
    /// device.
    Cuda {
        ordinal: Option<u32>,
        opts: CudaTargetOpts,
    },
    Rocm {
        ordinal: Option<u32>,
        opts: RocmTargetOpts,
    },
    DirectMl {
        ordinal: Option<u32>,
        opts: DmlTargetOpts,
    },
    AppleCoreML {
        units: AppleComputeUnits,
        opts: CoreMlOpts,
    },
    OpenVino {
        device: String,
        opts: OpenVinoOpts,
    },
}

// --- Vendor escape hatch structs ---------------------------------
// Kept Default + Clone + Debug. Fields are vendor-specific; users
// who don't care leave the defaults. Lives here (not behind feature
// gates) so the `TargetRequest` enum's variants are always present —
// the *capability* to satisfy the request is what's gated, not the
// type system. Cheap structs; zero-runtime-cost when unused.

#[derive(Debug, Clone, Default)]
pub struct CudaTargetOpts {
    /// Cap CUDA's helper threads. `None` = library default (often
    /// `num_cpus`).
    pub max_threads: Option<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct RocmTargetOpts {
    /// HIP CU mask on streams — bitmask selecting which compute
    /// units this allocation may use. `None` = no mask.
    pub cu_mask: Option<u64>,
}

#[derive(Debug, Clone, Default)]
pub struct DmlTargetOpts {
    /// DirectML doesn't support concurrent `Run()` on one session
    /// (microsoft/onnxruntime#22147). When `serialise_run` is true
    /// the runtime layer guarantees one session at a time hits the
    /// EP.
    pub serialise_run: bool,
}

#[derive(Debug, Clone, Default)]
pub struct CoreMlOpts {
    /// Path to a precompiled `.mlmodelc` to skip the just-in-time
    /// compile on first run. `None` = compile from `.mlmodel` on
    /// load (slower first call).
    pub precompiled_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Default)]
pub struct OpenVinoOpts {
    /// OpenVINO performance hint: "LATENCY" / "THROUGHPUT" /
    /// "CUMULATIVE_THROUGHPUT". Defaults to "LATENCY" when unset.
    pub performance_hint: Option<String>,
    pub inference_precision: Option<String>,
    pub config_dir: Option<PathBuf>,
    /// Reserved for future use.
    pub plugin_load_timeout: Option<Duration>,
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

    #[test]
    fn vendor_opts_have_defaults() {
        // Smoke: every vendor opts struct must default cleanly so
        // callers can write `Cuda { ordinal: None, opts: Default::default() }`.
        let _ = CudaTargetOpts::default();
        let _ = RocmTargetOpts::default();
        let _ = DmlTargetOpts::default();
        let _ = CoreMlOpts::default();
        let _ = OpenVinoOpts::default();
    }
}
