//! Compute target identifiers — what was actually allocated.
//!
//! `ComputeTargetId` is the post-allocation noun. It records what the
//! `ResourceAllocator` decided, in a shape that's stable across
//! drops/regrants and serialisable for telemetry (`Display` impl).
//!
//! Distinct from `TargetRequest` (preference.rs), which is what the
//! workload *asked for*. The mapping is many-to-one: an
//! `AnyGpu { min_vram_mb }` request resolves to a concrete
//! `CudaDevice { ordinal }` or `DirectMlAdapter { ordinal }` etc.

use crate::runtime::preference::AppleComputeUnits;
use std::fmt;

/// Identifies the real piece of compute backing an `Allocation`.
/// Cloneable so backends can stash a copy for telemetry.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub enum ComputeTargetId {
    /// A pinnable subset of CPU logical processors. Indexes into
    /// `HostInventory::cpu_topology`'s logical-CPU numbering.
    /// Empty `ids` is a hint-only allocation (Apple Silicon, where
    /// `thread_policy_set` is unenforceable).
    CpuCores { ids: Vec<usize>, hint_only: bool },
    /// `ordinal` is the CUDA device index. Matches `cudaDevice` /
    /// `CUDA_VISIBLE_DEVICES`.
    CudaDevice { ordinal: u32 },
    /// `ordinal` is the HIP device index.
    RocmDevice { ordinal: u32 },
    /// macOS Core ML. `compute_units` mirrors `MLComputeUnits`.
    AppleCoreML { compute_units: AppleComputeUnits },
    /// Windows DirectML. `ordinal` is the DXGI adapter index.
    DirectMlAdapter { ordinal: u32 },
    /// Intel OpenVINO device string ("CPU", "GPU.0", "NPU").
    OpenVinoDevice { name: String },
}

impl fmt::Display for ComputeTargetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CpuCores { ids, hint_only } => {
                let suffix = if *hint_only { " (hint-only)" } else { "" };
                write!(f, "cpu[{}]{}", join_ids(ids), suffix)
            }
            Self::CudaDevice { ordinal } => write!(f, "cuda:{ordinal}"),
            Self::RocmDevice { ordinal } => write!(f, "rocm:{ordinal}"),
            Self::AppleCoreML { compute_units } => write!(f, "coreml:{compute_units:?}"),
            Self::DirectMlAdapter { ordinal } => write!(f, "directml:{ordinal}"),
            Self::OpenVinoDevice { name } => write!(f, "openvino:{name}"),
        }
    }
}

fn join_ids(ids: &[usize]) -> String {
    if ids.is_empty() {
        return String::from("none");
    }
    // Compact contiguous runs: [0,1,2,3,7] → "0-3,7"
    let mut out = String::new();
    let mut start = ids[0];
    let mut prev = ids[0];
    for &id in &ids[1..] {
        if id == prev + 1 {
            prev = id;
            continue;
        }
        if !out.is_empty() {
            out.push(',');
        }
        if start == prev {
            out.push_str(&start.to_string());
        } else {
            out.push_str(&format!("{start}-{prev}"));
        }
        start = id;
        prev = id;
    }
    if !out.is_empty() {
        out.push(',');
    }
    if start == prev {
        out.push_str(&start.to_string());
    } else {
        out.push_str(&format!("{start}-{prev}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_compacts_contiguous_runs() {
        let id = ComputeTargetId::CpuCores {
            ids: vec![0, 1, 2, 3, 7],
            hint_only: false,
        };
        assert_eq!(format!("{id}"), "cpu[0-3,7]");
    }

    #[test]
    fn display_handles_singletons() {
        let id = ComputeTargetId::CpuCores {
            ids: vec![5],
            hint_only: false,
        };
        assert_eq!(format!("{id}"), "cpu[5]");
    }

    #[test]
    fn display_marks_hint_only() {
        let id = ComputeTargetId::CpuCores {
            ids: vec![0, 1],
            hint_only: true,
        };
        assert_eq!(format!("{id}"), "cpu[0-1] (hint-only)");
    }

    #[test]
    fn display_handles_empty_cpu() {
        let id = ComputeTargetId::CpuCores {
            ids: vec![],
            hint_only: true,
        };
        assert_eq!(format!("{id}"), "cpu[none] (hint-only)");
    }

    #[test]
    fn display_gpu_variants() {
        assert_eq!(
            format!("{}", ComputeTargetId::CudaDevice { ordinal: 0 }),
            "cuda:0"
        );
        assert_eq!(
            format!("{}", ComputeTargetId::DirectMlAdapter { ordinal: 1 }),
            "directml:1"
        );
        assert_eq!(
            format!(
                "{}",
                ComputeTargetId::OpenVinoDevice { name: "GPU.0".into() }
            ),
            "openvino:GPU.0"
        );
    }
}
