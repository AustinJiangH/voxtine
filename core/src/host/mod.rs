//! Host hardware orchestration — probe the host, allocate CPU
//! partitions, pin thread pools.
//!
//! Renamed from `runtime/` to `host/` to disambiguate from
//! [`crate::inference::runtimes`] (the model-execution runtime layer
//! — llama.cpp / ONNX / future MLX). This module is **not** about
//! model runtimes; it's about the host machine's CPU topology and
//! how voxtine partitions it across the inference workloads.
//!
//! ## What lives here
//!
//! * [`HostInventory`] / [`CpuTopology`] — `probe()` enumerates the
//!   host's CPU topology (physical / logical cores, OS-allocatable
//!   IDs). Cheap, no driver init, safe to call once at engine boot.
//! * [`ResourceAllocator`] — given a host inventory + a per-workload
//!   [`WorkloadPreference`], hand out disjoint CPU slices so VAD,
//!   STT, LLM, and TTS don't fight each other for cores.
//! * [`PinnedThreadPool`] — the actual thread-pool primitive backing
//!   each [`Allocation`], with `core_affinity` pinning per OS.
//! * [`WorkloadPreference`] / [`TargetRequest`] / [`QosClass`] /
//!   [`WorkloadKind`] — the request types each [`crate::settings`]
//!   variant builds at engine-boot time.
//!
//! ## What used to live here
//!
//! Pre-cleanup: a cross-vendor hardware orchestration abstraction
//! with `HardwareProfile`, per-vendor target variants (DirectML /
//! CoreML / OpenVINO / CUDA / ROCm), profile-gated EP registration,
//! and dynamic shift across two Kokoro sessions. Removed once
//! voxtine scoped accelerated paths to CUDA on Windows/Linux NVIDIA
//! and MLX on macOS Apple Silicon — each lives in the relevant
//! [`crate::inference::runtimes`] module rather than behind a
//! shared abstraction (the two runtimes have nothing in common
//! worth abstracting).

pub mod allocation;
pub mod allocator;
pub mod preference;
pub mod target;

pub use allocation::{Allocation, PinnedThreadPool};
pub use allocator::{AllocationError, ResourceAllocator};
pub use preference::{QosClass, TargetRequest, WorkloadKind, WorkloadPreference};
pub use target::ComputeTargetId;

// ---------------------------------------------------------------------
// Host inventory — moved here from the previous `host.rs` sub-module
// during the runtime → host rename. Kept inline because there's no
// useful nesting beyond `HostInventory` / `CpuTopology` and
// `crate::host::host::HostInventory` was an awkward double-`host`
// import path.
// ---------------------------------------------------------------------

/// Snapshot of the host machine's CPU + OS-visible topology, plus
/// any os-specific labels the allocator wants to surface in logs.
#[derive(Debug, Clone)]
pub struct HostInventory {
    pub cpu_topology: CpuTopology,
}

impl HostInventory {
    /// Probe the host. Cheap; safe to call once at engine boot.
    /// GPU enumeration was removed alongside the cross-vendor
    /// ORT-EP abstraction — CUDA / MLX backends discover their own
    /// devices through their respective runtimes.
    pub fn probe() -> Self {
        Self {
            cpu_topology: CpuTopology::probe(),
        }
    }

    /// Compact one-line summary for boot logs.
    pub fn summary(&self) -> String {
        format!(
            "{} physical / {} logical CPU(s) on {}",
            self.cpu_topology.physical_cores,
            self.cpu_topology.logical_cpus,
            os_label(),
        )
    }
}

fn os_label() -> &'static str {
    if cfg!(target_os = "windows") {
        "Windows"
    } else if cfg!(target_os = "macos") {
        "macOS"
    } else if cfg!(target_os = "linux") {
        "Linux"
    } else {
        std::env::consts::OS
    }
}

/// CPU topology snapshot.
#[derive(Debug, Clone)]
pub struct CpuTopology {
    pub physical_cores: usize,
    pub logical_cpus: usize,
    /// Logical CPU IDs that `core_affinity` enumerates. Used as the
    /// allocation universe — the allocator only hands out IDs that
    /// the OS actually exposes (handles cases where a process is
    /// already pinned via cgroups / Job Object / taskset).
    pub allocatable_ids: Vec<usize>,
}

impl CpuTopology {
    pub fn probe() -> Self {
        let physical_cores = num_cpus::get_physical();
        let logical_cpus = num_cpus::get();
        let allocatable_ids = core_affinity::get_core_ids()
            .map(|ids| ids.into_iter().map(|c| c.id).collect::<Vec<_>>())
            .unwrap_or_default();
        Self {
            physical_cores,
            logical_cpus,
            allocatable_ids,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_returns_at_least_one_logical_cpu() {
        let inv = HostInventory::probe();
        assert!(inv.cpu_topology.logical_cpus >= 1);
        assert!(inv.cpu_topology.physical_cores >= 1);
    }

    #[test]
    fn summary_is_non_empty() {
        let inv = HostInventory::probe();
        assert!(!inv.summary().is_empty());
    }
}
