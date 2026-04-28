//! Host hardware inventory — CPU only, post-cleanup.
//!
//! `HostInventory::probe()` enumerates the host's CPU topology.
//! Cheap (no inference, no driver init); safe to call once at engine
//! boot.
//!
//! GPU enumeration was removed alongside the cross-vendor ORT-EP
//! abstraction. CUDA / MLX backends discover their own devices
//! through their respective runtimes (CUDA driver API, MLX core).

#[derive(Debug, Clone)]
pub struct HostInventory {
    pub cpu_topology: CpuTopology,
}

impl HostInventory {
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
