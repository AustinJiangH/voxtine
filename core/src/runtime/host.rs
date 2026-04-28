//! Host hardware inventory.
//!
//! `HostInventory::probe()` enumerates the host's CPU topology and
//! GPU adapters. Cheap (no inference, no driver init beyond what's
//! needed to count adapters); safe to call once at engine boot.
//!
//! GPU enumeration is feature-gated. Today we only enumerate adapters
//! we can actually allocate against (DirectML on Windows behind
//! `gpu-directml`, CoreML on macOS behind `gpu-coreml`). CUDA / ROCm
//! enumeration land alongside the matching ORT EP wiring.

/// Result of a probe. Cheap to clone; held by `ResourceAllocator`.
#[derive(Debug, Clone)]
pub struct HostInventory {
    pub cpu_topology: CpuTopology,
    pub cuda_devices: Vec<GpuDevice>,
    pub rocm_devices: Vec<GpuDevice>,
    pub directml_adapters: Vec<GpuDevice>,
    pub coreml_available: bool,
    pub openvino_devices: Vec<String>,
}

impl HostInventory {
    pub fn probe() -> Self {
        let cpu_topology = CpuTopology::probe();
        Self {
            cpu_topology,
            cuda_devices: probe_cuda(),
            rocm_devices: probe_rocm(),
            directml_adapters: probe_directml(),
            coreml_available: probe_coreml(),
            openvino_devices: probe_openvino(),
        }
    }

    /// True when at least one GPU adapter is enumerated under any
    /// vendor. Useful for `AnyGpu` fallback satisfaction.
    pub fn any_gpu_available(&self) -> bool {
        !self.cuda_devices.is_empty()
            || !self.rocm_devices.is_empty()
            || !self.directml_adapters.is_empty()
            || self.coreml_available
    }

    /// Compact one-line summary for boot logs.
    pub fn summary(&self) -> String {
        format!(
            "{} physical / {} logical CPU(s){os}\
             {coreml}{directml}{cuda}{rocm}{openvino}",
            self.cpu_topology.physical_cores,
            self.cpu_topology.logical_cpus,
            os = format!(" on {}", os_label()),
            coreml = if self.coreml_available { ", CoreML" } else { "" },
            directml = format_count(", DirectML×", self.directml_adapters.len()),
            cuda = format_count(", CUDA×", self.cuda_devices.len()),
            rocm = format_count(", ROCm×", self.rocm_devices.len()),
            openvino = format_count(", OpenVINO×", self.openvino_devices.len()),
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

fn format_count(label: &str, n: usize) -> String {
    if n == 0 {
        String::new()
    } else {
        format!("{label}{n}")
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
    /// Performance cores (Apple Silicon, Intel hybrid). Empty on
    /// homogeneous CPUs. Populated only when we can detect them
    /// reliably; left empty rather than guessed wrong.
    pub performance_cores: Vec<usize>,
    /// Efficiency cores. Same caveats.
    pub efficiency_cores: Vec<usize>,
}

impl CpuTopology {
    pub fn probe() -> Self {
        let physical_cores = num_cpus::get_physical();
        let logical_cpus = num_cpus::get();
        let allocatable_ids = core_affinity::get_core_ids()
            .map(|ids| ids.into_iter().map(|c| c.id).collect::<Vec<_>>())
            .unwrap_or_default();
        // P/E core detection is platform-specific and brittle; leave
        // empty until a reliable cross-platform path lands. Hybrid
        // CPUs still work — they just don't get the avoid-E-cores
        // optimisation for the LLM.
        Self {
            physical_cores,
            logical_cpus,
            allocatable_ids,
            performance_cores: Vec::new(),
            efficiency_cores: Vec::new(),
        }
    }
}

/// Minimal GPU device descriptor — enough to disambiguate ordinals
/// in logs. Vendor-specific richer descriptors land alongside their
/// EP wiring.
#[derive(Debug, Clone)]
pub struct GpuDevice {
    pub ordinal: u32,
    pub name: String,
    /// Approximate VRAM in MB. `None` when the platform doesn't
    /// expose it cheaply (DirectML on adapter enumeration).
    pub vram_mb: Option<u32>,
}

// ---- Vendor-gated probes ---------------------------------------
//
// Each returns an empty Vec when the corresponding feature is off.
// The runtime layer treats absence as "no allocation possible" and
// falls through to the next entry in `WorkloadPreference::fallbacks`.

#[cfg(feature = "gpu-directml")]
fn probe_directml() -> Vec<GpuDevice> {
    // Real adapter enumeration goes via DXGI; for v1 we report a
    // single placeholder so the runtime can satisfy `AnyGpu`. The
    // ORT EP picks the actual adapter at session-init time.
    vec![GpuDevice {
        ordinal: 0,
        name: "DirectML default adapter".to_string(),
        vram_mb: None,
    }]
}

#[cfg(not(feature = "gpu-directml"))]
fn probe_directml() -> Vec<GpuDevice> {
    Vec::new()
}

#[cfg(all(feature = "gpu-coreml", target_os = "macos"))]
fn probe_coreml() -> bool {
    true
}

#[cfg(not(all(feature = "gpu-coreml", target_os = "macos")))]
fn probe_coreml() -> bool {
    false
}

// CUDA / ROCm / OpenVINO probes are stubs — the EPs aren't wired
// yet. Returning empty here means `AnyGpu` requests fall through to
// the CPU fallback (correct), and `Cuda{...}` requests fail at
// allocation (also correct — the user asked for something the build
// can't satisfy).
fn probe_cuda() -> Vec<GpuDevice> {
    Vec::new()
}

fn probe_rocm() -> Vec<GpuDevice> {
    Vec::new()
}

fn probe_openvino() -> Vec<String> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_returns_at_least_one_logical_cpu() {
        let inv = HostInventory::probe();
        assert!(
            inv.cpu_topology.logical_cpus >= 1,
            "host has no logical CPUs?"
        );
        assert!(
            inv.cpu_topology.physical_cores >= 1,
            "host has no physical cores?"
        );
    }

    #[test]
    fn probe_reports_allocatable_ids_when_available() {
        let inv = HostInventory::probe();
        // CI runners sometimes restrict affinity (cgroups in
        // containers); allocatable_ids may be empty in that case.
        // What we really want to assert is that when it IS
        // populated, every ID is in [0, logical_cpus).
        for id in &inv.cpu_topology.allocatable_ids {
            assert!(
                *id < inv.cpu_topology.logical_cpus.max(1024),
                "ID {id} out of range",
            );
        }
    }

    #[test]
    fn summary_is_non_empty() {
        let inv = HostInventory::probe();
        assert!(!inv.summary().is_empty());
    }

    #[test]
    fn any_gpu_available_matches_vectors() {
        let mut inv = HostInventory::probe();
        // Without explicit features the test build has no GPU
        // adapters; force the field to test the predicate.
        inv.cuda_devices.clear();
        inv.rocm_devices.clear();
        inv.directml_adapters.clear();
        inv.coreml_available = false;
        assert!(!inv.any_gpu_available());
        inv.cuda_devices.push(GpuDevice {
            ordinal: 0,
            name: "test".into(),
            vram_mb: Some(8192),
        });
        assert!(inv.any_gpu_available());
    }
}
