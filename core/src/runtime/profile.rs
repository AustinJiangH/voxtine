//! Per-device hardware profile.
//!
//! `HardwareProfile` is the extension point for per-machine quirks
//! and tuning. The runtime layer detects what the host has
//! ([`HostInventory`]) and asks for a `HardwareProfile` — the profile
//! decides things like:
//!
//! * which ORT EPs to register (DirectML on Windows + DX12, CoreML
//!   on macOS, OpenVINO on Intel iGPU, none on cloud-rendered
//!   remote-desktop adapter, …)
//! * per-EP session-option tweaks (DML requires `memory_pattern=false`)
//! * thread-count caps tuned to physical cores, not logical
//! * known-bad-driver bailouts (refuse DML on a Surface Pro 8 with a
//!   driver below the validated floor, fall back to CPU + warn)
//! * vendor-specific environment variables (`OPENVINO_LIB_PATH`,
//!   `HIP_VISIBLE_DEVICES`, …)
//!
//! ## Adding a new device
//!
//! Implement `HardwareProfile` for the new device class, register
//! it in `HardwareProfile::detect`, and add a doc-comment block here
//! summarising what it does. Keep the trait shape minimal — the goal
//! is "drop-in per-device" not "rewrite the engine".
//!
//! ## Today's profiles
//!
//! * [`SurfaceProIntelXe`] — Surface Pro 8 / 9 / 10 with Tiger Lake
//!   or later Iris Xe iGPU. DirectML EP requires
//!   `memory_pattern=false` (handled by `ort_ep` globally) and is
//!   currently flagged for Whisper-only opt-in pending the
//!   QDQ-on-DML hazard for Kokoro.
//! * [`AppleSilicon`] — M1/M2/M3 macOS. CoreML preferred, MLX path
//!   pending the stub at `core/src/inference/tts/kokoro_mlx.rs`.
//! * [`NvidiaCudaDesktop`] — Workstation with discrete NVIDIA. CUDA
//!   EP for ORT-using sessions; llama.cpp uses its own CUDA build.
//!   Stub today; lands when the CUDA EP is wired.
//! * [`GenericCpu`] — fallback for anything else. CPU-only, thread
//!   counts capped to physical cores.

use crate::runtime::host::HostInventory;

/// Per-device tuning hooks. The runtime layer calls these at engine
/// boot to let the profile shape allocation and EP behaviour for
/// the specific machine voixtin is running on.
pub trait HardwareProfile: Send + Sync {
    /// Short identifier for logs / telemetry. Lowercase, dotted.
    fn id(&self) -> &'static str;

    /// True when this profile thinks DirectML EP is safe to register
    /// in general. Default: true on Windows when DirectML adapters
    /// are present. Profiles override to refuse DML on known-bad
    /// driver versions or hardware. Per-workload gates
    /// (`allow_directml_for_*`) ride on top of this.
    fn allow_directml_ep(&self, host: &HostInventory) -> bool {
        cfg!(target_os = "windows") && !host.directml_adapters.is_empty()
    }

    /// Whether to register DirectML for the **STT** workload.
    /// Defaults to `allow_directml_ep` — i.e. if DML is allowed at
    /// all on this profile, STT can use it. Profiles override to
    /// block specific workloads (e.g. SurfaceProIntelXe blocks both
    /// STT and TTS today pending DML fixes).
    fn allow_directml_for_stt(&self, host: &HostInventory) -> bool {
        self.allow_directml_ep(host)
    }

    /// Whether to register DirectML for the **TTS** workload. Same
    /// shape as `allow_directml_for_stt`. Default: enabled iff DML
    /// is allowed on this profile at all. Conservative profiles
    /// (Surface) block this until the QDQ-quantised Kokoro graph
    /// is proven safe on the user's specific GPU + driver.
    fn allow_directml_for_tts(&self, host: &HostInventory) -> bool {
        self.allow_directml_ep(host)
    }

    /// Whether to register CoreML EP. Default: macOS only.
    fn allow_coreml_ep(&self, host: &HostInventory) -> bool {
        let _ = host;
        cfg!(target_os = "macos")
    }

    /// Cap on threads handed to a CPU-bound workload.
    /// `requested` is what the workload asked for; the profile may
    /// shrink it (e.g. cap at physical cores rather than logical).
    fn cap_cpu_threads(&self, host: &HostInventory, requested: usize) -> usize {
        // Default: cap at physical cores. Hyperthreading rarely
        // helps ML workloads (cache-bound, vector-bound) and often
        // hurts (two HT threads on one physical core fighting for
        // execution ports). llama.cpp's docs are explicit about this.
        requested.min(host.cpu_topology.physical_cores).max(1)
    }
}

/// Default profile for hardware we don't have a specific entry for.
/// Conservative: trust the inventory's defaults.
pub struct GenericCpu;

impl HardwareProfile for GenericCpu {
    fn id(&self) -> &'static str {
        "generic.cpu"
    }
}

/// Surface Pro 8 / 9 / 10 with Tiger Lake (or later) Intel Iris Xe
/// iGPU.
///
/// **DirectML EP is disabled by default** on this profile. Empirical
/// finding: even with `with_memory_pattern(false)` (Microsoft's
/// documented requirement for the DML EP), session commit on the
/// int8 Whisper encoder still segfaults with `STATUS_ACCESS_VIOLATION`
/// on Iris Xe Gen 12 LP. The QDQ-quantised graphs both Whisper and
/// Kokoro use are documented as a DML hazard
/// (microsoft/onnxruntime#10267), and this profile's hardware
/// reproduces it reliably.
///
/// Override per workload by setting the env vars
/// `VOIXTIN_FORCE_DML_STT=1` / `VOIXTIN_FORCE_DML_TTS=1` — useful
/// for testing when a future ORT / driver / DML version might fix
/// the underlying issue.
///
/// CPU thread count is capped at physical cores (4 on Tiger Lake
/// i7-1185G7) so hyperthreading doesn't make ORT thrash.
pub struct SurfaceProIntelXe;

impl HardwareProfile for SurfaceProIntelXe {
    fn id(&self) -> &'static str {
        "surface-pro.intel-xe"
    }
    fn allow_directml_for_stt(&self, _host: &HostInventory) -> bool {
        // Disabled by default; opt in to test future fixes.
        std::env::var("VOIXTIN_FORCE_DML_STT").ok().as_deref() == Some("1")
    }
    fn allow_directml_for_tts(&self, _host: &HostInventory) -> bool {
        std::env::var("VOIXTIN_FORCE_DML_TTS").ok().as_deref() == Some("1")
    }
}

/// Apple Silicon M-series. CoreML EP for ORT-using workloads;
/// llama.cpp uses Metal directly via `n_gpu_layers=99`.
pub struct AppleSilicon;

impl HardwareProfile for AppleSilicon {
    fn id(&self) -> &'static str {
        "apple.silicon"
    }
    fn allow_directml_ep(&self, _host: &HostInventory) -> bool {
        false
    }
    fn allow_coreml_ep(&self, _host: &HostInventory) -> bool {
        true
    }
}

/// Workstation with NVIDIA discrete GPU. Stub until the CUDA EP is
/// wired; today it falls through to `GenericCpu` behaviour for
/// thread caps.
pub struct NvidiaCudaDesktop;

impl HardwareProfile for NvidiaCudaDesktop {
    fn id(&self) -> &'static str {
        "nvidia.cuda-desktop"
    }
}

/// Detect the right `HardwareProfile` for the host. Returns a
/// boxed trait object so the runtime can hold one without knowing
/// the concrete type.
///
/// Detection logic is intentionally narrow today — only Surface
/// Pro on Tiger Lake / Alder Lake gets a specific profile, because
/// that's the box we have evidence for. Other machines fall through
/// to `GenericCpu`, which is fine. Add a profile when a real
/// machine hits a real bug that needs special handling — not
/// preemptively.
pub fn detect(host: &HostInventory) -> Box<dyn HardwareProfile> {
    if cfg!(target_os = "macos") {
        return Box::new(AppleSilicon);
    }
    if cfg!(target_os = "windows") {
        // Heuristic: Iris Xe iGPU on a 4-core CPU = Surface Pro
        // class machine. Future work: probe DXGI for adapter name
        // and detect "Iris Xe Graphics" / "Surface" SKU explicitly.
        if host.cpu_topology.physical_cores <= 4 && !host.directml_adapters.is_empty() {
            return Box::new(SurfaceProIntelXe);
        }
    }
    Box::new(GenericCpu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::host::CpuTopology;

    fn host(physical: usize, logical: usize) -> HostInventory {
        HostInventory {
            cpu_topology: CpuTopology {
                physical_cores: physical,
                logical_cpus: logical,
                allocatable_ids: (0..logical).collect(),
                performance_cores: Vec::new(),
                efficiency_cores: Vec::new(),
            },
            cuda_devices: Vec::new(),
            rocm_devices: Vec::new(),
            directml_adapters: Vec::new(),
            coreml_available: false,
            openvino_devices: Vec::new(),
        }
    }

    #[test]
    fn generic_caps_threads_at_physical_cores() {
        let p = GenericCpu;
        let h = host(4, 8);
        assert_eq!(p.cap_cpu_threads(&h, 16), 4);
        assert_eq!(p.cap_cpu_threads(&h, 8), 4);
        assert_eq!(p.cap_cpu_threads(&h, 2), 2);
        assert_eq!(p.cap_cpu_threads(&h, 0), 1);
    }

    #[test]
    fn surface_profile_blocks_dml_for_tts() {
        let p = SurfaceProIntelXe;
        let h = host(4, 8);
        assert!(!p.allow_directml_for_tts(&h));
    }

    #[test]
    fn apple_silicon_disables_directml() {
        let p = AppleSilicon;
        let h = host(8, 8);
        assert!(!p.allow_directml_ep(&h));
        assert!(p.allow_coreml_ep(&h));
    }

    #[test]
    fn detect_returns_some_profile_on_every_host() {
        // We don't actually probe — `detect` looks at cfg! flags
        // and the inventory shape. Verify that on this build's OS
        // the call succeeds and returns a non-empty id.
        let h = host(4, 8);
        let p = detect(&h);
        assert!(!p.id().is_empty());
    }
}
