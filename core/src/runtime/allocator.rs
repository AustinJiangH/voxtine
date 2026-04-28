//! Resource allocator — hands out non-overlapping CPU core sets and
//! GPU handles to workloads. One per `Engine`.
//!
//! Algorithm (Phase II — static partition):
//!
//! 1. Collect all four backend preferences before allocating any.
//!    This lets us check feasibility (do the requested cores fit?
//!    is there enough VRAM for `AnyGpu`?) and report a single,
//!    actionable error if the host can't satisfy the load.
//! 2. Walk preferences in priority order: VAD > STT > LLM > TTS.
//!    VAD is tiny and hot; pin it first so the LLM doesn't accidentally
//!    grab the cores VAD needs. LLM gets the bulk allocation. TTS
//!    gets what's left — Phase F's clause flush makes TTS the most
//!    sensitive to per-clause synth time, so giving it the last bite
//!    is a deliberate tradeoff (LLM throughput dominates the
//!    end-to-end turn budget).
//! 3. For each preference, walk `fallbacks` in order; first
//!    satisfiable entry wins. CPU requests come out of a free-cores
//!    pool tracked by the allocator. GPU requests check
//!    `HostInventory` and may refuse if the EP isn't built into
//!    this binary.
//! 4. Build the shared `OrtSharedEnv` lazily — the first ORT-using
//!    workload to land triggers it; sized to the sum of allotted
//!    ORT-CPU threads so the global pool can still oversubscribe
//!    across sessions if individual sessions ask for more than they
//!    actually use.
//!
//! Drop on the returned `Allocation` returns the cores. Reallocation
//! (Phase V) reuses this same path — the allocator just rebuilds
//! preferences against current free state.

use crate::runtime::allocation::{Allocation, AllocationGuard, PinnedThreadPool};
use crate::runtime::host::HostInventory;
use crate::runtime::ort_shared::OrtSharedEnv;
use crate::runtime::preference::{
    AppleComputeUnits, QosClass, TargetRequest, WorkloadKind, WorkloadPreference,
};
use crate::runtime::target::ComputeTargetId;
use std::sync::{Arc, Mutex};

/// Why an allocation failed. Surfaced to callers so they can either
/// fall back to a CPU-only build or log a clear error.
#[derive(Debug, thiserror::Error)]
pub enum AllocationError {
    #[error(
        "no fallback in `WorkloadPreference` could be satisfied — \
         host has {available} allocatable CPU(s) and the requested \
         GPU paths aren't built into this binary"
    )]
    Unsatisfiable { available: usize },
    #[error(
        "CPU partition exhausted: workload {workload:?} asked for {requested} core(s) \
         but only {free} are still free"
    )]
    CoreExhaustion {
        workload: WorkloadKind,
        requested: usize,
        free: usize,
    },
    #[error("internal allocator error: {0}")]
    Internal(String),
}

/// One per `Engine`. Cheap to construct (just stashes the inventory
/// + initial free-cores set). Allocations are RAII — drop returns
/// cores to the free pool.
pub struct ResourceAllocator {
    inventory: HostInventory,
    /// Per-machine profile that gates per-workload EP eligibility
    /// (e.g. "this Surface Pro 8 is allergic to DirectML for both
    /// STT and TTS, fall back to CPU"). Defaults to `GenericCpu`
    /// when the constructor isn't given one.
    profile: Box<dyn crate::runtime::HardwareProfile>,
    state: Arc<Mutex<AllocatorState>>,
}

struct AllocatorState {
    /// CPU IDs not yet handed out. Initialised from
    /// `HostInventory::cpu_topology::allocatable_ids`.
    free_cores: Vec<usize>,
    /// Sum of intra-op thread counts handed to ORT-CPU workloads —
    /// drives the eventual shared env sizing.
    ort_cpu_thread_total: usize,
    /// The shared ORT env, built lazily.
    ort_env: Option<Arc<OrtSharedEnv>>,
}

impl ResourceAllocator {
    pub fn new(inventory: HostInventory) -> Self {
        Self::with_profile(inventory, Box::new(crate::runtime::GenericCpu))
    }

    /// Construct with a specific `HardwareProfile`. Use this from
    /// `EngineConfig::build_direct` so the profile detected at boot
    /// gates per-workload EP eligibility.
    pub fn with_profile(
        inventory: HostInventory,
        profile: Box<dyn crate::runtime::HardwareProfile>,
    ) -> Self {
        let free_cores = inventory.cpu_topology.allocatable_ids.clone();
        Self {
            inventory,
            profile,
            state: Arc::new(Mutex::new(AllocatorState {
                free_cores,
                ort_cpu_thread_total: 0,
                ort_env: None,
            })),
        }
    }

    pub fn inventory(&self) -> &HostInventory {
        &self.inventory
    }

    /// Number of cores still in the free pool. Useful for tests
    /// and for dynamic-shift telemetry (Phase V).
    pub fn free_cpu_count(&self) -> usize {
        self.state.lock().map(|s| s.free_cores.len()).unwrap_or(0)
    }

    /// Try to satisfy a workload's preference. Walks the fallback
    /// chain in order; first satisfiable entry wins.
    pub fn allocate(
        &self,
        pref: &WorkloadPreference,
    ) -> Result<Allocation, AllocationError> {
        for request in &pref.fallbacks {
            if let Some(alloc) = self.try_allocate(pref.workload, pref.qos, request)? {
                return Ok(alloc);
            }
        }
        Err(AllocationError::Unsatisfiable {
            available: self.free_cpu_count(),
        })
    }

    fn try_allocate(
        &self,
        workload: WorkloadKind,
        qos: QosClass,
        request: &TargetRequest,
    ) -> Result<Option<Allocation>, AllocationError> {
        match request {
            TargetRequest::PinnedCpu { cores } => self
                .alloc_cpu(workload, qos, *cores, *cores, /*ort=*/ uses_ort(workload))
                .map(Some),
            TargetRequest::DedicatedCpu { min, prefer } => {
                let take = (*prefer).min(self.free_cpu_count()).max(*min);
                if take > self.free_cpu_count() {
                    // Not enough free; this fallback can't be
                    // satisfied. Caller will try the next entry.
                    return Ok(None);
                }
                self.alloc_cpu(workload, qos, *min, take, /*ort=*/ uses_ort(workload))
                    .map(Some)
            }
            TargetRequest::SharedCpu { threads } => {
                // Doesn't deplete the partition. Records the
                // workload's intent (thread count) and returns a
                // hint-only allocation — workload uses that as its
                // intra_op / n_threads value but doesn't pin to
                // specific cores. Designed for workloads that handle
                // contention via dynamic switching (RuntimeState).
                Ok(Some(self.alloc_shared_cpu(workload, qos, *threads)))
            }
            TargetRequest::AnyGpu { min_vram_mb } => {
                Ok(self.alloc_any_gpu(workload, qos, *min_vram_mb))
            }
            // Vendor escape hatches — satisfied only when both the
            // matching feature is on AND the inventory enumerates
            // a device AND the profile permits this workload to use
            // it. Otherwise we fall through (return None) and the
            // caller tries the next entry in the fallback chain.
            TargetRequest::Cuda { ordinal, .. } => {
                Ok(self.alloc_specific_gpu_cuda(workload, qos, *ordinal))
            }
            TargetRequest::Rocm { ordinal, .. } => {
                Ok(self.alloc_specific_gpu_rocm(workload, qos, *ordinal))
            }
            TargetRequest::DirectMl { ordinal, .. } => {
                if !self.profile_allows_directml(workload) {
                    log::info!(
                        "runtime: DirectML refused for {} by profile {:?}",
                        workload.name(),
                        self.profile.id(),
                    );
                    return Ok(None);
                }
                Ok(self.alloc_specific_gpu_directml(workload, qos, *ordinal))
            }
            TargetRequest::AppleCoreML { units, .. } => {
                Ok(self.alloc_coreml(workload, qos, *units))
            }
            TargetRequest::OpenVino { device, .. } => {
                Ok(self.alloc_openvino(workload, qos, device.clone()))
            }
        }
    }

    fn alloc_cpu(
        &self,
        workload: WorkloadKind,
        qos: QosClass,
        min: usize,
        take: usize,
        register_ort: bool,
    ) -> Result<Allocation, AllocationError> {
        let mut state = self.state.lock().map_err(|e| {
            AllocationError::Internal(format!("allocator state poisoned: {e}"))
        })?;
        if state.free_cores.len() < min {
            return Err(AllocationError::CoreExhaustion {
                workload,
                requested: min,
                free: state.free_cores.len(),
            });
        }
        let take = take.min(state.free_cores.len());
        let ids: Vec<usize> = state.free_cores.drain(..take).collect();
        let hint_only = cfg!(target_os = "macos");
        let pool = PinnedThreadPool::new(ids.clone(), hint_only)
            .map_err(|e| AllocationError::Internal(format!("pool spawn failed: {e}")))?;

        if register_ort {
            state.ort_cpu_thread_total = state.ort_cpu_thread_total.saturating_add(take);
        }
        // Build / reuse the shared env. Built lazily so a host with
        // only non-ORT workloads (LLM only via llama.cpp + sine TTS)
        // never pays for an env it doesn't use.
        let ort_env = if register_ort {
            let total = state.ort_cpu_thread_total;
            let env = state
                .ort_env
                .get_or_insert_with(|| OrtSharedEnv::new(total))
                .clone();
            Some(env)
        } else {
            None
        };

        log::info!(
            "runtime: allocated cpu[{}-{}] ({} core(s)) to {} qos={:?}{}",
            ids.first().copied().unwrap_or(0),
            ids.last().copied().unwrap_or(0),
            take,
            workload.name(),
            qos,
            if hint_only { " hint-only" } else { "" },
        );

        let target = ComputeTargetId::CpuCores {
            ids: ids.clone(),
            hint_only,
        };
        let state_for_release = self.state.clone();
        let release = AllocationGuard::new(move || {
            if let Ok(mut s) = state_for_release.lock() {
                for id in ids {
                    if !s.free_cores.contains(&id) {
                        s.free_cores.push(id);
                    }
                }
                s.free_cores.sort_unstable();
            }
        });
        Ok(Allocation::new(
            target,
            Some(Arc::new(pool)),
            ort_env,
            qos,
            release,
        ))
    }

    fn alloc_shared_cpu(
        &self,
        workload: WorkloadKind,
        qos: QosClass,
        threads: usize,
    ) -> Allocation {
        let n = threads.max(1);
        log::info!(
            "runtime: allocated shared cpu (threads={}) to {} qos={:?}",
            n,
            workload.name(),
            qos,
        );
        // Hint-only target — `pinned_core_ids()` returns empty so
        // backends know not to pin. The thread count travels via the
        // `cpu_pool` len to match the existing `apply_allocation`
        // path on Choice types.
        let target = ComputeTargetId::CpuCores {
            ids: (0..n).collect(),
            hint_only: true,
        };
        let release = AllocationGuard::new(|| {});
        // Build a no-op pool just to carry the thread count through
        // the existing apply_allocation pipeline. Doesn't actually
        // spawn pinned threads.
        let pool = std::sync::Arc::new(
            crate::runtime::PinnedThreadPool::new(Vec::new(), true)
                .expect("empty pool always builds"),
        );
        // Register the workload as ORT-using if relevant, so the
        // shared env tally is right. Doesn't deplete free_cores.
        if uses_ort(workload) {
            if let Ok(mut state) = self.state.lock() {
                state.ort_cpu_thread_total = state.ort_cpu_thread_total.saturating_add(n);
            }
        }
        Allocation::new(target, Some(pool), None, qos, release)
    }

    fn alloc_any_gpu(
        &self,
        workload: WorkloadKind,
        qos: QosClass,
        _min_vram_mb: u32,
    ) -> Option<Allocation> {
        // Priority order for AnyGpu: CoreML on macOS (best for
        // ANE-routable workloads), then CUDA, ROCm, DirectML.
        // The profile gates DirectML per workload (see
        // `profile_allows_directml`); CoreML / CUDA / ROCm aren't
        // gated yet because we don't have known-bad-config
        // evidence for those paths yet.
        if self.inventory.coreml_available && self.profile.allow_coreml_ep(&self.inventory) {
            return Some(self.gpu_alloc(
                workload,
                qos,
                ComputeTargetId::AppleCoreML {
                    compute_units: AppleComputeUnits::All,
                },
            ));
        }
        if let Some(d) = self.inventory.cuda_devices.first() {
            return Some(self.gpu_alloc(
                workload,
                qos,
                ComputeTargetId::CudaDevice { ordinal: d.ordinal },
            ));
        }
        if let Some(d) = self.inventory.rocm_devices.first() {
            return Some(self.gpu_alloc(
                workload,
                qos,
                ComputeTargetId::RocmDevice { ordinal: d.ordinal },
            ));
        }
        if let Some(d) = self.inventory.directml_adapters.first() {
            if self.profile_allows_directml(workload) {
                return Some(self.gpu_alloc(
                    workload,
                    qos,
                    ComputeTargetId::DirectMlAdapter { ordinal: d.ordinal },
                ));
            }
            log::info!(
                "runtime: DirectML adapter present but profile {:?} refuses it for {}; \
                 trying next fallback",
                self.profile.id(),
                workload.name(),
            );
        }
        None
    }

    fn profile_allows_directml(&self, workload: WorkloadKind) -> bool {
        if !self.profile.allow_directml_ep(&self.inventory) {
            return false;
        }
        match workload {
            WorkloadKind::Stt => self.profile.allow_directml_for_stt(&self.inventory),
            WorkloadKind::Tts => self.profile.allow_directml_for_tts(&self.inventory),
            // VAD is hard-coded CPU. LLM uses llama.cpp, not ORT —
            // its GPU path is its own n_gpu_layers config.
            WorkloadKind::Vad | WorkloadKind::Llm | WorkloadKind::Denoise => true,
        }
    }

    fn alloc_specific_gpu_cuda(
        &self,
        workload: WorkloadKind,
        qos: QosClass,
        ordinal: Option<u32>,
    ) -> Option<Allocation> {
        let ord = pick_ordinal(ordinal, &self.inventory.cuda_devices)?;
        Some(self.gpu_alloc(workload, qos, ComputeTargetId::CudaDevice { ordinal: ord }))
    }

    fn alloc_specific_gpu_rocm(
        &self,
        workload: WorkloadKind,
        qos: QosClass,
        ordinal: Option<u32>,
    ) -> Option<Allocation> {
        let ord = pick_ordinal(ordinal, &self.inventory.rocm_devices)?;
        Some(self.gpu_alloc(workload, qos, ComputeTargetId::RocmDevice { ordinal: ord }))
    }

    fn alloc_specific_gpu_directml(
        &self,
        workload: WorkloadKind,
        qos: QosClass,
        ordinal: Option<u32>,
    ) -> Option<Allocation> {
        let ord = pick_ordinal(ordinal, &self.inventory.directml_adapters)?;
        Some(self.gpu_alloc(
            workload,
            qos,
            ComputeTargetId::DirectMlAdapter { ordinal: ord },
        ))
    }

    fn alloc_coreml(
        &self,
        workload: WorkloadKind,
        qos: QosClass,
        units: AppleComputeUnits,
    ) -> Option<Allocation> {
        if !self.inventory.coreml_available {
            return None;
        }
        Some(self.gpu_alloc(
            workload,
            qos,
            ComputeTargetId::AppleCoreML { compute_units: units },
        ))
    }

    fn alloc_openvino(
        &self,
        workload: WorkloadKind,
        qos: QosClass,
        device: String,
    ) -> Option<Allocation> {
        if !self.inventory.openvino_devices.iter().any(|d| d == &device) {
            return None;
        }
        Some(self.gpu_alloc(workload, qos, ComputeTargetId::OpenVinoDevice { name: device }))
    }

    fn gpu_alloc(
        &self,
        workload: WorkloadKind,
        qos: QosClass,
        target: ComputeTargetId,
    ) -> Allocation {
        log::info!(
            "runtime: allocated {} to {} qos={:?}",
            target,
            workload.name(),
            qos,
        );
        // GPU allocations don't pin CPU cores — they ride on the
        // dispatch thread the backend already owns. Release is a
        // no-op (GPU resources are owned by the backend's session
        // and freed when it drops).
        let release = AllocationGuard::new(|| {});
        Allocation::new(target, None, None, qos, release)
    }
}

fn uses_ort(workload: WorkloadKind) -> bool {
    matches!(
        workload,
        WorkloadKind::Vad | WorkloadKind::Stt | WorkloadKind::Tts
    )
}

fn pick_ordinal(
    requested: Option<u32>,
    devices: &[crate::runtime::host::GpuDevice],
) -> Option<u32> {
    if devices.is_empty() {
        return None;
    }
    match requested {
        Some(o) if devices.iter().any(|d| d.ordinal == o) => Some(o),
        Some(_) => None, // explicit ordinal not present
        None => Some(devices[0].ordinal),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::preference::{TargetRequest, WorkloadKind};
    use std::collections::HashSet;

    fn test_inventory(cpu_count: usize) -> HostInventory {
        HostInventory {
            cpu_topology: crate::runtime::host::CpuTopology {
                physical_cores: cpu_count,
                logical_cpus: cpu_count,
                allocatable_ids: (0..cpu_count).collect(),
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

    fn pinned(workload: WorkloadKind, cores: usize) -> WorkloadPreference {
        WorkloadPreference::pinned_cpu(workload, cores)
    }

    fn dedicated(workload: WorkloadKind, min: usize, prefer: usize) -> WorkloadPreference {
        WorkloadPreference {
            workload,
            qos: QosClass::Throughput,
            fallbacks: vec![TargetRequest::DedicatedCpu { min, prefer }],
        }
    }

    #[test]
    fn cpu_allocations_are_disjoint() {
        let alloc = ResourceAllocator::new(test_inventory(8));
        let vad = alloc.allocate(&pinned(WorkloadKind::Vad, 1)).unwrap();
        let stt = alloc.allocate(&dedicated(WorkloadKind::Stt, 2, 2)).unwrap();
        let llm = alloc.allocate(&dedicated(WorkloadKind::Llm, 3, 4)).unwrap();
        let tts = alloc.allocate(&pinned(WorkloadKind::Tts, 1)).unwrap();
        let mut ids: Vec<usize> = vad
            .pinned_core_ids()
            .into_iter()
            .chain(stt.pinned_core_ids())
            .chain(llm.pinned_core_ids())
            .chain(tts.pinned_core_ids())
            .collect();
        let unique: HashSet<usize> = ids.iter().copied().collect();
        assert_eq!(
            ids.len(),
            unique.len(),
            "core allocations overlapped: {ids:?}"
        );
        ids.sort_unstable();
        assert_eq!(ids, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn drop_returns_cores_to_free_pool() {
        let alloc = ResourceAllocator::new(test_inventory(4));
        let initial = alloc.free_cpu_count();
        {
            let _vad = alloc.allocate(&pinned(WorkloadKind::Vad, 2)).unwrap();
            assert_eq!(alloc.free_cpu_count(), initial - 2);
        }
        // Give the AllocationGuard's drop a chance to run (it
        // executes inline, but Arc<...> may delay).
        std::thread::sleep(std::time::Duration::from_millis(10));
        assert_eq!(alloc.free_cpu_count(), initial);
    }

    #[test]
    fn fallback_walks_in_order() {
        // No GPU in inventory → AnyGpu falls through to next entry.
        let alloc = ResourceAllocator::new(test_inventory(4));
        let pref = WorkloadPreference {
            workload: WorkloadKind::Tts,
            qos: QosClass::Latency,
            fallbacks: vec![
                TargetRequest::AnyGpu { min_vram_mb: 1024 },
                TargetRequest::DedicatedCpu { min: 1, prefer: 2 },
            ],
        };
        let a = alloc.allocate(&pref).unwrap();
        assert!(matches!(a.target, ComputeTargetId::CpuCores { .. }));
        assert!(a.cpu_thread_count() >= 1);
    }

    #[test]
    fn unsatisfiable_returns_error() {
        let alloc = ResourceAllocator::new(test_inventory(1));
        let _vad = alloc.allocate(&pinned(WorkloadKind::Vad, 1)).unwrap();
        // No cores left, no GPU — should fail.
        let err = alloc
            .allocate(&pinned(WorkloadKind::Stt, 1))
            .err()
            .expect("expected allocation failure");
        assert!(matches!(
            err,
            AllocationError::CoreExhaustion { .. } | AllocationError::Unsatisfiable { .. }
        ));
    }

    #[test]
    fn ort_env_is_shared_across_ort_workloads() {
        let alloc = ResourceAllocator::new(test_inventory(4));
        let stt = alloc.allocate(&dedicated(WorkloadKind::Stt, 1, 2)).unwrap();
        let tts = alloc.allocate(&pinned(WorkloadKind::Tts, 1)).unwrap();
        let env_a = stt.ort_env.expect("STT should get an ORT env");
        let env_b = tts.ort_env.expect("TTS should get an ORT env");
        assert!(
            Arc::ptr_eq(&env_a, &env_b),
            "STT and TTS should share the same ORT env",
        );
    }

    #[test]
    fn llm_does_not_register_for_ort_env() {
        let alloc = ResourceAllocator::new(test_inventory(4));
        let llm = alloc.allocate(&dedicated(WorkloadKind::Llm, 2, 2)).unwrap();
        assert!(
            llm.ort_env.is_none(),
            "LLM is llama.cpp-not-ORT — should not get an ORT env",
        );
    }

    #[test]
    fn any_gpu_picks_directml_when_only_directml_present() {
        let mut inv = test_inventory(4);
        inv.directml_adapters.push(crate::runtime::host::GpuDevice {
            ordinal: 0,
            name: "test".into(),
            vram_mb: Some(8192),
        });
        let alloc = ResourceAllocator::new(inv);
        let pref = WorkloadPreference {
            workload: WorkloadKind::Tts,
            qos: QosClass::Latency,
            fallbacks: vec![TargetRequest::AnyGpu { min_vram_mb: 0 }],
        };
        let a = alloc.allocate(&pref).unwrap();
        assert!(matches!(a.target, ComputeTargetId::DirectMlAdapter { ordinal: 0 }));
    }
}
