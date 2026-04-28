//! Resource allocator — slim CPU-only version post-cleanup.
//!
//! Static partition: hands out non-overlapping `PinnedCpu` /
//! `DedicatedCpu` core sets. `SharedCpu` workloads (LLM, TTS) get a
//! thread-count hint that doesn't deplete the partition.
//!
//! GPU allocation, profile gating, vendor escape hatches, and the
//! shared-ORT-env scaffolding all left when the cross-vendor
//! abstraction did. CUDA / MLX backends manage their own resources
//! through their respective runtimes.

use crate::runtime::allocation::{Allocation, AllocationGuard, PinnedThreadPool};
use crate::runtime::host::HostInventory;
use crate::runtime::ort_shared::OrtSharedEnv;
use crate::runtime::preference::{
    QosClass, TargetRequest, WorkloadKind, WorkloadPreference,
};
use crate::runtime::target::ComputeTargetId;
use std::sync::{Arc, Mutex};

#[derive(Debug, thiserror::Error)]
pub enum AllocationError {
    #[error("no fallback in `WorkloadPreference` could be satisfied")]
    Unsatisfiable,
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

pub struct ResourceAllocator {
    inventory: HostInventory,
    state: Arc<Mutex<AllocatorState>>,
}

struct AllocatorState {
    free_cores: Vec<usize>,
    ort_cpu_thread_total: usize,
    ort_env: Option<Arc<OrtSharedEnv>>,
}

impl ResourceAllocator {
    pub fn new(inventory: HostInventory) -> Self {
        let free_cores = inventory.cpu_topology.allocatable_ids.clone();
        Self {
            inventory,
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

    pub fn free_cpu_count(&self) -> usize {
        self.state.lock().map(|s| s.free_cores.len()).unwrap_or(0)
    }

    pub fn allocate(
        &self,
        pref: &WorkloadPreference,
    ) -> Result<Allocation, AllocationError> {
        for request in &pref.fallbacks {
            if let Some(alloc) = self.try_allocate(pref.workload, pref.qos, request)? {
                return Ok(alloc);
            }
        }
        Err(AllocationError::Unsatisfiable)
    }

    fn try_allocate(
        &self,
        workload: WorkloadKind,
        qos: QosClass,
        request: &TargetRequest,
    ) -> Result<Option<Allocation>, AllocationError> {
        match request {
            TargetRequest::PinnedCpu { cores } => self
                .alloc_cpu(workload, qos, *cores, *cores, uses_ort(workload))
                .map(Some),
            TargetRequest::DedicatedCpu { min, prefer } => {
                let take = (*prefer).min(self.free_cpu_count()).max(*min);
                if take > self.free_cpu_count() {
                    return Ok(None);
                }
                self.alloc_cpu(workload, qos, *min, take, uses_ort(workload))
                    .map(Some)
            }
            TargetRequest::SharedCpu { threads } => {
                Ok(Some(self.alloc_shared_cpu(workload, qos, *threads)))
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
        let mut state = self
            .state
            .lock()
            .map_err(|e| AllocationError::Internal(format!("state poisoned: {e}")))?;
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
        let target = ComputeTargetId::CpuCores {
            ids: (0..n).collect(),
            hint_only: true,
        };
        let release = AllocationGuard::new(|| {});
        let pool = std::sync::Arc::new(
            PinnedThreadPool::new(Vec::new(), true).expect("empty pool always builds"),
        );
        if uses_ort(workload) {
            if let Ok(mut state) = self.state.lock() {
                state.ort_cpu_thread_total = state.ort_cpu_thread_total.saturating_add(n);
            }
        }
        Allocation::new(target, Some(pool), None, qos, release)
    }
}

fn uses_ort(workload: WorkloadKind) -> bool {
    matches!(
        workload,
        WorkloadKind::Vad | WorkloadKind::Stt | WorkloadKind::Tts
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn test_inventory(cpu_count: usize) -> HostInventory {
        HostInventory {
            cpu_topology: crate::runtime::host::CpuTopology {
                physical_cores: cpu_count,
                logical_cpus: cpu_count,
                allocatable_ids: (0..cpu_count).collect(),
            },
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
        let ids: Vec<usize> = vad
            .pinned_core_ids()
            .into_iter()
            .chain(stt.pinned_core_ids())
            .chain(llm.pinned_core_ids())
            .chain(tts.pinned_core_ids())
            .collect();
        let unique: HashSet<usize> = ids.iter().copied().collect();
        assert_eq!(ids.len(), unique.len(), "core allocations overlapped: {ids:?}");
    }

    #[test]
    fn drop_returns_cores_to_free_pool() {
        let alloc = ResourceAllocator::new(test_inventory(4));
        let initial = alloc.free_cpu_count();
        {
            let _vad = alloc.allocate(&pinned(WorkloadKind::Vad, 2)).unwrap();
            assert_eq!(alloc.free_cpu_count(), initial - 2);
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
        assert_eq!(alloc.free_cpu_count(), initial);
    }

    #[test]
    fn shared_cpu_doesnt_deplete_partition() {
        let alloc = ResourceAllocator::new(test_inventory(4));
        let pref = WorkloadPreference {
            workload: WorkloadKind::Tts,
            qos: QosClass::Latency,
            fallbacks: vec![TargetRequest::SharedCpu { threads: 4 }],
        };
        let _tts = alloc.allocate(&pref).unwrap();
        assert_eq!(alloc.free_cpu_count(), 4, "SharedCpu should not consume partition");
    }
}
