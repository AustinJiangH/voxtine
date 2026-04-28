//! Allocation handle + pinned thread pool.
//!
//! `Allocation` is what the allocator hands a backend. RAII: drop
//! returns the cores to the allocator's free pool.
//!
//! `PinnedThreadPool` is the concrete CPU-pinning vehicle. Each
//! thread in the pool calls `core_affinity::set_for_current(...)`
//! at startup so kernels dispatched on it stay on a fixed CPU.
//! Dropping the pool joins all threads.

use crate::runtime::ort_shared::OrtSharedEnv;
use crate::runtime::preference::QosClass;
use crate::runtime::target::ComputeTargetId;
use anyhow::{anyhow, Result};
use std::sync::Arc;
use std::sync::Mutex;
use std::thread::JoinHandle;

/// Returned by `ResourceAllocator::allocate(...)`. Backend stashes
/// a clone (it's mostly `Arc`s) and uses `apply_allocation()` to
/// thread the contents into the underlying library's config. Drop
/// returns CPU cores to the allocator's free pool.
#[derive(Clone)]
pub struct Allocation {
    /// What was actually allocated. Useful for logging and for
    /// backends that want to branch on target shape.
    pub target: ComputeTargetId,
    /// CPU pool, when the allocation includes pinnable cores.
    /// `None` for pure-GPU allocations (CUDA / Metal / DirectML).
    pub cpu_pool: Option<Arc<PinnedThreadPool>>,
    /// Shared ORT environment — provided when the allocation is
    /// for an ORT-based workload. Built lazily by the allocator the
    /// first time a CPU-bound ORT workload lands; all subsequent
    /// ORT sessions reuse the same intra-op pool, eliminating the
    /// inter-session BFCArena lock contention documented at
    /// microsoft/onnxruntime#21916.
    pub ort_env: Option<Arc<OrtSharedEnv>>,
    /// QoS hint propagated from the workload's preference. Backends
    /// that care (macOS Core ML) read this; others ignore.
    pub qos: QosClass,
    /// RAII guard: when the last clone of this `Allocation` drops,
    /// `release` runs and the cores go back to the allocator's
    /// free pool. Held as Arc so the type is Clone.
    _release: Arc<AllocationGuard>,
}

impl std::fmt::Debug for Allocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Allocation")
            .field("target", &self.target)
            .field("cpu_pool_threads", &self.cpu_pool.as_ref().map(|p| p.len()))
            .field("ort_env", &self.ort_env.is_some())
            .field("qos", &self.qos)
            .finish()
    }
}

impl Allocation {
    pub(crate) fn new(
        target: ComputeTargetId,
        cpu_pool: Option<Arc<PinnedThreadPool>>,
        ort_env: Option<Arc<OrtSharedEnv>>,
        qos: QosClass,
        release: AllocationGuard,
    ) -> Self {
        Self {
            target,
            cpu_pool,
            ort_env,
            qos,
            _release: Arc::new(release),
        }
    }

    /// Convenience: number of CPU cores backing this allocation.
    /// Returns 0 for pure-GPU allocations.
    pub fn cpu_thread_count(&self) -> usize {
        self.cpu_pool.as_ref().map_or(0, |p| p.len())
    }

    /// Convenience: pinned core IDs, when applicable. Empty for
    /// pure-GPU and for hint-only (Apple Silicon) allocations.
    pub fn pinned_core_ids(&self) -> Vec<usize> {
        match &self.target {
            ComputeTargetId::CpuCores { ids, hint_only } if !*hint_only => ids.clone(),
            _ => Vec::new(),
        }
    }
}

/// RAII guard. When the last `Arc<AllocationGuard>` drops, calls
/// the release closure (which, in `allocator.rs`, returns the cores
/// to the free pool).
pub struct AllocationGuard {
    on_drop: Mutex<Option<Box<dyn FnOnce() + Send + 'static>>>,
}

impl AllocationGuard {
    pub(crate) fn new(on_drop: impl FnOnce() + Send + 'static) -> Self {
        Self {
            on_drop: Mutex::new(Some(Box::new(on_drop))),
        }
    }
}

impl Drop for AllocationGuard {
    fn drop(&mut self) {
        if let Some(f) = self.on_drop.lock().ok().and_then(|mut g| g.take()) {
            f();
        }
    }
}

/// A pool of OS threads, each pinned to a specific logical CPU.
/// Backends that natively own their thread pool (llama.cpp,
/// in-process via `n_threads`; ORT, via `intra_op_num_threads` and
/// `OrtThreadingOptions::set_intra_op_thread_affinity`) don't *use*
/// this pool directly — they read `len()` and `core_ids()` and
/// configure their own pool to match.
///
/// For backends that want to spawn ad-hoc work on the pool (rare —
/// most ML libraries insist on owning their thread pool), `execute`
/// dispatches to one of the workers.
pub struct PinnedThreadPool {
    /// CPU IDs the pool is pinned to. Same length as `workers`.
    /// Empty when `hint_only` (Apple Silicon).
    core_ids: Vec<usize>,
    workers: Vec<JoinHandle<()>>,
    work_tx: Option<crossbeam_channel_compat::Sender<Job>>,
    hint_only: bool,
}

type Job = Box<dyn FnOnce() + Send + 'static>;

impl PinnedThreadPool {
    /// Build a pool of `core_ids.len()` threads, each pinned to the
    /// matching CPU. On Apple Silicon affinity is unenforceable —
    /// `hint_only=true` records that the pinning is advisory.
    pub fn new(core_ids: Vec<usize>, hint_only: bool) -> Result<Self> {
        let (tx, rx) = crossbeam_channel_compat::unbounded::<Job>();
        let mut workers = Vec::with_capacity(core_ids.len());
        for &id in &core_ids {
            let rx = rx.clone();
            let core_id = core_affinity::CoreId { id };
            let h = std::thread::Builder::new()
                .name(format!("voixtin-pinned-{id}"))
                .spawn(move || {
                    if !hint_only {
                        // Apple Silicon: returns false silently. We
                        // keep the call so non-Apple platforms still
                        // get the pin; the `hint_only` flag bubbles
                        // up to the allocation target so callers
                        // know.
                        let _ = core_affinity::set_for_current(core_id);
                    }
                    while let Ok(job) = rx.recv() {
                        job();
                    }
                })
                .map_err(|e| anyhow!("failed to spawn pinned worker on core {id}: {e}"))?;
            workers.push(h);
        }
        Ok(Self {
            core_ids,
            workers,
            work_tx: Some(tx),
            hint_only,
        })
    }

    pub fn len(&self) -> usize {
        self.core_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.core_ids.is_empty()
    }

    pub fn core_ids(&self) -> &[usize] {
        &self.core_ids
    }

    pub fn hint_only(&self) -> bool {
        self.hint_only
    }

    /// Dispatch a one-shot job onto the pool. Round-robin or
    /// first-available is up to the channel; for a small pool of
    /// long-lived backends this is dominated by the work, not the
    /// dispatch overhead.
    pub fn execute(&self, job: impl FnOnce() + Send + 'static) -> Result<()> {
        let tx = self
            .work_tx
            .as_ref()
            .ok_or_else(|| anyhow!("pool is shutting down"))?;
        tx.send(Box::new(job))
            .map_err(|_| anyhow!("pool is shutting down"))
    }
}

impl Drop for PinnedThreadPool {
    fn drop(&mut self) {
        // Drop the sender so workers exit their recv loops.
        self.work_tx.take();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

// Light re-implementation of crossbeam's MPMC unbounded channel
// so we don't pull in the `crossbeam-channel` dep just for this.
// `std::sync::mpsc` is MPSC-only; we want multiple workers to
// recv from one sender. tokio::sync::mpsc requires an async
// runtime. Wrap a Mutex<VecDeque<Job>> + Condvar.
mod crossbeam_channel_compat {
    use anyhow::{anyhow, Result};
    use std::collections::VecDeque;
    use std::sync::{Arc, Condvar, Mutex};

    pub struct Sender<T> {
        inner: Arc<Inner<T>>,
    }

    impl<T> Clone for Sender<T> {
        fn clone(&self) -> Self {
            *self.inner.tx_count.lock().unwrap() += 1;
            Sender {
                inner: self.inner.clone(),
            }
        }
    }

    impl<T> Drop for Sender<T> {
        fn drop(&mut self) {
            let mut tx = self.inner.tx_count.lock().unwrap();
            *tx -= 1;
            if *tx == 0 {
                self.inner.cv.notify_all();
            }
        }
    }

    pub struct Receiver<T> {
        inner: Arc<Inner<T>>,
    }

    impl<T> Clone for Receiver<T> {
        fn clone(&self) -> Self {
            Receiver {
                inner: self.inner.clone(),
            }
        }
    }

    struct Inner<T> {
        queue: Mutex<VecDeque<T>>,
        cv: Condvar,
        tx_count: Mutex<usize>,
    }

    pub fn unbounded<T>() -> (Sender<T>, Receiver<T>) {
        let inner = Arc::new(Inner {
            queue: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            tx_count: Mutex::new(1),
        });
        (
            Sender {
                inner: inner.clone(),
            },
            Receiver { inner },
        )
    }

    impl<T> Sender<T> {
        pub fn send(&self, value: T) -> Result<()> {
            self.inner.queue.lock().unwrap().push_back(value);
            self.inner.cv.notify_one();
            Ok(())
        }
    }

    impl<T> Receiver<T> {
        pub fn recv(&self) -> Result<T> {
            let mut q = self.inner.queue.lock().unwrap();
            loop {
                if let Some(v) = q.pop_front() {
                    return Ok(v);
                }
                if *self.inner.tx_count.lock().unwrap() == 0 {
                    return Err(anyhow!("channel disconnected"));
                }
                q = self.inner.cv.wait(q).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn pool_runs_jobs_on_workers() {
        let inv = crate::runtime::host::HostInventory::probe();
        // Use whatever cores the host actually exposes. CI may
        // restrict to a subset; that's fine — we just need ≥1.
        let ids = inv.cpu_topology.allocatable_ids;
        if ids.is_empty() {
            // On rare hosts core_affinity returns no IDs (some
            // restricted containers). Skip rather than fail the
            // build.
            return;
        }
        let pool = PinnedThreadPool::new(ids.into_iter().take(2).collect(), false).unwrap();
        let counter = Arc::new(AtomicUsize::new(0));
        for _ in 0..10 {
            let c = counter.clone();
            pool.execute(move || {
                c.fetch_add(1, Ordering::SeqCst);
            })
            .unwrap();
        }
        // Drain by dropping the pool (joins workers after the job
        // queue empties).
        drop(pool);
        assert_eq!(counter.load(Ordering::SeqCst), 10);
    }

    #[test]
    fn pool_len_matches_core_count() {
        let inv = crate::runtime::host::HostInventory::probe();
        let ids = inv.cpu_topology.allocatable_ids;
        if ids.is_empty() {
            return;
        }
        let pool = PinnedThreadPool::new(ids.iter().take(3).copied().collect(), true).unwrap();
        assert_eq!(pool.len(), ids.len().min(3));
        assert!(pool.hint_only());
    }

    #[test]
    fn allocation_guard_runs_release_on_drop() {
        let counter = Arc::new(AtomicUsize::new(0));
        let c = counter.clone();
        let guard = AllocationGuard::new(move || {
            c.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(counter.load(Ordering::SeqCst), 0);
        drop(guard);
        assert_eq!(counter.load(Ordering::SeqCst), 1);
    }
}
