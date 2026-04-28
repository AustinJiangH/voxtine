//! Hardware-resource orchestration.
//!
//! Three concurrent ML workloads (STT, LLM, TTS) run inside one
//! voixtin process. By default each one asks for `num_physical_cores`
//! threads — they thrash each other's L1/L2/L3 cache and end up at
//! roughly half their solo speed. This module is the coordination
//! layer that hands each workload a **disjoint, pinned core set** (or
//! a GPU stream, where supported) so they don't fight.
//!
//! See [[2026-04-27 Hardware Resource Orchestration]] for the full
//! design. The high-level shape:
//!
//! ```text
//! +-----------------+   probe   +----------------+
//! |  HostInventory  | --------> |  CpuTopology   |
//! +--------+--------+           |  CudaDevices   |
//!          |                    |  RocmDevices   |
//!          v                    |  ...           |
//! +-----------------+           +----------------+
//! | ResourceAlloc   |
//! +--------+--------+
//!          | per-backend
//!          | default_preference()
//!          v
//! +-----------------+   allocate(pref)   +-------------+
//! | WorkloadPref    | -----------------> | Allocation  |
//! +-----------------+                    +-------------+
//!                                              |
//!                          apply_allocation()  v
//!                                  (each ResourceAwareProvider)
//! ```
//!
//! Phase II is the headline win: static CPU partition, four backends
//! wired (Silero VAD, Whisper STT, llama.cpp LLM, Kokoro TTS). Phase
//! III adds the shared ORT environment so two ORT sessions don't
//! both spawn their own intra-op pool. Phase IV adds GPU paths;
//! Phase V (dynamic shift) is its own design pass.

pub mod allocation;
pub mod allocator;
pub mod aware_provider;
pub mod host;
pub mod ort_shared;
pub mod preference;
pub mod profile;
pub mod state;
pub mod target;

pub use allocation::{Allocation, PinnedThreadPool};
pub use allocator::{ResourceAllocator, AllocationError};
pub use aware_provider::ResourceAwareProvider;
pub use host::{CpuTopology, HostInventory};
pub use ort_shared::OrtSharedEnv;
pub use profile::{
    detect as detect_profile, AppleSilicon, GenericCpu, HardwareProfile, NvidiaCudaDesktop,
    SurfaceProIntelXe,
};
pub use state::RuntimeState;
pub use preference::{
    AppleComputeUnits, CoreMlOpts, CudaTargetOpts, DmlTargetOpts, OpenVinoOpts, QosClass,
    RocmTargetOpts, TargetRequest, WorkloadKind, WorkloadPreference,
};
pub use target::ComputeTargetId;
