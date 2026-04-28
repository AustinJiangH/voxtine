//! Runtime layer — kept slim post-cleanup.
//!
//! What used to live here: a cross-vendor hardware orchestration
//! abstraction with `HardwareProfile`, per-vendor `TargetRequest`
//! variants (DirectML / CoreML / OpenVINO / CUDA / ROCm), profile-
//! gated EP registration, dynamic shift across two Kokoro sessions,
//! and a `ResourceAllocator` with disjoint CPU partitioning.
//!
//! Why it's gone: voixtin's accelerated paths are now CUDA-only on
//! Windows/Linux + NVIDIA, and MLX-only on macOS Apple Silicon.
//! Each lives in its own per-target source tree
//! (`inference/{llm,stt,tts}/{cuda,mlx}/`) and uses the runtime each
//! vendor actually optimises for. There's no shared abstraction
//! between CUDA and MLX worth maintaining — they're entirely
//! different runtimes, not different EPs to plug into a generic
//! engine.
//!
//! What's left: the CPU thread-pool primitive (`PinnedThreadPool`)
//! and host inventory (`HostInventory`), useful for capping
//! `intra_op_num_threads` on either target so llama.cpp helper
//! threads don't fight Whisper/Kokoro for cores. The allocator type
//! survives in stripped form for back-compat with anything that
//! still calls into it; new code should just use the inventory
//! directly.

pub mod allocation;
pub mod allocator;
pub mod aware_provider;
pub mod host;
pub mod ort_shared;
pub mod preference;
pub mod target;

pub use allocation::{Allocation, PinnedThreadPool};
pub use allocator::{AllocationError, ResourceAllocator};
pub use aware_provider::ResourceAwareProvider;
pub use host::{CpuTopology, HostInventory};
pub use ort_shared::OrtSharedEnv;
pub use preference::{QosClass, TargetRequest, WorkloadKind, WorkloadPreference};
pub use target::ComputeTargetId;
