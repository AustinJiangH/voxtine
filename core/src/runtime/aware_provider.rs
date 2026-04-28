//! `ResourceAwareProvider` trait — what every backend implements to
//! plug into the runtime layer.
//!
//! The trait is deliberately small: tell me your kind, tell me what
//! you'd like, and translate what you actually got into your
//! library's config call. The provider stays the source of truth on
//! what it needs (it knows whether its model fits on 1GB of VRAM
//! better than a generic allocator does).

use crate::runtime::allocation::Allocation;
use crate::runtime::host::HostInventory;
use crate::runtime::preference::{WorkloadKind, WorkloadPreference};
use anyhow::Result;

pub trait ResourceAwareProvider {
    fn workload_kind(&self) -> WorkloadKind;

    /// What this backend would like, given the host's hardware.
    /// Builders can override the result before passing it to the
    /// allocator — e.g. force CPU on a GPU-capable box for testing.
    fn default_preference(&self, host: &HostInventory) -> WorkloadPreference;

    /// Wire the granted allocation into the backend's underlying
    /// library. Called once at engine boot, before the backend
    /// processes any work. Backends that hold a session / context
    /// must rebuild it here if the allocation changes the thread
    /// count from whatever the constructor used.
    ///
    /// Returning an error fails engine boot — the caller can decide
    /// to retry with a different `WorkloadPreference` (CPU
    /// fallback, smaller thread count) or surface to the user.
    fn apply_allocation(&mut self, alloc: &Allocation) -> Result<()>;
}
