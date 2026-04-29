//! Compute target identifiers — what was actually allocated.
//!
//! Post-cleanup, the only target voixtin's runtime layer hands out
//! is a CPU core set. CUDA / MLX backends live in their own per-
//! target source trees and don't go through this enum.

use std::fmt;

/// Identifies the CPU subset backing an `Allocation`. Cloneable so
/// backends can stash a copy for telemetry.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub enum ComputeTargetId {
    /// A pinnable subset of CPU logical processors. Indexes into
    /// `HostInventory::cpu_topology`'s logical-CPU numbering.
    /// Empty `ids` is a hint-only allocation (Apple Silicon, where
    /// `thread_policy_set` is unenforceable).
    CpuCores { ids: Vec<usize>, hint_only: bool },
}

impl fmt::Display for ComputeTargetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CpuCores { ids, hint_only } => {
                let suffix = if *hint_only { " (hint-only)" } else { "" };
                write!(f, "cpu[{}]{}", join_ids(ids), suffix)
            }
        }
    }
}

fn join_ids(ids: &[usize]) -> String {
    if ids.is_empty() {
        return String::from("none");
    }
    let mut out = String::new();
    let mut start = ids[0];
    let mut prev = ids[0];
    for &id in &ids[1..] {
        if id == prev + 1 {
            prev = id;
            continue;
        }
        if !out.is_empty() {
            out.push(',');
        }
        if start == prev {
            out.push_str(&start.to_string());
        } else {
            out.push_str(&format!("{start}-{prev}"));
        }
        start = id;
        prev = id;
    }
    if !out.is_empty() {
        out.push(',');
    }
    if start == prev {
        out.push_str(&start.to_string());
    } else {
        out.push_str(&format!("{start}-{prev}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_compacts_contiguous_runs() {
        let id = ComputeTargetId::CpuCores {
            ids: vec![0, 1, 2, 3, 7],
            hint_only: false,
        };
        assert_eq!(format!("{id}"), "cpu[0-3,7]");
    }

    #[test]
    fn display_handles_singletons() {
        let id = ComputeTargetId::CpuCores {
            ids: vec![5],
            hint_only: false,
        };
        assert_eq!(format!("{id}"), "cpu[5]");
    }

    #[test]
    fn display_marks_hint_only() {
        let id = ComputeTargetId::CpuCores {
            ids: vec![0, 1],
            hint_only: true,
        };
        assert_eq!(format!("{id}"), "cpu[0-1] (hint-only)");
    }
}
