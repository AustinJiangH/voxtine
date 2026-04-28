//! One-shot CPU probe for hardware diagnostics.
//!
//! Runs the same probes voixtin uses internally and prints what they
//! report. Useful for verifying core-detection on a new machine when
//! the engine reports a thread count that doesn't match the spec
//! sheet.

fn main() {
    println!("num_cpus::get()           = {}", num_cpus::get());
    println!("num_cpus::get_physical()  = {}", num_cpus::get_physical());
    println!(
        "std::available_parallelism = {:?}",
        std::thread::available_parallelism()
    );
    let core_ids = core_affinity::get_core_ids();
    println!(
        "core_affinity::get_core_ids = {} id(s)",
        core_ids.as_ref().map(|v| v.len()).unwrap_or(0)
    );
    if let Some(ids) = core_ids {
        let v: Vec<usize> = ids.iter().map(|c| c.id).collect();
        println!("  ids: {v:?}");
    }
}
