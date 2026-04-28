//! ORT execution-provider helper.
//!
//! `ort` already handles the orchestration — `with_execution_providers([…])`
//! registers EPs in priority order, silently skips ones that aren't
//! compiled in (`tracing::warn`) or fail to initialise at runtime
//! (`tracing::error`), and falls back to CPU. So all we need here is a
//! single function that takes a `SessionBuilder`, registers the right
//! EPs for this build, and returns the builder for chained
//! `.commit_from_file(…)`.
//!
//! Wiring sites:
//! * `inference/stt/whisper_onnx.rs` — encoder + decoder sessions
//! * `inference/tts/kokoro.rs`       — Kokoro session
//! * `inference/tts/piper.rs`        — Piper session
//!
//! `audio/vad/silero.rs` deliberately does **not** use this helper —
//! Silero is 2.3 MB run every 32 ms, and GPU dispatch overhead at that
//! cadence loses badly to CPU.
//!
//! The full sub-crate plan (a reusable `voixtin-ort-runtime` crate)
//! is documented in `2026-04-23 ORT Runtime Crate (Considered,
//! Deferred).md`. We deliberately chose the inline 20-line version
//! because (a) `ort` already does the fallback orchestration the
//! sub-crate would have wrapped, and (b) the actual hard problem
//! (getting a DirectML-capable ORT binary) isn't something a wrapper
//! can solve. Promote to a sub-crate when reuse pressure shows up.
//!
//! ## Enabling DirectML on Windows
//!
//! 1. Build voixtin with `--features gpu-directml`.
//! 2. Provide a DirectML-capable ORT runtime to the `ort` crate via
//!    `ORT_STRATEGY=system` + `ORT_LIB_LOCATION=…`. Easiest source:
//!    Microsoft's `Microsoft.ML.OnnxRuntime.DirectML` NuGet (the
//!    NuGet ships `onnxruntime.dll` + `DirectML.dll` and a header
//!    set; extract the `runtimes/win-x64/native/` subtree and point
//!    `ORT_LIB_LOCATION` at it).
//! 3. Ship `DirectML.dll` + `onnxruntime.dll` next to the final
//!    binary at deploy time.
//!
//! With `gpu-directml` off, this helper returns an empty list — `ort`
//! still uses CPU and nothing changes from today's behaviour. Safe to
//! call unconditionally from any session-creation site.

use anyhow::{anyhow, Result};
use ort::session::builder::SessionBuilder;

/// Apply this build's GPU execution providers to a `SessionBuilder`,
/// returning the builder for chained `.commit_from_file(…)`.
///
/// `ort`'s own error type isn't `Send + Sync`, so propagating it via
/// `?` into our `anyhow::Result` chain doesn't compile — we collapse
/// it into a string at the boundary instead. With no `gpu-*` feature
/// enabled this is a no-op (the builder is returned unchanged).
pub fn apply_execution_providers(builder: SessionBuilder) -> Result<SessionBuilder> {
    let eps = build_default_eps();
    if eps.is_empty() {
        log::debug!("ort_ep: no GPU EPs compiled in — using CPU");
        return Ok(builder);
    }
    // EPs registered ≠ EPs in use. ORT silently falls back to CPU
    // at runtime if a registered EP fails to initialise (typically:
    // DirectML.dll / runtime not on the search path). The log below
    // tells you what we *asked for*; whether ORT actually hit the
    // GPU shows up in `ort`'s own tracing output at debug level.
    log::info!("ort_ep: registering {} GPU EP(s): {}", eps.len(), ep_names());

    // **Required for DirectML.** Microsoft's DirectML EP doc states
    // verbatim: "the DirectML execution provider does not support
    // the use of memory pattern optimizations or parallel execution
    // … these options must be disabled or an error will be returned."
    // The "error" surfaces as `STATUS_ACCESS_VIOLATION` during
    // session commit on Windows — exactly the crash signature we
    // chased. Sequential execution is ORT's default, so the only
    // call we have to make is `with_memory_pattern(false)`.
    // https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html
    //
    // Apply on every GPU build. CoreML doesn't require it but
    // doesn't break with it either. CPU-only builds skip via the
    // empty-eps short-circuit above, so the call is free of cost
    // when no GPU is wired.
    let builder = builder
        .with_memory_pattern(false)
        .map_err(|e| anyhow!("failed to disable memory pattern (required by DirectML EP): {e}"))?;

    builder
        .with_execution_providers(eps)
        .map_err(|e| anyhow!("failed to register ORT execution providers: {e}"))
}

/// Apply execution providers AND honor a runtime `Allocation`.
///
/// On a CPU allocation, sets `intra_op_num_threads` to the allotted
/// thread count so this session's ORT pool doesn't oversubscribe
/// the cores assigned to other workloads. On a GPU allocation, the
/// thread count knob doesn't apply — the EP runs on its own
/// dispatch queue.
///
/// Use this from any session-build site that has access to a
/// `runtime::Allocation`. The EP-only `apply_execution_providers`
/// stays as a no-allocation fallback for code paths that haven't
/// been threaded through the runtime yet.
pub fn apply_allocation_to_session(
    builder: SessionBuilder,
    allocation: &crate::runtime::Allocation,
) -> Result<SessionBuilder> {
    use crate::runtime::ComputeTargetId;

    let mut builder = apply_execution_providers(builder)?;

    if let ComputeTargetId::CpuCores { ids, .. } = &allocation.target {
        let n = ids.len().max(1);
        // ort 2.0-rc.12: `with_intra_threads` consumes self,
        // returns `Result<SessionBuilder>`. The ergonomics in this
        // crate version differ from upstream ORT C# — propagate.
        builder = builder
            .with_intra_threads(n)
            .map_err(|e| anyhow!("failed to set intra_op_num_threads={n}: {e}"))?;
        log::info!(
            "ort_ep: session intra_op_num_threads={n} (allocated {} core(s))",
            ids.len(),
        );
    }

    Ok(builder)
}

#[cfg(any(feature = "gpu-directml", feature = "gpu-coreml"))]
fn ep_names() -> String {
    let mut names: Vec<&'static str> = Vec::new();
    #[cfg(feature = "gpu-directml")]
    names.push("DirectML");
    #[cfg(all(feature = "gpu-coreml", target_os = "macos"))]
    names.push("CoreML");
    names.join(", ")
}

#[cfg(not(any(feature = "gpu-directml", feature = "gpu-coreml")))]
fn ep_names() -> String {
    String::new()
}

#[cfg(any(feature = "gpu-directml", feature = "gpu-coreml"))]
fn build_default_eps() -> Vec<ort::execution_providers::ExecutionProviderDispatch> {
    let mut eps = Vec::new();

    #[cfg(feature = "gpu-directml")]
    {
        use ort::execution_providers::DirectMLExecutionProvider;
        eps.push(DirectMLExecutionProvider::default().build());
    }

    #[cfg(all(feature = "gpu-coreml", target_os = "macos"))]
    {
        use ort::execution_providers::CoreMLExecutionProvider;
        eps.push(CoreMLExecutionProvider::default().build());
    }

    eps
}

#[cfg(not(any(feature = "gpu-directml", feature = "gpu-coreml")))]
fn build_default_eps() -> Vec<ort::execution_providers::ExecutionProviderDispatch> {
    Vec::new()
}
