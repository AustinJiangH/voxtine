//! Shared ORT session construction.
//!
//! Used by every ONNX architecture adapter (Kokoro TTS, Piper TTS,
//! Whisper STT). Centralises the `Session::builder()` →
//! `with_intra_threads(...)` → `commit_from_file(...)` dance so all
//! ONNX backends apply the same options consistently and a future
//! `with_cuda_ep()` can light up CUDA EP across every architecture in
//! one place.
//!
//! The helpers keep the architecture files focused on the parts that
//! actually differ — phoneme vocab, mel spectrogram, decode loop —
//! rather than re-implementing the boilerplate three times.
//!
//! ## CoreML acceleration (macOS)
//!
//! [`build_session_with_coreml`] is the macOS-only sibling of
//! [`build_session`]. It attaches `CoreMLExecutionProvider` so the
//! session dispatches ops to the ANE / GPU / CPU per Apple's runtime
//! routing. Two knobs the caller MUST get right:
//!
//! * `static_input_shapes` — set `true` for sessions whose inputs
//!   have fully static shapes (Whisper's mel encoder is `[1, 80,
//!   3000]`, perfect for the ANE which refuses dynamic shapes); set
//!   `false` for sessions with dynamic dims (autoregressive decoders,
//!   variable-length token prefixes).
//! * `model_cache_dir` — CoreML compiles each model to a `.mlmodelc`
//!   bundle on first run (30 s – 2 min for Whisper). Without a
//!   writable cache that compile happens on every cold start.
//!
//! Graph optimization level is left at ORT's default (`Level3`) on
//! the CoreML path. Forcing `Level1` was tried (rationale: avoid
//! `FusedConv` nodes CoreML EP can't consume) and it caused a 4–7×
//! regression because the CoreML partition is small on Whisper and
//! the rest of the graph runs on the CPU partition where Level3
//! fusions matter. See [`build_session_with_coreml`] for the
//! concrete decision.

use anyhow::{Context, Result};
use ort::session::Session;
use std::path::Path;
#[cfg(target_os = "macos")]
use std::path::PathBuf;

/// Build an ONNX session from a model file with our standard options.
/// One-shot helper for architectures that load a single model file.
///
/// `arch` is a short label used in log + error messages to keep the
/// per-architecture origin visible when something goes wrong.
pub fn build_session(
    model_path: &Path,
    intra_op_threads: Option<usize>,
    arch: &'static str,
) -> Result<Session> {
    let mut sb = Session::builder()?;
    if let Some(n) = intra_op_threads {
        let n = n.max(1);
        sb = sb
            .with_intra_threads(n)
            .map_err(|e| anyhow::anyhow!("{arch}: failed to set intra_op_num_threads={n}: {e}"))?;
        log::info!("{arch}: session intra_op_num_threads={n}");
    } else {
        log::debug!("{arch}: session intra_op_num_threads=<library default>");
    }
    sb.commit_from_file(model_path)
        .with_context(|| format!("{arch}: failed to load ONNX {model_path:?}"))
}

/// Returns a closure that builds sessions with the same options.
/// Useful for architectures that load multiple model files (e.g.
/// Whisper's encoder + decoder split). Each call to the closure
/// produces a fresh session — they don't share state.
///
/// `intra_op_threads` is captured once and applied to every session
/// the closure builds, so the value is logged once on first use
/// rather than per-session.
pub fn session_factory(
    intra_op_threads: Option<usize>,
    arch: &'static str,
) -> impl Fn(&Path) -> Result<Session> {
    move |path: &Path| -> Result<Session> { build_session(path, intra_op_threads, arch) }
}

/// CoreML EP knobs for a single session. See module docs for why
/// these matter. Crate-internal — only the Whisper architecture
/// uses this today; expand to `pub` if/when external callers need it.
#[cfg(target_os = "macos")]
#[derive(Debug, Clone)]
pub(crate) struct CoreMlOptions {
    /// `true` if the session's inputs are fully static-shape (Whisper
    /// encoder: yes; autoregressive decoder: no).
    pub static_input_shapes: bool,
    /// Where CoreML caches its compiled `.mlmodelc` bundles. The
    /// directory is created on first use; one subdirectory per source
    /// ONNX file lands here.
    pub model_cache_dir: PathBuf,
}

/// Build an ONNX session attached to the CoreML execution provider.
/// macOS-only; callers gate this behind `cfg(target_os = "macos")`
/// and fall back to [`build_session`] elsewhere.
///
/// Note on graph optimization level: we deliberately do NOT call
/// `with_optimization_level()` here. Earlier iterations forced
/// `Level1` based on the (correct in-isolation) reasoning that
/// `Level2`/`Level3` introduce fused ops CoreML EP can't consume —
/// but in practice on Whisper, the CoreML partition takes only a
/// small slice of the graph regardless, and the rest runs on CPU
/// where the normal Level3 fusions matter. Forcing Level1 was a
/// 4–7× regression. Letting ORT pick its default (Level3/All) keeps
/// the CPU partition fast; CoreML EP still accelerates whatever it
/// can take.
#[cfg(target_os = "macos")]
pub(crate) fn build_session_with_coreml(
    model_path: &Path,
    intra_op_threads: Option<usize>,
    coreml: &CoreMlOptions,
    arch: &'static str,
) -> Result<Session> {
    use ort::ep::coreml::{ComputeUnits, ModelFormat, SpecializationStrategy};
    use ort::ep::CoreML;

    // Ensure the cache directory exists; CoreML writes the compiled
    // .mlmodelc bundles into it.
    if let Err(e) = std::fs::create_dir_all(&coreml.model_cache_dir) {
        log::warn!(
            "{arch}: CoreML cache dir {:?} could not be created ({e}); compilation \
             will run every cold start",
            coreml.model_cache_dir,
        );
    }

    let ep = CoreML::default()
        .with_compute_units(ComputeUnits::All)
        .with_model_format(ModelFormat::MLProgram)
        .with_static_input_shapes(coreml.static_input_shapes)
        // FastPrediction trades longer first-load specialization
        // (cached on disk via `model_cache_dir`, so paid only once
        // per model install) for lower per-prediction latency. Right
        // strategy for an in-process voice assistant doing many short
        // forward passes per session — load-time cost is amortized.
        // See Apple's MLSpecializationStrategy.fastPrediction docs.
        .with_specialization_strategy(SpecializationStrategy::FastPrediction)
        .with_model_cache_dir(coreml.model_cache_dir.to_string_lossy().to_string())
        .build();

    let mut sb = Session::builder()?
        .with_execution_providers([ep])
        .map_err(|e| anyhow::anyhow!("{arch}: failed to register CoreML EP: {e}"))?;

    if let Some(n) = intra_op_threads {
        let n = n.max(1);
        sb = sb
            .with_intra_threads(n)
            .map_err(|e| anyhow::anyhow!("{arch}: failed to set intra_op_num_threads={n}: {e}"))?;
        log::info!(
            "{arch}: CoreML EP attached (static_shapes={}, intra_op_threads={n})",
            coreml.static_input_shapes,
        );
    } else {
        log::info!(
            "{arch}: CoreML EP attached (static_shapes={}, intra_op_threads=<library default>)",
            coreml.static_input_shapes,
        );
    }
    log::info!(
        "{arch}: CoreML cache dir: {}",
        coreml.model_cache_dir.display(),
    );

    sb.commit_from_file(model_path)
        .with_context(|| format!("{arch}: failed to load ONNX {model_path:?} with CoreML EP"))
}

/// Returns a closure that builds CoreML-attached sessions with the
/// same options. Mirrors [`session_factory`] for the CoreML path.
/// macOS-only.
#[cfg(target_os = "macos")]
#[allow(dead_code)] // Reserved for multi-CoreML-architecture support.
pub(crate) fn session_factory_with_coreml(
    intra_op_threads: Option<usize>,
    coreml: CoreMlOptions,
    arch: &'static str,
) -> impl Fn(&Path) -> Result<Session> {
    move |path: &Path| -> Result<Session> {
        build_session_with_coreml(path, intra_op_threads, &coreml, arch)
    }
}

/// Verify a session declares the expected input names, with a
/// uniformly-formatted error message that mentions the model path
/// and the actual input list. Common ONNX-export bug: the wrong
/// model variant gets dropped in (e.g. the `_with_past` Whisper
/// decoder when the merged one was expected); without this check
/// the inference call fails with an opaque "input mismatch" deep
/// in ort.
pub fn validate_inputs(
    session: &Session,
    expected: &[&str],
    model_path: &Path,
    arch: &'static str,
) -> Result<()> {
    let actual: Vec<String> = session
        .inputs()
        .iter()
        .map(|i| i.name().to_string())
        .collect();
    for want in expected {
        if !actual.iter().any(|n| n == want) {
            anyhow::bail!(
                "{arch}: ONNX model at {:?} is missing expected input `{}` (have {:?})",
                model_path,
                want,
                actual
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn build_session_reports_missing_file() {
        let res = build_session(Path::new("does-not-exist.onnx"), None, "TestArch");
        assert!(res.is_err());
        let err = format!("{:#}", res.unwrap_err());
        assert!(
            err.contains("TestArch"),
            "error should carry arch label: {err}"
        );
        assert!(
            err.contains("does-not-exist.onnx"),
            "error should carry path: {err}"
        );
    }

    #[test]
    fn session_factory_carries_arch_label() {
        let mk = session_factory(Some(2), "TestArch");
        let res = mk(Path::new("does-not-exist.onnx"));
        assert!(res.is_err());
        let err = format!("{:#}", res.unwrap_err());
        assert!(err.contains("TestArch"));
    }
}
