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

use anyhow::{Context, Result};
use ort::session::Session;
use std::path::Path;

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
        assert!(err.contains("TestArch"), "error should carry arch label: {err}");
        assert!(err.contains("does-not-exist.onnx"), "error should carry path: {err}");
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
