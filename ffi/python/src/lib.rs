//! `PyO3` surface for the voixtin engine.
//!
//! Public surface:
//!
//! * `VoiceSession(*, stt, tts, llm=None, brain=None, vad=None)` —
//!   accepts concrete provider objects; `.run()` blocks until the
//!   engine closes. Exactly one of `llm=` / `brain=` required.
//! * Concrete providers: `EnergyVAD`, `MockSTT`, `MockLLM`, `SineTTS`.
//!   Each holds an `Option<Backend>` consumed by `VoiceSession`.
//!
//! Compiled to `voixtin._core`. The pure-Python package at
//! `python/voixtin/` re-exports with friendlier names.
//!
//! V1 limitations (deferred to follow-up branches):
//! - No `should_stop` signal passed into Python brain callables.
//!   Barge-in aborts the pipeline but the Python generator keeps
//!   yielding; the pipeline drops those yields.
//! - No `llm.stream(messages)` — Python brains can't call an
//!   underlying LLM synchronously from the generator.
//! - No real backends (MLX, llama.cpp, Piper, Kokoro, Whisper) —
//!   only mocks exposed.

use anyhow::Result;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::runtime::Runtime;
use tokio::sync::mpsc;

use voixtin_core::engine::agent::BrainEngineBuilder;
use voixtin_core::engine::{EngineBuilder, NoOpHandler};
use voixtin_core::inference::brain::Brain;
use voixtin_core::settings::{
    LlmBackend, LlmSettings, ModelResolver, ModelsSettings, SttBackend, SttSettings, TtsBackend,
    TtsSettings, VadBackend, VadSettings,
};

// ---------------------------------------------------------------------
// Python wrapper classes. Each holds an `Option<Backend>` (from
// `voixtin_core::settings`). `VoiceSession` takes ownership by calling
// `borrow_mut()` on the Py<Wrapper> and `.take()`ing the inner field.
// ---------------------------------------------------------------------

/// Empty resolver — Python-constructed mocks never resolve a path, so
/// this is safe. Real backends (MLX, Whisper, Piper, etc.) will want
/// their own `PyModelResolver` wrapper and pass it through.
fn empty_resolver() -> ModelResolver {
    ModelResolver::empty()
}

fn build_err<T>(r: Result<T>) -> PyResult<T> {
    r.map_err(|e| PyRuntimeError::new_err(format!("{e}")))
}

#[pyclass(name = "EnergyVAD")]
pub struct PyEnergyVad {
    inner: Option<VadBackend>,
}

#[pymethods]
impl PyEnergyVad {
    #[new]
    #[pyo3(signature = (sample_rate = 16_000, threshold = 0.02))]
    fn new(sample_rate: u32, threshold: f32) -> PyResult<Self> {
        let backend = build_err(
            VadSettings::Energy {
                sample_rate,
                threshold,
            }
            .build(&empty_resolver(), &ModelsSettings::default()),
        )?;
        Ok(Self {
            inner: Some(backend),
        })
    }
}

#[pyclass(name = "MockSTT")]
pub struct PyMockStt {
    inner: Option<SttBackend>,
}

#[pymethods]
impl PyMockStt {
    #[new]
    #[pyo3(signature = (text = String::from("hello")))]
    fn new(text: String) -> PyResult<Self> {
        let backend = build_err(
            SttSettings::Mock { text }.build(&empty_resolver(), &ModelsSettings::default()),
        )?;
        Ok(Self {
            inner: Some(backend),
        })
    }
}

#[pyclass(name = "MockLLM")]
pub struct PyMockLlm {
    inner: Option<LlmBackend>,
}

#[pymethods]
impl PyMockLlm {
    #[new]
    #[pyo3(signature = (n_ctx = 4096))]
    fn new(n_ctx: u32) -> PyResult<Self> {
        let backend = build_err(
            LlmSettings::Mock { n_ctx }.build(&empty_resolver(), &ModelsSettings::default()),
        )?;
        Ok(Self {
            inner: Some(backend),
        })
    }
}

#[pyclass(name = "SineTTS")]
pub struct PySineTts {
    inner: Option<TtsBackend>,
}

#[pymethods]
impl PySineTts {
    #[new]
    #[pyo3(signature = (sample_rate = 16_000))]
    fn new(sample_rate: u32) -> PyResult<Self> {
        let backend = build_err(
            TtsSettings::Sine { sample_rate }.build(&empty_resolver(), &ModelsSettings::default()),
        )?;
        Ok(Self {
            inner: Some(backend),
        })
    }
}

// ---------------------------------------------------------------------
// PyCallableBrain — wraps a Python callable as a Rust `Brain`.
//
// The callable runs on a `spawn_blocking` thread. Signature:
//
//     fn(user_text: str) -> Iterable[str] | str
//
// V1 does not pass `should_stop` into the callable — barge-in aborts
// the pipeline's downstream side (pending LlmSentence events drop,
// playback flushes) but the generator runs to completion, its later
// yields discarded. Adding a `should_stop` callable into the generator
// is a follow-up.
// ---------------------------------------------------------------------

struct PyCallableBrain {
    callable: Py<PyAny>,
}

impl Brain for PyCallableBrain {
    fn respond(
        &mut self,
        user_text: String,
        tx: mpsc::Sender<String>,
        abort: Arc<AtomicBool>,
    ) -> Result<()> {
        let callable = Python::with_gil(|py| self.callable.clone_ref(py));
        tokio::task::spawn_blocking(move || {
            Python::with_gil(|py| {
                let result = match callable.call1(py, (user_text,)) {
                    Ok(r) => r,
                    Err(e) => {
                        log::warn!("PyBrain: call failed: {e}");
                        return;
                    }
                };

                // Try to coerce to a string first (for the "my brain
                // is a simple function that returns a canned reply"
                // case).
                if let Ok(as_str) = result.extract::<String>(py) {
                    // Check the abort flag once before forwarding so
                    // a barge-in that fired while the Python callable
                    // was running doesn't inject a stale chunk that
                    // the pipeline has to gate out downstream.
                    if abort.load(Ordering::Relaxed) {
                        return;
                    }
                    let _ = tx.blocking_send(as_str);
                    return;
                }

                // Otherwise iterate — the callable returned a
                // generator / iterable of strings.
                let bound = result.into_bound(py);
                let iter = match bound.iter() {
                    Ok(i) => i,
                    Err(e) => {
                        log::warn!("PyBrain: result is neither str nor iterable: {e}");
                        return;
                    }
                };
                for item in iter {
                    if abort.load(Ordering::Relaxed) {
                        return;
                    }
                    let value = match item {
                        Ok(v) => v,
                        Err(e) => {
                            log::warn!("PyBrain: iterator error: {e}");
                            return;
                        }
                    };
                    let chunk = match value.extract::<String>() {
                        Ok(s) => s,
                        Err(e) => {
                            log::warn!("PyBrain: non-string yielded: {e}");
                            return;
                        }
                    };
                    if tx.blocking_send(chunk).is_err() {
                        return;
                    }
                }
            });
        });
        Ok(())
    }
}

// ---------------------------------------------------------------------
// VoiceSession
// ---------------------------------------------------------------------

#[pyclass]
pub struct VoiceSession {
    vad: Option<Py<PyEnergyVad>>,
    stt: Option<Py<PyMockStt>>,
    llm: Option<Py<PyMockLlm>>,
    tts: Option<Py<PySineTts>>,
    brain: Option<Py<PyAny>>,
    runtime: Option<Runtime>,
}

#[pymethods]
impl VoiceSession {
    #[new]
    #[pyo3(signature = (*, stt, tts, llm = None, brain = None, vad = None))]
    fn new(
        py: Python<'_>,
        stt: Py<PyMockStt>,
        tts: Py<PySineTts>,
        llm: Option<Py<PyMockLlm>>,
        brain: Option<Py<PyAny>>,
        vad: Option<Py<PyEnergyVad>>,
    ) -> PyResult<Self> {
        if llm.is_none() && brain.is_none() {
            return Err(PyValueError::new_err(
                "VoiceSession requires either llm= or brain=",
            ));
        }
        if llm.is_some() && brain.is_some() {
            return Err(PyValueError::new_err(
                "VoiceSession accepts either llm= or brain=, not both",
            ));
        }
        let vad = match vad {
            Some(v) => v,
            None => {
                let default = PyEnergyVad::new(16_000, 0.02)?;
                Py::new(py, default)?
            }
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| PyRuntimeError::new_err(format!("tokio runtime: {e}")))?;
        Ok(Self {
            vad: Some(vad),
            stt: Some(stt),
            llm,
            tts: Some(tts),
            brain,
            runtime: Some(runtime),
        })
    }

    /// Start the engine and block until it closes.
    fn run(&mut self, py: Python<'_>) -> PyResult<()> {
        let vad_py = self
            .vad
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("VoiceSession already consumed"))?;
        let stt_py = self
            .stt
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("VoiceSession already consumed"))?;
        let tts_py = self
            .tts
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("VoiceSession already consumed"))?;
        let runtime = self
            .runtime
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("VoiceSession already consumed"))?;

        let vad_inner = vad_py
            .borrow_mut(py)
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("vad provider already taken"))?;
        let stt_inner = stt_py
            .borrow_mut(py)
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("stt provider already taken"))?;
        let tts_inner = tts_py
            .borrow_mut(py)
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("tts provider already taken"))?;

        if let Some(llm_py) = self.llm.take() {
            let llm_inner = llm_py
                .borrow_mut(py)
                .inner
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("llm provider already taken"))?;
            py.allow_threads(|| -> anyhow::Result<()> {
                runtime.block_on(async move {
                    let engine = EngineBuilder::new(vad_inner, stt_inner, llm_inner, tts_inner)
                        .cpal_defaults()?
                        .run(NoOpHandler)?;
                    engine.wait().await
                })
            })
            .map_err(|e| PyRuntimeError::new_err(format!("{e}")))
        } else if let Some(callable) = self.brain.take() {
            let brain = PyCallableBrain { callable };
            py.allow_threads(|| -> anyhow::Result<()> {
                runtime.block_on(async move {
                    let engine = BrainEngineBuilder::new(vad_inner, stt_inner, brain, tts_inner)
                        .cpal_defaults()?
                        .run(NoOpHandler)?;
                    engine.wait().await
                })
            })
            .map_err(|e| PyRuntimeError::new_err(format!("{e}")))
        } else {
            Err(PyRuntimeError::new_err(
                "VoiceSession requires llm= or brain=",
            ))
        }
    }
}

// ---------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------

#[pyfunction]
fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_class::<VoiceSession>()?;
    m.add_class::<PyEnergyVad>()?;
    m.add_class::<PyMockStt>()?;
    m.add_class::<PyMockLlm>()?;
    m.add_class::<PySineTts>()?;
    Ok(())
}
