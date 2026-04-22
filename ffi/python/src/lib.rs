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

use voixtin_core::audio::vad::{EnergyVad, VadDecision, VadProvider};
use voixtin_core::brain_engine::BrainEngineBuilder;
use voixtin_core::engine::{EngineBuilder, NoOpHandler};
use voixtin_core::inference::brain::Brain;
use voixtin_core::inference::llm::{
    Capabilities, GenerationRequest, LlmConfig, LlmEvent, LlmProvider, MistralEngine,
};
use voixtin_core::inference::stt::{SttProvider, Transcript};
use voixtin_core::inference::tts::{SineToneTts, TtsProvider};
use voixtin_core::media::AudioFrame;

// ---------------------------------------------------------------------
// Provider backend enums — V1 only knows mocks. Real backends add
// variants as they ship.
// ---------------------------------------------------------------------

enum VadBackend {
    Energy(EnergyVad),
}
impl VadProvider for VadBackend {
    fn process(&mut self, frame: &AudioFrame) -> Result<VadDecision> {
        match self {
            VadBackend::Energy(v) => v.process(frame),
        }
    }
}

enum SttBackend {
    Mock { text: String },
}
impl SttProvider for SttBackend {
    fn push_audio(&mut self, _: &AudioFrame) {}
    fn clear_buffer(&mut self) {}
    fn set_start_offset(&mut self) {}
    fn transcribe(&mut self, is_final: bool) -> Result<Transcript> {
        match self {
            SttBackend::Mock { text } => Ok(Transcript::now(text.clone(), is_final)),
        }
    }
}

enum LlmBackend {
    Mock(MistralEngine),
}
impl LlmProvider for LlmBackend {
    fn capabilities(&self) -> Capabilities {
        match self {
            LlmBackend::Mock(m) => m.capabilities(),
        }
    }
    fn generate_stream(
        &mut self,
        request: GenerationRequest,
        tx: mpsc::Sender<LlmEvent>,
        abort: Arc<AtomicBool>,
    ) -> Result<()> {
        match self {
            LlmBackend::Mock(m) => m.generate_stream(request, tx, abort),
        }
    }
}

enum TtsBackend {
    Sine(SineToneTts),
}
impl TtsProvider for TtsBackend {
    fn sample_rate(&self) -> u32 {
        match self {
            TtsBackend::Sine(t) => t.sample_rate(),
        }
    }
    fn synthesize(&mut self, text: &str) -> Result<AudioFrame> {
        match self {
            TtsBackend::Sine(t) => t.synthesize(text),
        }
    }
    fn synthesize_stream(
        &mut self,
        text: &str,
        emit: &mut dyn FnMut(AudioFrame) -> bool,
    ) -> Result<()> {
        match self {
            TtsBackend::Sine(t) => t.synthesize_stream(text, emit),
        }
    }
}

// ---------------------------------------------------------------------
// Python wrapper classes. Each holds an `Option<Backend>`. VoiceSession
// takes ownership by locking `borrow_mut()` on the Py<Wrapper> and
// calling `.inner.take()`.
// ---------------------------------------------------------------------

#[pyclass(name = "EnergyVAD")]
pub struct PyEnergyVad {
    inner: Option<VadBackend>,
}

#[pymethods]
impl PyEnergyVad {
    #[new]
    #[pyo3(signature = (sample_rate = 16_000, threshold = 0.02))]
    fn new(sample_rate: u32, threshold: f32) -> Self {
        Self {
            inner: Some(VadBackend::Energy(
                EnergyVad::new(sample_rate).with_threshold(threshold),
            )),
        }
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
    fn new(text: String) -> Self {
        Self {
            inner: Some(SttBackend::Mock { text }),
        }
    }
}

#[pyclass(name = "MockLLM")]
pub struct PyMockLlm {
    inner: Option<LlmBackend>,
}

#[pymethods]
impl PyMockLlm {
    #[new]
    #[pyo3(signature = (n_ctx = 4096, use_gpu = false))]
    fn new(n_ctx: u32, use_gpu: bool) -> PyResult<Self> {
        let engine = MistralEngine::new(LlmConfig {
            model_path: String::new(),
            n_ctx,
            use_gpu,
        })
        .map_err(|e| PyRuntimeError::new_err(format!("{e}")))?;
        Ok(Self {
            inner: Some(LlmBackend::Mock(engine)),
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
    fn new(sample_rate: u32) -> Self {
        Self {
            inner: Some(TtsBackend::Sine(SineToneTts::new(sample_rate))),
        }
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
        let vad = vad.unwrap_or_else(|| {
            Py::new(py, PyEnergyVad::new(16_000, 0.02)).expect("construct default VAD")
        });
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
