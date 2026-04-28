// Guard against combining the two ggml-backed features in one build.
// `stt-whisper-cpp` and `llm-llama-cpp` each statically link their own
// copy of ggml; the linker sees duplicate definitions of every
// `ggml-quants` symbol and fails with hundreds of `error LNK2005` lines
// on MSVC. Failing at feature-resolve time gives a readable error
// before the 60-second build wastes everybody's time. Users who need
// both STT and LLM in one process should stay on the default
// `stt-whisper-onnx` (which shares ORT with the VAD, no ggml).
#[cfg(all(feature = "stt-whisper-cpp", feature = "llm-llama-cpp"))]
compile_error!(
    "features `stt-whisper-cpp` and `llm-llama-cpp` cannot be enabled \
     together: both statically link ggml and collide at link time. \
     Use `stt-whisper-onnx` (default) alongside `llm-llama-cpp`, or \
     drop `llm-llama-cpp` if you specifically need whisper.cpp."
);

pub mod audio;
pub mod brain_engine;
pub mod brain_pipeline;
pub mod config;
pub mod engine;
pub mod event;
#[cfg(feature = "serde")]
pub mod event_wire;
pub mod inference;
#[cfg(feature = "mcp")]
pub mod mcp;
pub mod media;
pub mod pipeline;
pub mod runtime;
pub mod settings;
pub mod transport;

pub use brain_engine::BrainEngineBuilder;
pub use brain_pipeline::BrainPipeline;
pub use engine::{AgentHandler, EngineBuilder, NoOpHandler, RunningEngine};
pub use event::EngineEvent;
pub use inference::brain::{llm_as_brain, Brain, LlmBrain};
pub use media::{AudioFrame, TokenFrame};
pub use pipeline::Pipeline;
