// Historical compile-error blocked combining `arch-whisper-cpp` and
// `arch-llama-cpp` because both statically linked ggml and the symbols
// collided. Resolved as of `llama-cpp-2 0.1.146`'s `dynamic-link`
// cargo feature (see `core/Cargo.toml::llama-cpp-2`): llama+ggml are
// built as separate dylibs, so whisper-rs's static ggml and
// llama-cpp-2's dynamic ggml live in distinct linkage namespaces.
// Both features now coexist in the same binary; whisper.cpp is the
// preferred STT path on macOS via the `metal` whisper-rs feature.

pub mod audio;
/// Curated catalog of downloadable model assets. Gated behind the
/// `serde` feature because parsing the embedded `model_catalog.toml`
/// requires it; pure-Rust consumers without serde don't pay for the
/// catalog parser they wouldn't use.
#[cfg(feature = "serde")]
pub mod catalog;
pub mod engine;
pub mod event;
#[cfg(feature = "serde")]
pub mod event_wire;
pub mod inference;
#[cfg(feature = "mcp")]
pub mod mcp;
pub mod host;
pub mod media;
pub mod settings;

pub use engine::agent::BrainEngineBuilder;
pub use engine::pipeline::agent::BrainPipeline;
pub use engine::pipeline::direct::Pipeline;
pub use engine::{AgentHandler, EngineBuilder, NoOpHandler, RunningEngine};
pub use event::EngineEvent;
pub use inference::brain::{llm_as_brain, Brain, LlmBrain};
pub use media::{AudioFrame, TokenFrame};
