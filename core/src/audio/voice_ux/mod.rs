//! Voice-UX polish: greeting + filler audio.
//!
//! Two thin subsystems that make the engine feel alive:
//!
//! * **Greeting**: a short phrase the engine speaks the first time a
//!   conversation starts. Signals "ready, I'm listening." Cancelled by
//!   barge-in like any TTS (user can cut it off and start talking).
//!
//! * **Filler audio** *(M2 follow-up — types land here now so the
//!   settings layer + UI can be designed against them, actual
//!   orchestrator ships in a separate commit)*: short audio played
//!   during long silences (slow LLM TTFT, Tier-B/C MCP tool calls).
//!   Bridges dead air so users don't think the agent is stuck.
//!
//! Both surfaces share one design principle: **configurable with a
//! sensible default, with an explicit "upload your own" escape
//! hatch**. A settings UI can enumerate the built-in variants and
//! offer a file picker for the audio-file variants. Programmatic
//! callers (tests, advanced integrations) get `Custom` variants that
//! accept a function or trait object for full control.

pub mod filler;
pub mod filler_orchestrator;
pub mod greeting;
pub mod thinking_sound;
pub mod thinking_sound_orchestrator;

pub use filler::{FillerConfig, FillerSource};
pub use filler_orchestrator::{prerender_phrases, FillerBank, FillerOrchestrator};
pub use greeting::{GreetingConfig, GreetingSource};
pub use thinking_sound::{
    ThinkingSoundBuffer, ThinkingSoundBuildOutcome, ThinkingSoundConfig, ThinkingSoundSource,
};
pub use thinking_sound_orchestrator::ThinkingSoundOrchestrator;
