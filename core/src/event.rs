//! Public event surface for the engine.
//!
//! `EngineEvent` is the superset of everything a frontend (Tauri GUI,
//! web dashboard, CLI logger) cares about as the engine processes a
//! conversation. Consumers attach via `Engine::subscribe()`, which
//! returns a `tokio::sync::broadcast::Receiver<EngineEvent>` — many
//! independent subscribers are fine.
//!
//! `AgentHandler` is one such consumer (an in-process Rust callback
//! adapter); a Tauri bridge would be another (forwarding into
//! `window.emit("voixtin", payload)`); a metrics exporter another;
//! and so on.

use crate::inference::llm::{FinishReason, ToolCall};
use crate::pipeline::{PipelineEvent, TurnMetrics};
use std::time::Instant;

#[derive(Debug, Clone)]
pub enum EngineEvent {
    // ---- Lifecycle ------------------------------------------------
    EngineStarted {
        at: Instant,
    },
    EngineStopped {
        at: Instant,
    },
    EngineError {
        message: String,
        at: Instant,
    },

    // ---- VAD ------------------------------------------------------
    /// Continuous speech probability per processed frame. Cadence
    /// matches the audio-frame rate (≈ 50/s for 20 ms frames). Used to
    /// drive a reactive UI (the "Pulse Orb" responsiveness in the GUI
    /// design). Probability is in `[0.0, 1.0]`.
    SpeechProbability {
        value: f32,
        at: Instant,
    },
    SpeechStarted {
        at: Instant,
    },
    SpeechEnded {
        at: Instant,
    },

    // ---- STT ------------------------------------------------------
    PartialTranscript {
        text: String,
        at: Instant,
    },
    FinalTranscript {
        text: String,
        at: Instant,
    },

    // ---- LLM ------------------------------------------------------
    LlmToken {
        text: String,
        at: Instant,
        turn_id: u64,
    },
    LlmSentence {
        text: String,
        at: Instant,
        turn_id: u64,
    },
    /// LLM is requesting a tool invocation. Subscribers (typically a
    /// dispatcher in the agent layer) are expected to execute the tool
    /// and re-launch generation with the result appended as
    /// `Message::tool(...)`. Engine-side dispatch is not yet wired —
    /// see the [LLM Backend Protocol] design doc for the planned
    /// `AgentContext` extension that closes the loop.
    LlmToolCall {
        call: ToolCall,
        at: Instant,
        turn_id: u64,
    },
    LlmFinished {
        at: Instant,
        turn_id: u64,
        reason: FinishReason,
    },
    TurnMetrics(TurnMetrics),

    // ---- TTS / Playback ------------------------------------------
    /// TTS worker accepted a sentence and started synthesising.
    TtsSynthesisStarted {
        turn_id: u64,
        sentence: String,
        at: Instant,
    },
    /// One chunk of audio was synthesised and pushed to the playback
    /// sink. For one-shot backends, exactly one of these per sentence;
    /// streaming backends emit one per chunk.
    TtsChunkReady {
        turn_id: u64,
        samples: usize,
        duration_ms: u32,
        at: Instant,
    },
    /// The TTS worker finished the sentence (synthesis completed
    /// without abort). Frontend can use this to know when the orb's
    /// "Speaking" animation should wind down.
    TtsSentenceCompleted {
        turn_id: u64,
        at: Instant,
    },
}

impl From<PipelineEvent> for EngineEvent {
    fn from(pe: PipelineEvent) -> Self {
        match pe {
            PipelineEvent::SpeechProbability { value, at } => {
                EngineEvent::SpeechProbability { value, at }
            }
            PipelineEvent::SpeechStarted { at } => EngineEvent::SpeechStarted { at },
            PipelineEvent::SpeechEnded { at } => EngineEvent::SpeechEnded { at },
            PipelineEvent::PartialTranscript { text, at } => {
                EngineEvent::PartialTranscript { text, at }
            }
            PipelineEvent::FinalTranscript { text, at } => {
                EngineEvent::FinalTranscript { text, at }
            }
            PipelineEvent::LlmToken { text, at, turn_id } => {
                EngineEvent::LlmToken { text, at, turn_id }
            }
            PipelineEvent::LlmSentence { text, at, turn_id } => {
                EngineEvent::LlmSentence { text, at, turn_id }
            }
            PipelineEvent::LlmToolCall { call, at, turn_id } => {
                EngineEvent::LlmToolCall { call, at, turn_id }
            }
            PipelineEvent::LlmFinished {
                at,
                turn_id,
                reason,
            } => EngineEvent::LlmFinished {
                at,
                turn_id,
                reason,
            },
            PipelineEvent::TurnMetrics(m) => EngineEvent::TurnMetrics(m),
        }
    }
}
