//! Shared event consumer task — drains `PipelineEvent`s and fans them
//! out across the broadcast surface, the in-process `AgentHandler`,
//! and the TTS worker.
//!
//! Lifted out of `engine::direct` and `engine::agent` so both engines
//! run the *exact same* event-routing loop instead of carrying
//! drift-prone parallel implementations. Phase B of the engine
//! unification refactor consolidates both onto this module (Phase A
//! already shared `synth_worker`).
//!
//! ## What this task does
//!
//! For every `PipelineEvent` the pipeline emits the router:
//!
//! 1. **Forwards `LlmSentence` to the synth worker** via `synth_tx`
//!    using `try_send` (NOT `await`) so a TTS backlog cannot wedge
//!    the event loop. See the inline comment for the full rationale.
//! 2. **Dispatches to the user's `AgentHandler`** — the on_speech,
//!    on_token, on_sentence, on_turn_metrics callbacks fire with the
//!    live `PipelineEvent` shape.
//! 3. **Re-broadcasts** the event as `EngineEvent` on the broadcast
//!    channel so external subscribers (UI, metrics) see it.
//!
//! ## Why no tool-dispatch hook
//!
//! Direct mode dispatches MCP tool calls inside the LLM event drain
//! (see `crate::engine::pipeline::direct::Pipeline::run` and
//! `McpToolDispatcher`). By the time `LlmToolCall` reaches the event
//! router, the dispatch has already happened — the router only has to
//! re-broadcast for observability. Agent mode similarly handles tools
//! inside its `Brain`. So both engines treat `LlmToolCall` identically:
//! no handler hook fires, broadcast still goes out via the tail
//! `broadcast_tx.send`. No engine-specific hook is needed here.

use crate::engine::handler::AgentHandler;
use crate::engine::pipeline::direct::PipelineEvent;
use crate::engine::synth_worker::SynthRequest;
use crate::engine::text_processor::{ProcessorCtx, SynthTextProcessor};
use crate::event::EngineEvent;
use std::sync::Arc;
use tokio::sync::{broadcast, mpsc};
use tokio::task::JoinHandle;

/// Configuration for the event router task. Both engines build one of
/// these and call [`spawn`].
pub(crate) struct EventRouterConfig<H: AgentHandler> {
    pub(crate) event_rx: mpsc::Receiver<PipelineEvent>,
    pub(crate) broadcast_tx: broadcast::Sender<EngineEvent>,
    pub(crate) synth_tx: mpsc::Sender<SynthRequest>,
    pub(crate) handler: H,
    /// Optional embedder hook that runs on each `LlmSentence` text
    /// before it reaches the synth worker / handler / broadcast.
    /// `None` = pass-through. See `EngineBuilder::with_synth_text_processor`
    /// and the `text_processor` module doc for the full contract.
    pub(crate) synth_text_processor: Option<Arc<dyn SynthTextProcessor>>,
}

/// Spawn the event router task. Returns the join handle so the engine
/// can store it on `RunningEngineCore` and abort it on shutdown.
pub(crate) fn spawn<H: AgentHandler>(cfg: EventRouterConfig<H>) -> JoinHandle<()> {
    let EventRouterConfig {
        mut event_rx,
        broadcast_tx,
        synth_tx,
        mut handler,
        synth_text_processor,
    } = cfg;

    tokio::spawn(async move {
        while let Some(mut ev) = event_rx.recv().await {
            // Embedder hook: run the user-supplied text processor
            // (if any) on each LlmSentence before it reaches TTS,
            // the broadcast, or the handler. Mutating `ev` in place
            // means the broadcast `LlmSentence` and the handler
            // callback see the SAME text the synth worker sees —
            // otherwise UI chat bubbles would render the raw LLM
            // output while the bot speaks a transformed version,
            // a visible mismatch.
            //
            // The hook can also fire arbitrary `EngineEvent`s on
            // the broadcast (typical use: parse `(...)` cues, send
            // `EngineEvent::EmotionCue` for an avatar layer). That's
            // why the ProcessorCtx hands over `&broadcast_tx`.
            if let Some(processor) = synth_text_processor.as_ref() {
                if let PipelineEvent::LlmSentence { text, turn_id, .. } = &mut ev {
                    let ctx = ProcessorCtx {
                        broadcast: &broadcast_tx,
                        turn_id: *turn_id,
                    };
                    let processed = processor.process(std::mem::take(text), ctx);
                    *text = processed;
                }
            }

            // Mirror the LlmSentence text into a SynthRequest before
            // we move `text` into broadcast/handler dispatch below.
            //
            // `try_send` is deliberate. The TTS worker synthesises
            // each request on its own thread and can spend 5-14 s
            // per long sentence; during that window the 32-deep
            // synth_rx backs up. If we awaited here, the event
            // consumer would stop draining event_rx, event_rx
            // would fill, and pipeline.handle_audio_frame would
            // eventually block on its event_tx.send().await — the
            // exact chain that was wedging the audio loop for
            // multi-second gaps during long bot responses.
            //
            // Dropping a SynthRequest on a full synth_rx means a
            // sentence won't be synthesised, which is visible to
            // the user. That's still strictly better than freezing
            // mic ingress (which makes barge-in impossible and
            // kills every observability stream). With the current
            // 32-deep buffer the drop case only fires on truly
            // pathological backlog — normal dialogue fits.
            if let PipelineEvent::LlmSentence {
                ref text, turn_id, ..
            } = ev
            {
                use tokio::sync::mpsc::error::TrySendError;
                match synth_tx.try_send(SynthRequest::Synthesize {
                    text: text.clone(),
                    turn_id,
                }) {
                    Ok(()) => {}
                    Err(TrySendError::Full(_)) => {
                        log::warn!(
                            "synth_rx full; dropping LlmSentence for turn {} ({} chars)",
                            turn_id,
                            text.len()
                        );
                    }
                    Err(TrySendError::Closed(_)) => break,
                }
            }

            // Mirror partial STT/LLM output to the system log so
            // off-screen debugging (file logs, `RUST_LOG=...` capture)
            // sees the same stream the UI does. Tokens / partials at
            // `debug` (one log line per streaming chunk — noisy but
            // intentional); sentences and finals at `info`. Tracking
            // turn_id keeps interleaved turns disentangle-able when
            // reading the log linearly.
            match &ev {
                PipelineEvent::PartialTranscript { text, .. } => {
                    log::debug!("stt.partial {text:?}");
                }
                PipelineEvent::FinalTranscript { text, .. } => {
                    log::info!("stt.final {text:?}");
                }
                PipelineEvent::LlmToken { text, turn_id, .. } => {
                    log::debug!("llm.token turn={turn_id} {text:?}");
                }
                PipelineEvent::LlmSentence { text, turn_id, .. } => {
                    log::info!("llm.sentence turn={turn_id} {text:?}");
                }
                PipelineEvent::LlmThinkingDelta { text, turn_id, .. } => {
                    log::debug!("llm.thinking turn={turn_id} {text:?}");
                }
                _ => {}
            }

            // Handler dispatch. Runs against the live PipelineEvent
            // before it's converted, so handler hooks see the same
            // shape they always did. Probability stream isn't
            // surfaced through AgentHandler — frontends that want
            // it should subscribe to the broadcast.
            //
            // `LlmToolCall` deliberately fires no handler hook —
            // tools are dispatched by the MCP layer (Direct) or the
            // Brain (Agent) before reaching here. The broadcast
            // tail still surfaces `EngineEvent::LlmToolCall` so UI /
            // metrics can observe.
            #[allow(clippy::match_same_arms)]
            match &ev {
                PipelineEvent::SpeechProbability { .. } => {}
                PipelineEvent::SpeechStarted { .. } => handler.on_speech_started(),
                PipelineEvent::SpeechEnded { .. } => handler.on_speech_ended(),
                PipelineEvent::PartialTranscript { text, .. } => {
                    handler.on_partial_transcript(text);
                }
                PipelineEvent::FinalTranscript { text, .. } => {
                    handler.on_final_transcript(text);
                }
                PipelineEvent::LlmToken { text, .. } => handler.on_token(text),
                PipelineEvent::LlmSentence { text, .. } => handler.on_sentence(text),
                PipelineEvent::LlmThinkingDelta { .. } => {
                    // Reasoning content has no handler hook today —
                    // it's a UI-only side channel surfaced via the
                    // broadcast tail (`EngineEvent::LlmThinkingDelta`).
                }
                PipelineEvent::LlmToolCall { .. } => {}
                PipelineEvent::LlmFinished { .. } => {}
                PipelineEvent::TurnMetrics(m) => handler.on_turn_metrics(m),
            }

            // Broadcast — `send` errors only when there are zero
            // subscribers, which is fine; events without listeners
            // are silently dropped.
            let _ = broadcast_tx.send(EngineEvent::from(ev));
        }
    })
}
