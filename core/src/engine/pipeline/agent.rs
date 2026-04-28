//! Agent-mode pipeline — slimmer sibling of `Pipeline`.
//!
//! Runs the audio state machine (VAD, STT buffering, partial
//! transcripts) just like `Pipeline`, but on `SpeechEnded` it
//! delegates response generation to a `Brain` instead of driving an
//! `LlmProvider` directly. No pipeline-level speculation, no
//! engine-side tool dispatch — both are opaque to the Brain by design
//! (the Brain handles tools and orchestration itself, in user code).
//!
//! Downstream event shape is identical to `Pipeline` so broadcast
//! subscribers and the engine's event consumer are mode-agnostic:
//! `SpeechStarted` / `SpeechProbability` / partial/final transcripts /
//! `LlmToken` (from the `SentenceAccumulator`) / `LlmSentence` /
//! `LlmFinished` / `TurnMetrics`.

use crate::audio::core::barge_in::BargeInController;
use crate::audio::vad::{VadProvider, VadState};
use crate::inference::brain::Brain;
use crate::inference::traits::FinishReason;
use crate::inference::traits::SttProvider;
use crate::inference::workers::stt::{self as stt_worker, SttCommand, SttResult};
use crate::media::{AudioFrame, TokenFrame};
use crate::engine::pipeline::direct::{PipelineEvent, TurnMetrics};
use anyhow::Result;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio::sync::Mutex;

const PARTIAL_INTERVAL: Duration = Duration::from_millis(200);

struct TurnTimer {
    speech_started_at: Instant,
}

/// Pending-final context held between VAD-silence (when SpeechEnded
/// fires) and the worker's matching `Transcribe { is_final: true }`
/// completing. Mirrors the same struct in `Pipeline`.
struct PendingFinal {
    request_id: u64,
    speech_started_at: Instant,
    speech_ended_at: Instant,
}

pub struct BrainPipeline<V, S, B>
where
    V: VadProvider + Send + 'static,
    S: SttProvider + Send + 'static,
    B: Brain + Send + 'static,
{
    vad: Arc<Mutex<V>>,
    /// Held until `run_loop` moves it into the dedicated `SttWorker`.
    stt: Option<S>,
    brain: Arc<Mutex<B>>,
    event_tx: mpsc::Sender<PipelineEvent>,
    is_user_speaking: bool,
    last_partial_at: Option<Instant>,
    barge_in: BargeInController,
    current_turn: Option<TurnTimer>,
    next_stt_request_id: u64,
    partial_in_flight: bool,
    pending_final: Option<PendingFinal>,
    /// True while a brain response is being generated/spoken. Read in
    /// `Decision::SpeechStarted` to log a barge-in notification only
    /// when the user is actually interrupting an ongoing response.
    bot_response_in_flight: Arc<AtomicBool>,
}

impl<V, S, B> BrainPipeline<V, S, B>
where
    V: VadProvider + Send + 'static,
    S: SttProvider + Send + 'static,
    B: Brain + Send + 'static,
{
    pub fn new(vad: V, stt: S, brain: B, event_tx: mpsc::Sender<PipelineEvent>) -> Self {
        Self {
            vad: Arc::new(Mutex::new(vad)),
            stt: Some(stt),
            brain: Arc::new(Mutex::new(brain)),
            event_tx,
            is_user_speaking: false,
            last_partial_at: None,
            barge_in: BargeInController::new(),
            current_turn: None,
            next_stt_request_id: 0,
            partial_in_flight: false,
            pending_final: None,
            bot_response_in_flight: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn barge_in(&self) -> BargeInController {
        self.barge_in.clone()
    }

    /// Run until `audio_rx` closes. Spawns the dedicated `SttWorker`
    /// internally; mirrors `Pipeline::run_loop`. See the design doc
    /// `2026-04-22 Pipeline STT Architecture.md` for rationale.
    pub async fn run_loop(mut self, mut audio_rx: mpsc::Receiver<AudioFrame>) -> Result<()> {
        let stt = self
            .stt
            .take()
            .expect("BrainPipeline::run_loop called twice on the same instance");
        let (stt_cmd_tx, mut stt_result_rx) = stt_worker::spawn(stt, 256, 16);

        loop {
            tokio::select! {
                biased;
                maybe_frame = audio_rx.recv() => {
                    let Some(frame) = maybe_frame else { break };
                    if self.handle_audio_frame(frame, &stt_cmd_tx).await.is_err() {
                        break;
                    }
                }
                maybe_result = stt_result_rx.recv() => {
                    let Some(result) = maybe_result else { break };
                    if self.handle_stt_result(result).await.is_err() {
                        break;
                    }
                }
            }
        }
        let _ = stt_cmd_tx.send(SttCommand::Shutdown).await;
        Ok(())
    }

    fn next_request_id(&mut self) -> u64 {
        let id = self.next_stt_request_id;
        self.next_stt_request_id = self.next_stt_request_id.wrapping_add(1);
        id
    }

    async fn handle_audio_frame(
        &mut self,
        frame: AudioFrame,
        stt_cmd_tx: &mpsc::Sender<SttCommand>,
    ) -> Result<()> {
        enum Decision {
            None,
            SpeechStarted,
            SpeechEnded { speech_ended_at: Instant },
            PartialDue,
        }

        if stt_cmd_tx
            .send(SttCommand::PushAudio(frame.clone()))
            .await
            .is_err()
        {
            return Err(anyhow::anyhow!("stt worker channel closed"));
        }

        let (decision, probability) = {
            let mut vad = self.vad.lock().await;
            let vad_decision = vad.process(&frame)?;
            let d = match (self.is_user_speaking, vad_decision.state) {
                (false, VadState::Speech) => Decision::SpeechStarted,
                (true, VadState::Silence) => Decision::SpeechEnded {
                    speech_ended_at: Instant::now(),
                },
                (true, VadState::Speech) => {
                    let now = Instant::now();
                    let due = self
                        .last_partial_at
                        .is_none_or(|t| now.duration_since(t) >= PARTIAL_INTERVAL);
                    if due && !self.partial_in_flight {
                        self.last_partial_at = Some(now);
                        Decision::PartialDue
                    } else {
                        Decision::None
                    }
                }
                _ => Decision::None,
            };
            (d, vad_decision.probability)
        };

        let _ = self
            .event_tx
            .send(PipelineEvent::SpeechProbability {
                value: probability,
                at: Instant::now(),
            })
            .await;

        match decision {
            Decision::None => {}
            Decision::SpeechStarted => {
                let now = Instant::now();
                self.is_user_speaking = true;
                self.last_partial_at = None;
                self.partial_in_flight = false;
                let was_responding =
                    self.bot_response_in_flight.swap(false, Ordering::AcqRel);
                self.barge_in.trigger();
                if was_responding {
                    tracing::info!(target: "brain_pipeline", "🛑 barge-in — user interrupted brain response");
                }
                self.current_turn = Some(TurnTimer {
                    speech_started_at: now,
                });
                let _ = stt_cmd_tx.send(SttCommand::SetStartOffset).await;
                self.event_tx
                    .send(PipelineEvent::SpeechStarted { at: now })
                    .await?;
            }
            Decision::SpeechEnded { speech_ended_at } => {
                self.is_user_speaking = false;
                self.last_partial_at = None;
                self.event_tx
                    .send(PipelineEvent::SpeechEnded {
                        at: speech_ended_at,
                    })
                    .await?;

                let speech_started_at = self
                    .current_turn
                    .as_ref()
                    .map_or(speech_ended_at, |t| t.speech_started_at);

                let request_id = self.next_request_id();
                self.pending_final = Some(PendingFinal {
                    request_id,
                    speech_started_at,
                    speech_ended_at,
                });
                if stt_cmd_tx
                    .send(SttCommand::Transcribe {
                        is_final: true,
                        request_id,
                        requested_at: Instant::now(),
                    })
                    .await
                    .is_err()
                {
                    return Err(anyhow::anyhow!("stt worker channel closed"));
                }
            }
            Decision::PartialDue => {
                let request_id = self.next_request_id();
                self.partial_in_flight = true;
                if stt_cmd_tx
                    .send(SttCommand::Transcribe {
                        is_final: false,
                        request_id,
                        requested_at: Instant::now(),
                    })
                    .await
                    .is_err()
                {
                    return Err(anyhow::anyhow!("stt worker channel closed"));
                }
            }
        }

        Ok(())
    }

    async fn handle_stt_result(&mut self, result: SttResult) -> Result<()> {
        if result.is_final {
            let pending = match self.pending_final.take() {
                Some(p) if p.request_id == result.request_id => p,
                Some(p) => {
                    log::warn!(
                        "stt worker (brain): received final {} but pending is {}; dropping",
                        result.request_id,
                        p.request_id
                    );
                    self.pending_final = Some(p);
                    return Ok(());
                }
                None => {
                    log::warn!(
                        "stt worker (brain): unexpected final {} with no pending",
                        result.request_id
                    );
                    return Ok(());
                }
            };

            let text = result.text;
            self.event_tx
                .send(PipelineEvent::FinalTranscript {
                    text: text.clone(),
                    at: result.emitted_at,
                })
                .await?;

            let stt_final_latency = result
                .emitted_at
                .saturating_duration_since(pending.speech_ended_at);

            if !text.is_empty() && !result.failed {
                spawn_brain_run(
                    self.brain.clone(),
                    text,
                    self.event_tx.clone(),
                    self.barge_in.clone(),
                    pending.speech_started_at,
                    pending.speech_ended_at,
                    stt_final_latency,
                    self.bot_response_in_flight.clone(),
                )
                .await?;
            }
        } else {
            self.partial_in_flight = false;
            if result.failed || result.text.is_empty() {
                return Ok(());
            }
            if !self.is_user_speaking {
                // Stale partial that arrived after SpeechEnded — drop.
                return Ok(());
            }
            self.event_tx
                .send(PipelineEvent::PartialTranscript {
                    text: result.text,
                    at: result.emitted_at,
                })
                .await?;
        }
        Ok(())
    }
}

/// Kick off a Brain response. Spawned task pulls string chunks from
/// the brain's output mpsc, runs a `SentenceAccumulator` over them to
/// bucket into sentences for TTS, and emits the same event shape a
/// Direct-mode LLM run would.
#[allow(clippy::too_many_arguments)]
async fn spawn_brain_run<B: Brain + Send + 'static>(
    brain: Arc<Mutex<B>>,
    user_text: String,
    event_tx: mpsc::Sender<PipelineEvent>,
    barge: BargeInController,
    speech_started_at: Instant,
    speech_ended_at: Instant,
    stt_final_latency: Duration,
    bot_response_in_flight: Arc<AtomicBool>,
) -> Result<()> {
    let turn_id = barge.reset_for_new_generation();
    let abort_signal = barge.abort_flag();
    let controller = barge;

    let (chunk_tx, mut chunk_rx) = mpsc::channel::<String>(32);
    {
        let mut guard = brain.lock().await;
        guard.respond(user_text, chunk_tx, abort_signal)?;
    }
    // Brain has launched — flag the response as in flight so the next
    // SpeechStarted can flag itself as a barge-in. Cleared when the
    // brain finishes naturally (chunk_rx closes).
    bot_response_in_flight.store(true, Ordering::Release);

    tokio::spawn(async move {
        let mut first_token_at: Option<Instant> = None;
        let mut first_sentence_at: Option<Instant> = None;
        let mut accumulator = crate::inference::traits::SentenceAccumulator::new();

        while let Some(chunk) = chunk_rx.recv().await {
            if controller.generation() != turn_id {
                return;
            }
            let now = Instant::now();
            if first_token_at.is_none() {
                first_token_at = Some(now);
            }
            // Forward as a single LlmToken (the chunk may be multiple
            // words). The consumer can either display it raw or let
            // the accumulator collapse to sentences.
            if event_tx
                .send(PipelineEvent::LlmToken {
                    text: chunk.clone(),
                    at: now,
                    turn_id,
                })
                .await
                .is_err()
            {
                return;
            }
            if let Some(sentence) = accumulator.push(&chunk) {
                let sent_at = Instant::now();
                if first_sentence_at.is_none() {
                    first_sentence_at = Some(sent_at);
                }
                if event_tx
                    .send(PipelineEvent::LlmSentence {
                        text: sentence,
                        at: sent_at,
                        turn_id,
                    })
                    .await
                    .is_err()
                {
                    return;
                }
            }
        }

        // Brain finished — flush any trailing text as a final sentence
        // so the TTS worker speaks the whole reply.
        if let Some(tail) = accumulator.flush() {
            let sent_at = Instant::now();
            if first_sentence_at.is_none() {
                first_sentence_at = Some(sent_at);
            }
            let _ = event_tx
                .send(PipelineEvent::LlmSentence {
                    text: tail,
                    at: sent_at,
                    turn_id,
                })
                .await;
        }

        // Brain run wrapped — clear the response-in-flight flag so the
        // next SpeechStarted doesn't spuriously log a barge-in. We
        // clear unconditionally (even on aborted-generation early
        // return below) because the brain has stopped producing.
        bot_response_in_flight.store(false, Ordering::Release);
        // Suppress the turn's metrics if this came from an aborted
        // generation (matches Direct-mode behaviour).
        if controller.generation() != turn_id {
            return;
        }
        let now = Instant::now();
        let _ = event_tx
            .send(PipelineEvent::LlmFinished {
                at: now,
                turn_id,
                reason: FinishReason::EndOfStream,
            })
            .await;
        let metrics = TurnMetrics {
            turn_id,
            speech_started_at: speech_started_at.into(),
            speech_ended_at: speech_ended_at.into(),
            stt_final_latency,
            llm_ttft: first_token_at.map(|t| t.saturating_duration_since(speech_ended_at)),
            llm_first_sentence: first_sentence_at
                .map(|t| t.saturating_duration_since(speech_ended_at)),
            llm_total: now.saturating_duration_since(speech_ended_at),
            speculation_hit: None,
            finish_reason: Some(FinishReason::EndOfStream),
            // Brains wrap user-supplied response code — we have no
            // window into whatever LLM calls they make internally. The
            // pipeline surfaces the metric but leaves it `None` here.
            prompt_tokens_reused: None,
            prompt_tokens_new: None,
            // MCP isn't wired in Brain mode (the in-process MCP server
            // adapter is deferred future work). Brain-mode turns don't
            // dispatch MCP tool calls.
            mcp_dispatch_ms: None,
        };
        let _ = event_tx.send(PipelineEvent::TurnMetrics(metrics)).await;
    });
    Ok(())
}

// Silence unused-import warning on TokenFrame; it's the intended
// consumer of LlmEvent::Token in the Direct-mode path and also used
// in brain tests.
const _: fn() = || {
    let _ = TokenFrame::now("");
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::vad::{VadDecision, VadProvider};
    use crate::inference::traits::{SttProvider, Transcript};

    struct ToggleVad {
        flip: bool,
    }
    impl VadProvider for ToggleVad {
        fn process(&mut self, _frame: &AudioFrame) -> Result<VadDecision> {
            self.flip = !self.flip;
            let state = if self.flip {
                VadState::Speech
            } else {
                VadState::Silence
            };
            let p = if self.flip { 1.0 } else { 0.0 };
            Ok(VadDecision::new(state, p))
        }
    }

    struct CannedStt;
    impl SttProvider for CannedStt {
        fn push_audio(&mut self, _: &AudioFrame) {}
        fn clear_buffer(&mut self) {}
        fn set_start_offset(&mut self) {}
        fn transcribe(&mut self, _is_final: bool) -> Result<Transcript> {
            Ok(Transcript::now("hello".into(), true))
        }
    }

    struct EchoBrain;
    impl Brain for EchoBrain {
        fn respond(
            &mut self,
            user_text: String,
            tx: mpsc::Sender<String>,
            _abort: Arc<std::sync::atomic::AtomicBool>,
        ) -> Result<()> {
            tokio::spawn(async move {
                let _ = tx.send(format!("You said {user_text}.")).await;
            });
            Ok(())
        }
    }

    async fn drain<T>(rx: &mut mpsc::Receiver<T>, timeout: Duration) -> Vec<T> {
        let deadline = tokio::time::Instant::now() + timeout;
        let mut out = Vec::new();
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, rx.recv()).await {
                Ok(Some(ev)) => out.push(ev),
                _ => break,
            }
        }
        out
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn brain_pipeline_runs_full_turn() {
        let (tx, mut rx) = mpsc::channel(64);
        let pipeline = BrainPipeline::new(ToggleVad { flip: false }, CannedStt, EchoBrain, tx);
        let (audio_tx, audio_rx) = mpsc::channel::<AudioFrame>(8);
        let pump = tokio::spawn(async move { pipeline.run_loop(audio_rx).await.ok() });

        let frame = AudioFrame::new_mono(vec![0.0; 512], 16_000);
        // ToggleVad alternates per call — first frame -> Speech
        // (SpeechStarted), second frame -> Silence (SpeechEnded ->
        // worker -> FinalTranscript -> brain run).
        audio_tx.send(frame.clone()).await.unwrap();
        audio_tx.send(frame).await.unwrap();

        let events = drain(&mut rx, Duration::from_millis(500)).await;
        let has_speech_started = events
            .iter()
            .any(|e| matches!(e, PipelineEvent::SpeechStarted { .. }));
        let has_final_transcript = events
            .iter()
            .any(|e| matches!(e, PipelineEvent::FinalTranscript { text, .. } if text == "hello"));
        let has_llm_token = events
            .iter()
            .any(|e| matches!(e, PipelineEvent::LlmToken { text, .. } if text.contains("hello")));
        let has_sentence = events
            .iter()
            .any(|e| matches!(e, PipelineEvent::LlmSentence { .. }));
        let has_finished = events
            .iter()
            .any(|e| matches!(e, PipelineEvent::LlmFinished { .. }));
        let has_metrics = events
            .iter()
            .any(|e| matches!(e, PipelineEvent::TurnMetrics(_)));

        assert!(has_speech_started);
        assert!(has_final_transcript);
        assert!(has_llm_token, "brain chunk should surface as LlmToken");
        assert!(has_sentence, "sentence accumulator should emit on flush");
        assert!(has_finished);
        assert!(has_metrics);

        drop(audio_tx);
        let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;
    }
}
