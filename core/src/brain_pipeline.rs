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
//! `LlmToken` (from the SentenceAccumulator) / `LlmSentence` /
//! `LlmFinished` / `TurnMetrics`.

use crate::audio::barge_in::BargeInController;
use crate::audio::vad::{VadProvider, VadState};
use crate::inference::brain::Brain;
use crate::inference::llm::FinishReason;
use crate::inference::stt::SttProvider;
use crate::media::{AudioFrame, TokenFrame};
use crate::pipeline::{PipelineEvent, TurnMetrics};
use anyhow::Result;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio::sync::Mutex;

const PARTIAL_INTERVAL: Duration = Duration::from_millis(200);

struct TurnTimer {
    speech_started_at: Instant,
}

pub struct BrainPipeline<V, S, B>
where
    V: VadProvider + Send + 'static,
    S: SttProvider + Send + 'static,
    B: Brain + Send + 'static,
{
    vad: Arc<Mutex<V>>,
    stt: Arc<Mutex<S>>,
    brain: Arc<Mutex<B>>,
    event_tx: mpsc::Sender<PipelineEvent>,
    is_user_speaking: bool,
    last_partial_at: Option<Instant>,
    barge_in: BargeInController,
    current_turn: Option<TurnTimer>,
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
            stt: Arc::new(Mutex::new(stt)),
            brain: Arc::new(Mutex::new(brain)),
            event_tx,
            is_user_speaking: false,
            last_partial_at: None,
            barge_in: BargeInController::new(),
            current_turn: None,
        }
    }

    pub fn barge_in(&self) -> BargeInController {
        self.barge_in.clone()
    }

    pub async fn run_loop(mut self, mut audio_rx: mpsc::Receiver<AudioFrame>) -> Result<()> {
        while let Some(frame) = audio_rx.recv().await {
            if self.process_audio(frame).await.is_err() {
                break;
            }
        }
        Ok(())
    }

    async fn process_audio(&mut self, frame: AudioFrame) -> Result<()> {
        enum Decision {
            None,
            SpeechStarted,
            SpeechEnded {
                text: String,
                speech_ended_at: Instant,
                final_at: Instant,
            },
            Partial {
                text: String,
                emitted_at: Instant,
                now: Instant,
            },
        }

        let (decision, probability) = {
            let mut vad = self.vad.lock().await;
            let mut stt = self.stt.lock().await;
            stt.push_audio(&frame);
            let vad_decision = vad.process(&frame)?;
            let d = match (self.is_user_speaking, vad_decision.state) {
                (false, VadState::Speech) => {
                    stt.set_start_offset();
                    Decision::SpeechStarted
                }
                (true, VadState::Silence) => {
                    let speech_ended_at = Instant::now();
                    let transcript = stt.transcribe(true)?;
                    Decision::SpeechEnded {
                        text: transcript.text,
                        speech_ended_at,
                        final_at: transcript.emitted_at,
                    }
                }
                (true, VadState::Speech) => {
                    let now = Instant::now();
                    let due = self
                        .last_partial_at
                        .map(|t| now.duration_since(t) >= PARTIAL_INTERVAL)
                        .unwrap_or(true);
                    if due {
                        self.last_partial_at = Some(now);
                        let transcript = stt.transcribe(false)?;
                        if !transcript.text.is_empty() {
                            Decision::Partial {
                                text: transcript.text,
                                emitted_at: transcript.emitted_at,
                                now,
                            }
                        } else {
                            Decision::None
                        }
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
                self.barge_in.trigger();
                self.current_turn = Some(TurnTimer {
                    speech_started_at: now,
                });
                self.event_tx
                    .send(PipelineEvent::SpeechStarted { at: now })
                    .await?;
            }
            Decision::SpeechEnded {
                text,
                speech_ended_at,
                final_at,
            } => {
                self.is_user_speaking = false;
                self.last_partial_at = None;
                self.event_tx
                    .send(PipelineEvent::FinalTranscript {
                        text: text.clone(),
                        at: final_at,
                    })
                    .await?;
                self.event_tx
                    .send(PipelineEvent::SpeechEnded { at: speech_ended_at })
                    .await?;

                let speech_started_at = self
                    .current_turn
                    .as_ref()
                    .map(|t| t.speech_started_at)
                    .unwrap_or(speech_ended_at);
                let stt_final_latency =
                    final_at.saturating_duration_since(speech_ended_at);

                if !text.is_empty() {
                    spawn_brain_run(
                        self.brain.clone(),
                        text,
                        self.event_tx.clone(),
                        self.barge_in.clone(),
                        speech_started_at,
                        speech_ended_at,
                        stt_final_latency,
                    )
                    .await?;
                }
            }
            Decision::Partial { text, emitted_at, .. } => {
                self.event_tx
                    .send(PipelineEvent::PartialTranscript {
                        text,
                        at: emitted_at,
                    })
                    .await?;
            }
        }
        Ok(())
    }
}

/// Kick off a Brain response. Spawned task pulls string chunks from
/// the brain's output mpsc, runs a `SentenceAccumulator` over them to
/// bucket into sentences for TTS, and emits the same event shape a
/// Direct-mode LLM run would.
async fn spawn_brain_run<B: Brain + Send + 'static>(
    brain: Arc<Mutex<B>>,
    user_text: String,
    event_tx: mpsc::Sender<PipelineEvent>,
    barge: BargeInController,
    speech_started_at: Instant,
    speech_ended_at: Instant,
    stt_final_latency: Duration,
) -> Result<()> {
    let turn_id = barge.reset_for_new_generation();
    let abort_signal = barge.abort_flag();
    let controller = barge;

    let (chunk_tx, mut chunk_rx) = mpsc::channel::<String>(32);
    {
        let mut guard = brain.lock().await;
        guard.respond(user_text, chunk_tx, abort_signal)?;
    }

    tokio::spawn(async move {
        let mut first_token_at: Option<Instant> = None;
        let mut first_sentence_at: Option<Instant> = None;
        let mut accumulator =
            crate::inference::llm::SentenceAccumulator::new();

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
            speech_started_at,
            speech_ended_at,
            stt_final_latency,
            llm_ttft: first_token_at.map(|t| t.saturating_duration_since(speech_ended_at)),
            llm_first_sentence: first_sentence_at
                .map(|t| t.saturating_duration_since(speech_ended_at)),
            llm_total: now.saturating_duration_since(speech_ended_at),
            speculation_hit: None,
            finish_reason: Some(FinishReason::EndOfStream),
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
    use crate::inference::stt::{SttProvider, Transcript};

    struct ToggleVad {
        flip: bool,
    }
    impl VadProvider for ToggleVad {
        fn process(
            &mut self,
            _frame: &AudioFrame,
        ) -> Result<VadDecision> {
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

    #[tokio::test]
    async fn brain_pipeline_runs_full_turn() {
        let (tx, mut rx) = mpsc::channel(16);
        let mut pipeline = BrainPipeline::new(ToggleVad { flip: false }, CannedStt, EchoBrain, tx);

        let frame = AudioFrame::new_mono(vec![0.0; 512], 16_000);
        pipeline.process_audio(frame.clone()).await.unwrap();
        pipeline.process_audio(frame).await.unwrap();

        let events = drain(&mut rx, Duration::from_millis(300)).await;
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
    }
}
