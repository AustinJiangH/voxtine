//! Shared audio → VAD → STT scaffolding for both response pipelines.
//!
//! Phase E lifts the audio-side state machine (VAD decision processing,
//! STT command dispatch, partial/final transcript tracking, barge-in
//! triggering) out of the per-mode pipelines so `direct.rs` and
//! `agent.rs` only differ in their **post-FinalTranscript** handling
//! (the LLM event drain vs. the Brain run).
//!
//! ## Scope
//!
//! The module owns:
//!
//! * the `VadProvider`,
//! * the dedicated `SttWorker` command channel (after `spawn_stt`),
//! * the audio-side state machine (`is_user_speaking`, partial / final
//!   request bookkeeping, the speech-start timestamp the LLM/Brain run
//!   stamps onto its `TurnMetrics`),
//! * the `BargeInController` (cloned per pipeline so the engine surface
//!   can also clone it),
//! * the `bot_response_in_flight` flag (read on `SpeechStarted` to log
//!   real interruptions, written by the LLM/Brain forwarder when a
//!   response launches and clears).
//!
//! It emits [`PipelineEvent::SpeechProbability`],
//! [`PipelineEvent::SpeechStarted`], [`PipelineEvent::SpeechEnded`],
//! [`PipelineEvent::PartialTranscript`], and
//! [`PipelineEvent::FinalTranscript`] directly on the pipeline's event
//! channel. Higher-level events (`LlmToken`, `LlmSentence`,
//! `LlmFinished`, `TurnMetrics`) remain the per-mode pipeline's job.
//!
//! Each per-frame / per-result method returns an [`AudioOutcome`] /
//! [`SttOutcome`] so the per-mode pipeline can drive its own divergent
//! reactions (Direct: speculation arming on partials, speculation
//! commit/abort on finals, LLM launch on finals; Agent: Brain launch on
//! finals).
//!
//! ## Behavioural contract preserved from Phase D
//!
//! * `try_send` for `PushAudio` (so STT inference back-pressure can't
//!   stall the audio loop) and for `SpeechProbability` (so a slow
//!   downstream consumer can't block heartbeats / barge-in).
//! * Bounded `partial_in_flight` flag — only one partial Transcribe in
//!   flight at a time; finals are exempt.
//! * `barge_in.trigger()` fires on `SpeechStarted` BEFORE
//!   `SpeechStarted` is emitted on the event channel (so the TTS
//!   sink's flush + the LLM forwarder's stale-generation check observe
//!   the bumped generation no later than any consumer that reads the
//!   event).
//! * `SpeechEnded` fires immediately at VAD-silence — not coupled to
//!   the matching `Transcribe { is_final: true }` completion.

use crate::audio::core::barge_in::BargeInController;
use crate::audio::vad::{VadProvider, VadState};
use crate::engine::pipeline::direct::PipelineEvent;
use crate::inference::traits::SttProvider;
use crate::inference::workers::stt::{self as stt_worker, SttCommand, SttResult};
use crate::media::AudioFrame;
use anyhow::Result;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio::sync::Mutex;

/// Minimum interval between partial-transcript Transcribe runs.
///
/// History:
/// * 200 ms originally — overloaded the worker because each partial
///   was a full 30 s mel encode + O(n²) prefix re-feed.
/// * 3 s as a bridge fix while the per-partial cost was still high
///   (no KV cache, ORT-Whisper CPU EP).
/// * **2 s now**, after GGML+Metal+flash-attention shipped on the
///   primary path and KV-cache merged decoder shipped on the ONNX
///   fallback. Per-partial cost is in the 50-200 ms range, so we
///   could fire much more often — but updating the gray
///   "you're saying X..." bubble multiple times per second is more
///   visual noise than information. 2 s gives a partial roughly
///   every clause boundary in natural speech, which feels live
///   without burning encoder cycles for redundant per-frame re-runs.
pub(crate) const PARTIAL_INTERVAL: Duration = Duration::from_secs(2);

/// Speech-end context held between `SpeechEnded` (VAD-silence) and the
/// matching `Transcribe { is_final: true }` worker result. The pipeline
/// already knows `speech_started_at` / `speech_ended_at` and the
/// request id at SpeechEnded; the transcript text arrives later.
struct PendingFinal {
    request_id: u64,
    speech_started_at: Instant,
    speech_ended_at: Instant,
}

/// Outcome of `Transcription::handle_audio_frame`. Drives pipeline-specific
/// post-VAD reactions (Direct's speculation abort on `SpeechStarted`,
/// for example).
#[derive(Debug)]
pub(crate) enum AudioOutcome {
    /// VAD stayed in the same state (or the partial-due gate didn't
    /// fire). Nothing for the pipeline to react to.
    None,
    /// VAD transitioned silence → speech. `Transcription` has already
    /// triggered barge-in, set its internal speaking flag, sent
    /// `SetStartOffset` to the worker, and emitted
    /// `PipelineEvent::SpeechStarted`. The pipeline should run its
    /// own SpeechStarted reactions (Direct: abort speculation; both:
    /// log if `was_responding`).
    SpeechStarted {
        /// The value of `bot_response_in_flight` BEFORE the
        /// Transcription cleared it. `true` means the user spoke while a
        /// response was being generated → real barge-in. The pipeline
        /// uses this for its barge-in log.
        was_responding: bool,
    },
    /// VAD transitioned speech → silence. `Transcription` has emitted
    /// `PipelineEvent::SpeechEnded` and queued the matching
    /// `Transcribe { is_final: true }` on the worker. The matching
    /// final transcript will arrive as `SttOutcome::Final` with the
    /// concrete `speech_started_at` / `speech_ended_at` already
    /// stamped on it — pipelines need only react to that event, not
    /// to this one. Carries the timestamps for tests / observers /
    /// future direct-mode code paths that want to reset transient
    /// per-turn state at SpeechEnded.
    SpeechEnded {
        #[allow(dead_code)]
        speech_started_at: Instant,
        #[allow(dead_code)]
        speech_ended_at: Instant,
    },
}

/// Outcome of `Transcription::handle_stt_result`. Drives pipeline-specific
/// post-STT reactions (Direct: speculation commit/abort + LLM launch;
/// Agent: Brain launch).
#[derive(Debug)]
pub(crate) enum SttOutcome {
    /// Result was a duplicate / out-of-order / stale-after-SpeechEnded
    /// or partial that didn't survive its filters. Nothing to do.
    None,
    /// Final transcript arrived. `Transcription` already emitted
    /// `PipelineEvent::FinalTranscript`. The pipeline must launch its
    /// LLM / Brain run from `text`. `failed_or_empty` is a
    /// pre-computed convenience for the Direct path's "abort
    /// speculation, do not launch LLM" branch.
    Final {
        text: String,
        speech_started_at: Instant,
        speech_ended_at: Instant,
        stt_final_latency: Duration,
        failed_or_empty: bool,
    },
    /// Partial transcript arrived. `Transcription` already emitted
    /// `PipelineEvent::PartialTranscript`. The pipeline can use the
    /// text to drive its own speculation-stability tracking. `at` is
    /// the worker's emit timestamp, retained for symmetry with
    /// `Final` and for tests that assert ordering.
    Partial {
        text: String,
        #[allow(dead_code)]
        at: Instant,
    },
}

/// Shared audio / VAD / STT state lifted out of the per-mode pipelines.
///
/// The pipeline owns the Transcription; the Transcription holds the VAD provider,
/// the STT command channel (post-spawn), the BargeInController, and the
/// audio-side state machine. The pipeline drives it via
/// [`Transcription::handle_audio_frame`] and [`Transcription::handle_stt_result`].
pub(crate) struct Transcription<V>
where
    V: VadProvider + Send + 'static,
{
    /// VAD provider. Held inside an `Arc<Mutex>` for the same reason
    /// the pre-lift pipelines did: tests want to flip mock state from
    /// outside the run-loop task. Not strictly necessary in production
    /// (the run-loop is the only writer) but keeping the shape avoids
    /// rewriting every test.
    vad: Arc<Mutex<V>>,
    /// Pipeline-shared event channel. `Transcription` only emits the
    /// audio-side events (probability, speech start/end, transcripts);
    /// LLM/Brain events come from the per-mode pipeline.
    event_tx: mpsc::Sender<PipelineEvent>,
    /// Cloned + handed out via `barge_in()`; triggered on
    /// `SpeechStarted`.
    barge_in: BargeInController,
    /// Read on SpeechStarted to decide whether the transition is a
    /// "real" interruption (so the pipeline can decide whether to log
    /// it). Written by the per-mode LLM/Brain forwarder when a
    /// response launches / completes. Cloned + exposed via
    /// `bot_response_in_flight()` so the LLM/Brain side can share
    /// the same atomic.
    bot_response_in_flight: Arc<AtomicBool>,
    /// VAD's "user is mid-utterance" flag. Drives the partial-due
    /// gate and the SpeechEnded transition.
    is_user_speaking: bool,
    /// Wall-clock of the last partial Transcribe issued. Throttled by
    /// `PARTIAL_INTERVAL`.
    last_partial_at: Option<Instant>,
    /// Set true between issuing a partial Transcribe and its result
    /// arriving. While set, additional partial-due triggers are
    /// dropped — keeps the worker queue from filling.
    partial_in_flight: bool,
    /// Speech-end context awaiting its matching final result.
    pending_final: Option<PendingFinal>,
    /// SpeechStarted timestamp, retained to stamp on
    /// `SpeechEnded` / Final-transcript outcomes so the LLM/Brain run
    /// can compute `stt_final_latency` etc.
    speech_started_at: Option<Instant>,
    /// Monotonic id stamped onto each `SttCommand::Transcribe`. The
    /// matching `SttResult` echoes the id back so the pipeline can
    /// correlate late results with the request that triggered them.
    next_stt_request_id: u64,
}

impl<V> Transcription<V>
where
    V: VadProvider + Send + 'static,
{
    /// Construct an unspawned Transcription. The STT worker is launched
    /// separately by [`Transcription::spawn_stt`] inside the pipeline's
    /// `run_loop`.
    pub(crate) fn new(vad: V, event_tx: mpsc::Sender<PipelineEvent>) -> Self {
        Self {
            vad: Arc::new(Mutex::new(vad)),
            event_tx,
            barge_in: BargeInController::new(),
            bot_response_in_flight: Arc::new(AtomicBool::new(false)),
            is_user_speaking: false,
            last_partial_at: None,
            partial_in_flight: false,
            pending_final: None,
            speech_started_at: None,
            next_stt_request_id: 0,
        }
    }

    /// Cheap clone of the BargeInController. Pipelines hand this out
    /// to the engine surface so callers can flush TTS sinks.
    pub(crate) fn barge_in(&self) -> BargeInController {
        self.barge_in.clone()
    }

    /// Cheap clone of the bot-response-in-flight flag. The per-mode
    /// LLM/Brain forwarder holds this clone and stores `true` at
    /// generation launch, `false` at natural completion.
    pub(crate) fn bot_response_in_flight(&self) -> Arc<AtomicBool> {
        self.bot_response_in_flight.clone()
    }

    /// Wall-clock of the most recent SpeechStarted, or `None` if no
    /// speech turn is active. Read by Direct mode when arming a
    /// speculative LLM run on a stable partial — the speculation needs
    /// to stamp `speech_started_at` on its eventual `TurnMetrics` even
    /// though the speculation can launch before SpeechEnded.
    pub(crate) fn speech_started_at(&self) -> Option<Instant> {
        self.speech_started_at
    }

    /// Direct-clone of the VAD provider's mutex handle. Tests use this
    /// to flip mock VAD state from outside the run-loop task; production
    /// code shouldn't need it.
    #[cfg(test)]
    pub(crate) fn vad_handle(&self) -> Arc<Mutex<V>> {
        self.vad.clone()
    }

    /// Spawn the dedicated `SttWorker`. Returns the result receiver the
    /// pipeline's `run_loop` will `select!` on. The command sender is
    /// returned separately so the pipeline can pass it back into
    /// `handle_audio_frame`.
    pub(crate) fn spawn_stt<S: SttProvider + Send + 'static>(
        stt: S,
        cmd_capacity: usize,
        result_capacity: usize,
    ) -> (mpsc::Sender<SttCommand>, mpsc::Receiver<SttResult>) {
        stt_worker::spawn(stt, cmd_capacity, result_capacity)
    }

    /// Reset the audio-side per-turn state. Called by the per-mode
    /// pipeline at conversation-end so a stale `pending_final` /
    /// `partial_in_flight` from the just-ended conversation can't
    /// corrupt the next one's first turn.
    ///
    /// Does NOT touch `bot_response_in_flight` — the LLM/Brain forwarder
    /// owns that lifecycle (it'll be cleared on natural completion or
    /// stay set if a response was aborted, in which case the next
    /// SpeechStarted's swap-false will clear it correctly).
    pub(crate) fn reset_per_turn_state(&mut self) {
        self.is_user_speaking = false;
        self.last_partial_at = None;
        self.partial_in_flight = false;
        self.pending_final = None;
        self.speech_started_at = None;
    }

    fn next_request_id(&mut self) -> u64 {
        let id = self.next_stt_request_id;
        self.next_stt_request_id = self.next_stt_request_id.wrapping_add(1);
        id
    }

    /// Audio-side handler: VAD + state machine + STT command emission.
    ///
    /// Cheap by design — every expensive thing (Whisper inference) runs
    /// on the `SttWorker`'s blocking pool. The only awaits here are the
    /// VAD lock (uncontended in practice) and the rare-but-blocking
    /// `SetStartOffset` / final-`Transcribe` sends; per-frame
    /// `PushAudio` and `SpeechProbability` use `try_send` so STT or
    /// downstream backpressure can't stall the audio loop.
    pub(crate) async fn handle_audio_frame(
        &mut self,
        frame: AudioFrame,
        stt_cmd_tx: &mpsc::Sender<SttCommand>,
    ) -> Result<AudioOutcome> {
        // Decision is computed under the VAD lock then the guard is
        // dropped before any self-mutating work. Mirrors the pre-lift
        // structure exactly.
        enum Decision {
            None,
            SpeechStarted,
            SpeechEnded { speech_ended_at: Instant },
            PartialDue,
        }

        // Forward the audio to the worker for buffering. `try_send` is
        // deliberate: an in-flight Transcribe holds up the worker
        // serially, so under `.send(…).await` that backpressure
        // propagates straight into the audio loop — `vad.process()`
        // stops being called, heartbeats stop, and barge-in cannot
        // fire. Field-observed as 30+ s of wedged audio ingress while
        // the bot was speaking over a long response.
        //
        // Dropping frames here is safe: the STT engine's audio_buffer
        // will be missing ~10 ms of samples per drop, but speech is
        // highly redundant at that scale; the 200 ms pre-roll cushion
        // in `set_start_offset` gives the next utterance plenty of
        // runway even if a handful of frames were dropped right before
        // SpeechStarted.
        use tokio::sync::mpsc::error::TrySendError;
        match stt_cmd_tx.try_send(SttCommand::PushAudio(frame.clone())) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                tracing::trace!("stt worker cmd channel full; dropping audio frame");
            }
            Err(TrySendError::Closed(_)) => {
                return Err(anyhow::anyhow!("stt worker channel closed"));
            }
        }

        let (decision, vad_probability) = {
            let mut vad = self.vad.lock().await;
            let vad_decision = vad.process(&frame)?;
            let vad_state = vad_decision.state;

            let d = match (self.is_user_speaking, vad_state) {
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

        // Emit the per-frame probability via try_send. Audio-cadence
        // event; losing one is harmless (VAD state is held in the VAD
        // itself, not in the SpeechProbability stream). `.send().await`
        // here would propagate downstream backpressure straight into
        // this loop — the field-observed symptom was heartbeats going
        // silent for 5–7 s during long bot responses.
        let _ = self.event_tx.try_send(PipelineEvent::SpeechProbability {
            value: vad_probability,
            at: Instant::now(),
        });

        match decision {
            Decision::None => Ok(AudioOutcome::None),
            Decision::SpeechStarted => {
                let now = Instant::now();
                self.is_user_speaking = true;
                self.last_partial_at = None;
                self.partial_in_flight = false;
                // Read BEFORE trigger so the caller knows whether this
                // transition actually interrupted something. Use Acquire
                // to pair with the Release-store the LLM/Brain forwarder
                // makes when it sets the flag at turn launch.
                let was_responding = self.bot_response_in_flight.swap(false, Ordering::AcqRel);
                // **Ordering note for the SpeculationForwarder safety
                // argument** — Direct mode runs `abort_speculation()` on
                // the `AudioOutcome::SpeechStarted` return path AFTER
                // we've already emitted `PipelineEvent::SpeechStarted`
                // here. That window (between the trigger below and the
                // caller's abort_speculation) is safe because:
                //
                // 1. `barge_in.trigger()` does Release-store on both
                //    `aborted` and `generation` (see `audio/core/
                //    barge_in.rs::trigger`).
                // 2. The speculation forwarder reads
                //    `controller.generation()` with Acquire ordering
                //    on every per-event branch BEFORE emitting a
                //    committed/passthrough event.
                // 3. The forwarder's pre-commit phase is BUFFERING —
                //    it pushes to its own Vec and emits NOTHING. So
                //    even if a token arrives in the reorder window,
                //    it can only buffer; it can't reach the engine.
                // 4. Once `abort_speculation()` runs (next line on
                //    the caller's task), the forwarder's next
                //    iteration sees `abort_flag = true` and exits;
                //    its buffered events drop on the floor.
                //
                // Future maintainers: if you change the forwarder's
                // pre-commit emission policy, re-prove this invariant
                // or move `abort_speculation()` back ahead of
                // SpeechStarted-emit. See
                // `pipeline/direct.rs::SpeculationForwarder` for the
                // forwarder source.
                self.barge_in.trigger();
                self.speech_started_at = Some(now);
                // Tell the worker the active utterance starts here.
                let _ = stt_cmd_tx.send(SttCommand::SetStartOffset).await;
                self.event_tx
                    .send(PipelineEvent::SpeechStarted { at: now })
                    .await?;
                Ok(AudioOutcome::SpeechStarted { was_responding })
            }
            Decision::SpeechEnded { speech_ended_at } => {
                self.is_user_speaking = false;
                self.last_partial_at = None;
                // Don't reset partial_in_flight — the worker's result
                // will arrive shortly and gets handled (and ignored as
                // post-final noise) in `handle_stt_result`.

                // SpeechEnded fires immediately at VAD-silence,
                // decoupled from the FinalTranscript that the worker
                // will produce some time later.
                self.event_tx
                    .send(PipelineEvent::SpeechEnded {
                        at: speech_ended_at,
                    })
                    .await?;

                let speech_started_at = self.speech_started_at.unwrap_or(speech_ended_at);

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
                Ok(AudioOutcome::SpeechEnded {
                    speech_started_at,
                    speech_ended_at,
                })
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
                Ok(AudioOutcome::None)
            }
        }
    }

    /// Result-side handler: emit transcripts and produce an outcome
    /// the per-mode pipeline can act on (LLM launch / speculation
    /// commit on finals; Brain launch on finals; partial-stability
    /// tracking on partials).
    pub(crate) async fn handle_stt_result(&mut self, result: SttResult) -> Result<SttOutcome> {
        if result.is_final {
            // Late or duplicated finals (request_id mismatch) drop on
            // the floor — only the most recent SpeechEnded has a
            // pending final to land into.
            let pending = match self.pending_final.take() {
                Some(p) if p.request_id == result.request_id => p,
                Some(p) => {
                    log::warn!(
                        "stt worker: received final result {} but pending final is {}; dropping",
                        result.request_id,
                        p.request_id
                    );
                    self.pending_final = Some(p);
                    return Ok(SttOutcome::None);
                }
                None => {
                    log::warn!(
                        "stt worker: received unexpected final result {} with no pending final",
                        result.request_id
                    );
                    return Ok(SttOutcome::None);
                }
            };

            let text = result.text;
            let final_at = result.emitted_at;
            let speech_ended_at = pending.speech_ended_at;
            let speech_started_at = pending.speech_started_at;

            self.event_tx
                .send(PipelineEvent::FinalTranscript {
                    text: text.clone(),
                    at: final_at,
                })
                .await?;

            let stt_final_latency = final_at.saturating_duration_since(speech_ended_at);
            let failed_or_empty = result.failed || text.is_empty();

            Ok(SttOutcome::Final {
                text,
                speech_started_at,
                speech_ended_at,
                stt_final_latency,
                failed_or_empty,
            })
        } else {
            // Partial. Always clear the in-flight flag, even on
            // failure / empty text, so subsequent partial-due triggers
            // can fire.
            self.partial_in_flight = false;
            if result.failed || result.text.is_empty() {
                return Ok(SttOutcome::None);
            }

            // Stale partials that arrive after SpeechEnded are dropped
            // — `last_partial_at` is reset on SpeechEnded so the
            // is_user_speaking gate is the right one.
            if !self.is_user_speaking {
                return Ok(SttOutcome::None);
            }

            let text = result.text;
            self.event_tx
                .send(PipelineEvent::PartialTranscript {
                    text: text.clone(),
                    at: result.emitted_at,
                })
                .await?;

            Ok(SttOutcome::Partial {
                text,
                at: result.emitted_at,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::vad::{VadDecision, VadProvider};
    use crate::inference::traits::{SttProvider, Transcript};

    /// VAD whose state is externally controlled. Mirrors the test
    /// infrastructure both pipelines use so the transcription's tests can
    /// drive the same behavioural shape.
    struct ToggleVad {
        is_speech: bool,
    }
    impl VadProvider for ToggleVad {
        fn process(&mut self, _frame: &AudioFrame) -> Result<VadDecision> {
            let state = if self.is_speech {
                VadState::Speech
            } else {
                VadState::Silence
            };
            let p = if self.is_speech { 1.0 } else { 0.0 };
            Ok(VadDecision::new(state, p))
        }
    }

    /// STT that returns a fixed transcript.
    struct CannedStt {
        text: String,
    }
    impl SttProvider for CannedStt {
        fn push_audio(&mut self, _: &AudioFrame) {}
        fn clear_buffer(&mut self) {}
        fn set_start_offset(&mut self) {}
        fn transcribe(&mut self, _is_final: bool) -> Result<Transcript> {
            Ok(Transcript::now(self.text.clone(), true))
        }
    }

    fn frame() -> AudioFrame {
        AudioFrame::new_mono(vec![0.0; 512], 16_000)
    }

    /// Drain events from `rx` for `timeout`, collecting all that arrive.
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

    /// Single audio frame in silence-state — no SpeechStarted, but
    /// SpeechProbability MUST fire.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn audio_frame_emits_speech_probability() {
        let (tx, mut rx) = mpsc::channel::<PipelineEvent>(16);
        let mut io = Transcription::new(ToggleVad { is_speech: false }, tx);
        let (cmd_tx, _cmd_rx) = mpsc::channel::<SttCommand>(8);
        let outcome = io.handle_audio_frame(frame(), &cmd_tx).await.unwrap();
        assert!(matches!(outcome, AudioOutcome::None));
        let events = drain(&mut rx, Duration::from_millis(50)).await;
        assert!(
            events
                .iter()
                .any(|e| matches!(e, PipelineEvent::SpeechProbability { .. })),
            "expected SpeechProbability in {events:?}"
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, PipelineEvent::SpeechStarted { .. })),
            "did not expect SpeechStarted in silence: {events:?}"
        );
    }

    /// VAD threshold crossing: one frame of speech produces
    /// `SpeechStarted`, the next frame in silence produces
    /// `SpeechEnded`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn vad_threshold_crossing_emits_started_then_ended() {
        let (tx, mut rx) = mpsc::channel::<PipelineEvent>(64);
        let mut io = Transcription::new(ToggleVad { is_speech: true }, tx);
        let (cmd_tx, mut cmd_rx) = mpsc::channel::<SttCommand>(16);

        // Drain commands so the worker channel never fills up.
        tokio::spawn(async move { while cmd_rx.recv().await.is_some() {} });

        // Frame 1: speech.
        let outcome = io.handle_audio_frame(frame(), &cmd_tx).await.unwrap();
        assert!(matches!(outcome, AudioOutcome::SpeechStarted { .. }));

        // Frame 2: silence.
        {
            let mut g = io.vad.lock().await;
            g.is_speech = false;
        }
        let outcome = io.handle_audio_frame(frame(), &cmd_tx).await.unwrap();
        assert!(
            matches!(outcome, AudioOutcome::SpeechEnded { .. }),
            "expected SpeechEnded outcome, got {outcome:?}"
        );

        let events = drain(&mut rx, Duration::from_millis(100)).await;
        let saw_started = events
            .iter()
            .any(|e| matches!(e, PipelineEvent::SpeechStarted { .. }));
        let saw_ended = events
            .iter()
            .any(|e| matches!(e, PipelineEvent::SpeechEnded { .. }));
        assert!(saw_started, "expected SpeechStarted in {events:?}");
        assert!(saw_ended, "expected SpeechEnded in {events:?}");
    }

    /// SpeechStarted MUST trigger barge-in BEFORE emitting the event.
    /// Without this, a TTS sink wouldn't see the bumped generation in
    /// time to drop in-flight playback frames.
    ///
    /// NB: this test reads `barge.generation()` on the SAME task that
    /// just called `handle_audio_frame`, so it doesn't exercise the
    /// cross-thread visibility guarantee — it only verifies the
    /// trigger actually fires inside the SpeechStarted branch.
    /// The cross-thread Release-store ↔ Acquire-load synchronisation
    /// is covered by `BargeInController`'s own tests in
    /// `audio/core/barge_in.rs`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn speech_started_triggers_barge_in() {
        let (tx, mut _rx) = mpsc::channel::<PipelineEvent>(16);
        let mut io = Transcription::new(ToggleVad { is_speech: true }, tx);
        let (cmd_tx, mut cmd_rx) = mpsc::channel::<SttCommand>(16);
        tokio::spawn(async move { while cmd_rx.recv().await.is_some() {} });

        let barge = io.barge_in();
        let g_before = barge.generation();
        let _ = io.handle_audio_frame(frame(), &cmd_tx).await.unwrap();
        let g_after = barge.generation();
        assert!(
            g_after > g_before,
            "barge_in.generation must bump on SpeechStarted (was {g_before}, now {g_after})"
        );
        assert!(
            barge.is_aborted(),
            "barge_in.is_aborted must be set after SpeechStarted"
        );
    }

    /// `was_responding` reflects the in-flight flag's state at
    /// SpeechStarted entry, and the Transcription clears the flag for the
    /// caller. Mirrors the pre-lift swap-false-on-AcqRel behaviour.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn speech_started_outcome_carries_was_responding_flag() {
        let (tx, mut _rx) = mpsc::channel::<PipelineEvent>(16);
        let mut io = Transcription::new(ToggleVad { is_speech: true }, tx);
        let (cmd_tx, mut cmd_rx) = mpsc::channel::<SttCommand>(16);
        tokio::spawn(async move { while cmd_rx.recv().await.is_some() {} });

        // Simulate the LLM/Brain forwarder having marked a response in
        // flight — the next SpeechStarted should report was_responding.
        io.bot_response_in_flight().store(true, Ordering::Release);
        let outcome = io.handle_audio_frame(frame(), &cmd_tx).await.unwrap();
        match outcome {
            AudioOutcome::SpeechStarted { was_responding } => {
                assert!(
                    was_responding,
                    "transcription must report the in-flight flag"
                );
            }
            other => panic!("expected SpeechStarted, got {other:?}"),
        }
        assert!(
            !io.bot_response_in_flight().load(Ordering::Acquire),
            "transcription must clear the in-flight flag during SpeechStarted"
        );
    }

    /// End-to-end: feed two frames + an STT result through the transcription
    /// and observe a FinalTranscript with the expected text + an
    /// SttOutcome::Final.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn final_transcript_carries_through_to_outcome() {
        let (tx, mut rx) = mpsc::channel::<PipelineEvent>(64);
        let mut io = Transcription::new(ToggleVad { is_speech: true }, tx);
        let (cmd_tx, _result_rx) = Transcription::<ToggleVad>::spawn_stt(
            CannedStt {
                text: "hello world".into(),
            },
            32,
            16,
        );

        // Frame 1: enter speech.
        let _ = io.handle_audio_frame(frame(), &cmd_tx).await.unwrap();
        // Frame 2: silence — fires SpeechEnded + queues final.
        {
            let mut g = io.vad.lock().await;
            g.is_speech = false;
        }
        let outcome = io.handle_audio_frame(frame(), &cmd_tx).await.unwrap();
        assert!(matches!(outcome, AudioOutcome::SpeechEnded { .. }));

        // Hand-roll a fake STT result instead of reading from the
        // worker — keeps this test independent of worker timing.
        let result = SttResult {
            request_id: 0, // matches the first request id (next_stt_request_id starts at 0)
            is_final: true,
            text: "hello world".into(),
            emitted_at: Instant::now(),
            failed: false,
        };
        let outcome = io.handle_stt_result(result).await.unwrap();
        match outcome {
            SttOutcome::Final {
                text,
                failed_or_empty,
                ..
            } => {
                assert_eq!(text, "hello world");
                assert!(!failed_or_empty);
            }
            other => panic!("expected SttOutcome::Final, got {other:?}"),
        }

        let events = drain(&mut rx, Duration::from_millis(50)).await;
        let final_text = events.iter().find_map(|e| match e {
            PipelineEvent::FinalTranscript { text, .. } => Some(text.clone()),
            _ => None,
        });
        assert_eq!(final_text.as_deref(), Some("hello world"));
    }

    /// A partial-result for an utterance the user is still mid-way
    /// through emits PartialTranscript + SttOutcome::Partial. After
    /// SpeechEnded the same partial gets dropped (stale).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn partial_transcript_emitted_only_while_user_speaking() {
        let (tx, mut rx) = mpsc::channel::<PipelineEvent>(64);
        let mut io = Transcription::new(ToggleVad { is_speech: true }, tx);
        let (cmd_tx, mut cmd_rx) = mpsc::channel::<SttCommand>(16);
        tokio::spawn(async move { while cmd_rx.recv().await.is_some() {} });

        // Enter speech so is_user_speaking flips true.
        let _ = io.handle_audio_frame(frame(), &cmd_tx).await.unwrap();

        // Mid-utterance partial.
        let result = SttResult {
            request_id: 99,
            is_final: false,
            text: "mid".into(),
            emitted_at: Instant::now(),
            failed: false,
        };
        let outcome = io.handle_stt_result(result).await.unwrap();
        match outcome {
            SttOutcome::Partial { text, .. } => assert_eq!(text, "mid"),
            other => panic!("expected SttOutcome::Partial, got {other:?}"),
        }
        let events = drain(&mut rx, Duration::from_millis(50)).await;
        assert!(events
            .iter()
            .any(|e| matches!(e, PipelineEvent::PartialTranscript { text, .. } if text == "mid")));

        // Now silence → SpeechEnded; subsequent stale partial dropped.
        {
            let mut g = io.vad.lock().await;
            g.is_speech = false;
        }
        let _ = io.handle_audio_frame(frame(), &cmd_tx).await.unwrap();
        let _ = drain(&mut rx, Duration::from_millis(20)).await;

        let stale = SttResult {
            request_id: 100,
            is_final: false,
            text: "mid-stale".into(),
            emitted_at: Instant::now(),
            failed: false,
        };
        let outcome = io.handle_stt_result(stale).await.unwrap();
        assert!(
            matches!(outcome, SttOutcome::None),
            "stale partial after SpeechEnded must drop, got {outcome:?}"
        );
        let events = drain(&mut rx, Duration::from_millis(20)).await;
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, PipelineEvent::PartialTranscript { .. })),
            "no PartialTranscript event should be emitted for stale result"
        );
    }

    /// `reset_per_turn_state` clears speaking + partial bookkeeping but
    /// leaves the BargeInController untouched (its lifecycle belongs to
    /// the per-mode pipeline / engine surface).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn reset_per_turn_state_clears_state_machine() {
        let (tx, _rx) = mpsc::channel::<PipelineEvent>(16);
        let mut io = Transcription::new(ToggleVad { is_speech: true }, tx);
        let (cmd_tx, mut cmd_rx) = mpsc::channel::<SttCommand>(16);
        tokio::spawn(async move { while cmd_rx.recv().await.is_some() {} });

        // Get into a state where the flags are set.
        let _ = io.handle_audio_frame(frame(), &cmd_tx).await.unwrap();
        assert!(io.is_user_speaking);
        io.partial_in_flight = true;

        io.reset_per_turn_state();
        assert!(!io.is_user_speaking);
        assert!(!io.partial_in_flight);
        assert!(io.pending_final.is_none());
        assert!(io.speech_started_at.is_none());
    }
}
