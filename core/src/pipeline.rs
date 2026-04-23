use crate::audio::core::barge_in::BargeInController;
use crate::audio::vad::{VadProvider, VadState};
use crate::inference::llm::{
    FinishReason, GenerationRequest, LlmEvent, LlmProvider, Message, ToolCall,
};
use crate::inference::stt::SttProvider;
use crate::inference::stt::worker::{self, SttCommand, SttResult};
use crate::media::AudioFrame;
use anyhow::Result;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};
use tokio::sync::broadcast;
use tokio::sync::mpsc;
use tokio::sync::{Mutex, Notify};

/// Submission a handler / SDK adapter sends back to close a tool call.
/// Routed via a broadcast channel so multiple in-flight LLM forwarders
/// (rare but possible) can each filter for their own `turn_id`.
#[derive(Debug, Clone)]
pub struct ToolResultSubmission {
    pub turn_id: u64,
    pub call_id: String,
    pub result: String,
}

/// Broadcast bus over which tool-call results are returned to the
/// LLM forwarder. Created once by the engine; clones go to every
/// `AgentContext` and to the pipeline's tool-dispatch helper.
pub type ToolResultBus = broadcast::Sender<ToolResultSubmission>;

/// Minimum interval between partial-transcript runs (design doc cadence).
const PARTIAL_INTERVAL: Duration = Duration::from_millis(200);

/// How long a partial transcript must stay unchanged before the pipeline
/// kicks off a speculative LLM run on it.
const SPECULATION_STABILITY: Duration = Duration::from_millis(300);

/// Timings for a single completed user/bot turn.
#[derive(Debug, Clone)]
pub struct TurnMetrics {
    pub turn_id: u64,
    pub speech_started_at: Instant,
    pub speech_ended_at: Instant,
    pub stt_final_latency: Duration,
    /// Time-to-first-token: `SpeechEnded` → first token from the LLM.
    /// For speculation hits this can be `Duration::ZERO` — the token
    /// was produced during the user's silence, so it's available at
    /// `SpeechEnded`.
    pub llm_ttft: Option<Duration>,
    pub llm_first_sentence: Option<Duration>,
    pub llm_total: Duration,
    /// Whether this turn was served by a speculation that hit (true),
    /// a speculation that missed and fell through to a fresh LLM run
    /// (false), or no speculation was attempted (None).
    pub speculation_hit: Option<bool>,
    /// Why the LLM stopped — EOS, max tokens, error. (Aborted turns
    /// don't reach the metrics emit point.)
    pub finish_reason: Option<FinishReason>,
}

#[derive(Debug, Clone)]
pub enum PipelineEvent {
    /// Continuous VAD probability (per audio frame). Cadence ≈ source
    /// frame rate. Frontend uses this to drive a reactive listening
    /// indicator (the "Pulse Orb" in the GUI design).
    SpeechProbability {
        value: f32,
        at: Instant,
    },
    SpeechStarted {
        at: Instant,
    },
    PartialTranscript {
        text: String,
        at: Instant,
    },
    FinalTranscript {
        text: String,
        at: Instant,
    },
    SpeechEnded {
        at: Instant,
    },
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
    /// LLM emitted a tool call request. Subscribers (typically the
    /// agent handler) are expected to dispatch the tool and re-launch
    /// generation with the result appended as `Message::tool(...)`.
    /// The pipeline does NOT auto-dispatch — that's a future
    /// `AgentContext` extension.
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
}

struct TurnTimer {
    turn_id: u64,
    speech_started_at: Instant,
}

/// In-flight speculative LLM run, kicked off once a partial transcript
/// stabilises. Tokens accumulate in `buffered` until the pipeline calls
/// `commit` (final transcript matches the speculation's input) or
/// `abort` (miss, barge-in).
struct Speculation {
    input_text: String,
    abort_flag: Arc<AtomicBool>,
    commit_flag: Arc<AtomicBool>,
    turn_id_slot: Arc<AtomicU64>,
    speech_ended_slot: Arc<StdMutex<Option<Instant>>>,
    stt_final_latency_slot: Arc<StdMutex<Duration>>,
    /// Wakes the forwarder when the pipeline decides commit or abort
    /// *after* `llm_rx` has already closed (otherwise the forwarder
    /// would sit forever awaiting an already-drained channel).
    decision: Arc<Notify>,
}

/// Speech-end context that the pipeline holds while it waits for the
/// worker to finish the matching `Transcribe { is_final: true }` call.
/// At VAD-silence we already know `speech_started_at` / `speech_ended_at`
/// and the request id, but we don't have the transcript text yet —
/// once the result lands we plug those values into the LLM-launch path.
struct PendingFinal {
    request_id: u64,
    speech_started_at: Instant,
    speech_ended_at: Instant,
}

pub struct Pipeline<V, S, L>
where
    V: VadProvider + Send + 'static,
    S: SttProvider + Send + 'static,
    L: LlmProvider + Send + 'static,
{
    vad: Arc<Mutex<V>>,
    /// Held by `Pipeline` until `run_loop` moves it into the dedicated
    /// `SttWorker` task. After that the pipeline only ever talks to
    /// the provider via `SttCommand`s on the worker's channel.
    stt: Option<S>,
    llm: Arc<Mutex<L>>,
    event_tx: mpsc::Sender<PipelineEvent>,
    is_user_speaking: bool,
    last_partial_at: Option<Instant>,
    last_partial_text: Option<String>,
    last_partial_changed_at: Option<Instant>,
    speculation_enabled: bool,
    speculation: Option<Speculation>,
    barge_in: BargeInController,
    current_turn: Option<TurnTimer>,
    tool_result_bus: Option<ToolResultBus>,
    tool_timeout: Duration,
    /// Monotonic id stamped onto every `SttCommand::Transcribe` so the
    /// pipeline can correlate late-arriving `SttResult`s with the
    /// request that triggered them. (Rolls over after 2^64; you'll
    /// notice another bug first.)
    next_stt_request_id: u64,
    /// True from the moment we send a `Transcribe { is_final: false }`
    /// to the worker until the matching `SttResult` lands. While this
    /// is set, additional partial-due triggers are dropped — keeps the
    /// worker from queueing a backlog of stale partials.
    partial_in_flight: bool,
    /// Speech-end context awaiting its matching final `SttResult`.
    /// `None` outside of a turn.
    pending_final: Option<PendingFinal>,
}

impl<V, S, L> Pipeline<V, S, L>
where
    V: VadProvider + Send + 'static,
    S: SttProvider + Send + 'static,
    L: LlmProvider + Send + 'static,
{
    pub fn new(vad: V, stt: S, llm: L, event_tx: mpsc::Sender<PipelineEvent>) -> Self {
        Self {
            vad: Arc::new(Mutex::new(vad)),
            stt: Some(stt),
            llm: Arc::new(Mutex::new(llm)),
            event_tx,
            is_user_speaking: false,
            last_partial_at: None,
            last_partial_text: None,
            last_partial_changed_at: None,
            speculation_enabled: true,
            speculation: None,
            barge_in: BargeInController::new(),
            current_turn: None,
            tool_result_bus: None,
            tool_timeout: Duration::from_secs(30),
            next_stt_request_id: 0,
            partial_in_flight: false,
            pending_final: None,
        }
    }

    /// Opt out of speculative LLM on partial transcripts. Useful for
    /// determinism-sensitive tests and for backends where a second
    /// in-flight LLM call would conflict on a shared KV cache.
    pub fn with_speculation(mut self, enabled: bool) -> Self {
        self.speculation_enabled = enabled;
        self
    }

    /// Enable tool-call dispatch. The forwarder for a normal turn
    /// will, on `LlmEvent::Finished { reason: ToolCall }` with
    /// outstanding pending calls, await `ToolResultSubmission`s on
    /// `bus` (filtering by `turn_id`), build a continuation
    /// `GenerationRequest` with the assistant's partial text and the
    /// tool results appended, and re-launch the LLM with the same
    /// `turn_id`. Speculation forwarders don't do this — a tool call
    /// during speculation finalises the turn and falls back.
    pub fn with_tool_dispatch(mut self, bus: ToolResultBus, timeout: Duration) -> Self {
        self.tool_result_bus = Some(bus);
        self.tool_timeout = timeout;
        self
    }

    pub fn barge_in(&self) -> BargeInController {
        self.barge_in.clone()
    }

    /// Run the pipeline until `audio_rx` closes. Spawns the dedicated
    /// `SttWorker` task internally; the worker owns the `SttProvider`
    /// for the rest of the pipeline's life. The select loop is `biased`
    /// so audio frames always win against a ready STT result — we never
    /// skip a VAD tick, even under sustained STT load.
    pub async fn run_loop(mut self, mut audio_rx: mpsc::Receiver<AudioFrame>) -> Result<()> {
        // 256 frames at 16 kHz / 480-sample frames is ~7.5 s of audio
        // headroom — far more than a worst-case 800 ms Whisper-tiny
        // inference. Result channel is small because the pipeline
        // drains it in the same select loop and finals + partials
        // arrive at most a few per second.
        let stt = self
            .stt
            .take()
            .expect("Pipeline::run_loop called twice on the same instance");
        let (stt_cmd_tx, mut stt_result_rx) = worker::spawn(stt, 256, 16);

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

        // Best-effort shutdown — if the worker has already exited (or
        // the channel filled and back-pressured for some other bug)
        // there's nothing the pipeline can usefully do, so swallow.
        let _ = stt_cmd_tx.send(SttCommand::Shutdown).await;
        Ok(())
    }

    /// Audio-side handler: VAD + state machine + command emission.
    /// MUST stay cheap; everything expensive runs on the worker.
    async fn handle_audio_frame(
        &mut self,
        frame: AudioFrame,
        stt_cmd_tx: &mpsc::Sender<SttCommand>,
    ) -> Result<()> {
        // Decision is computed under the VAD lock, then the guard is
        // dropped before any self-mutating work runs. This keeps the
        // borrow checker happy when calling `&mut self` helpers like
        // abort_speculation / start_speculation.
        enum Decision {
            None,
            SpeechStarted,
            SpeechEnded {
                speech_ended_at: Instant,
            },
            PartialDue,
        }

        // Forward the audio to the worker for buffering. `try_send` is
        // deliberate: the worker drains commands serially, so an
        // in-flight Transcribe (which runs to completion on the
        // blocking pool) will hold up PushAudio drains for the duration
        // of the inference. Under `.send(…).await` that backpressure
        // propagates straight into the audio loop — `vad.process()`
        // stops being called, heartbeats stop, and barge-in cannot
        // fire. Field-observed symptom: 30+ seconds of wedged audio
        // ingress while the bot is speaking over a long response.
        //
        // Dropping frames here is safe:
        //   * The STT engine's audio_buffer will be missing ~10 ms of
        //     samples per drop, but speech is highly redundant at that
        //     scale — Whisper's transcripts remain stable.
        //   * The 200 ms pre-roll cushion in `set_start_offset` gives
        //     the next utterance plenty of runway even if a handful of
        //     frames were dropped right before SpeechStarted.
        //   * A `Closed` error (the other try_send failure) still
        //     propagates and tears down the pipeline the same as the
        //     previous `.await` behaviour.
        use tokio::sync::mpsc::error::TrySendError;
        match stt_cmd_tx.try_send(SttCommand::PushAudio(frame.clone())) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                // Use trace so the usual dialogue flow doesn't spam,
                // but the drops are inspectable when debugging.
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

        // Emit the per-frame probability. `try_send` is deliberate:
        // this fires at the audio cadence (~50 Hz for 30 ms mono frames,
        // higher for shorter cpal callbacks) and only feeds observers —
        // VAD state is held inside the VAD itself, so losing a
        // SpeechProbability event has no correctness impact.
        //
        // If we used `.send(…).await` here instead, a slow downstream
        // consumer (TTS task spending 5-14 s synthesising a long
        // sentence → synth_rx fills → event_task blocks draining
        // event_rx → event_rx fills) propagates backpressure directly
        // into this loop. The observed symptom was heartbeats going
        // silent for 5-7 s during long bot responses, with barge-in
        // impossible across that window.
        let _ = self.event_tx.try_send(PipelineEvent::SpeechProbability {
            value: vad_probability,
            at: Instant::now(),
        });

        match decision {
            Decision::None => {}
            Decision::SpeechStarted => {
                let now = Instant::now();
                self.is_user_speaking = true;
                self.last_partial_at = None;
                self.last_partial_text = None;
                self.last_partial_changed_at = None;
                self.partial_in_flight = false;
                self.barge_in.trigger();
                self.abort_speculation();
                self.current_turn = Some(TurnTimer {
                    turn_id: 0,
                    speech_started_at: now,
                });
                // Tell the worker the active utterance starts here.
                let _ = stt_cmd_tx.send(SttCommand::SetStartOffset).await;
                self.event_tx
                    .send(PipelineEvent::SpeechStarted { at: now })
                    .await?;
            }
            Decision::SpeechEnded { speech_ended_at } => {
                self.is_user_speaking = false;
                self.last_partial_at = None;
                // Don't reset `partial_in_flight` — its result will
                // arrive shortly and gets handled (and ignored as
                // post-final noise) in `handle_stt_result`.

                // SpeechEnded fires immediately at VAD-silence,
                // decoupled from the FinalTranscript that the worker
                // will produce some time later. This is the deliberate
                // behavioural change documented in the design doc.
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

    fn next_request_id(&mut self) -> u64 {
        let id = self.next_stt_request_id;
        self.next_stt_request_id = self.next_stt_request_id.wrapping_add(1);
        id
    }

    /// Result-side handler: emit transcripts, drive speculation, launch
    /// the LLM. Runs on the same task as the audio handler — both
    /// arrive via the run_loop `select!`.
    async fn handle_stt_result(&mut self, result: SttResult) -> Result<()> {
        if result.is_final {
            // Late or duplicated finals (request_id mismatch) are
            // dropped — the most recent SpeechEnded is the only one
            // we're expecting a final for.
            let pending = match self.pending_final.take() {
                Some(p) if p.request_id == result.request_id => p,
                Some(p) => {
                    log::warn!(
                        "stt worker: received final result {} but pending final is {}; dropping",
                        result.request_id,
                        p.request_id
                    );
                    self.pending_final = Some(p);
                    return Ok(());
                }
                None => {
                    log::warn!(
                        "stt worker: received unexpected final result {} with no pending final",
                        result.request_id
                    );
                    return Ok(());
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

            if text.is_empty() || result.failed {
                self.abort_speculation();
            } else if let Some(spec) = self.speculation.take() {
                if spec.input_text == text {
                    let turn_id = self.barge_in.reset_for_new_generation();
                    if let Some(t) = self.current_turn.as_mut() {
                        t.turn_id = turn_id;
                    }
                    *spec.speech_ended_slot.lock().unwrap() = Some(speech_ended_at);
                    *spec.stt_final_latency_slot.lock().unwrap() = stt_final_latency;
                    spec.turn_id_slot.store(turn_id, Ordering::Relaxed);
                    spec.commit_flag.store(true, Ordering::Release);
                    spec.decision.notify_waiters();
                } else {
                    spec.abort_flag.store(true, Ordering::Release);
                    spec.decision.notify_waiters();
                    spawn_normal_llm_run(
                        self.llm.clone(),
                        text,
                        self.event_tx.clone(),
                        self.barge_in.clone(),
                        speech_started_at,
                        speech_ended_at,
                        stt_final_latency,
                        Some(false),
                        self.tool_result_bus.clone(),
                        self.tool_timeout,
                    )
                    .await?;
                }
            } else {
                spawn_normal_llm_run(
                    self.llm.clone(),
                    text,
                    self.event_tx.clone(),
                    self.barge_in.clone(),
                    speech_started_at,
                    speech_ended_at,
                    stt_final_latency,
                    None,
                    self.tool_result_bus.clone(),
                    self.tool_timeout,
                )
                .await?;
            }
        } else {
            // Partial. Always clear the in-flight flag, even on failure
            // / empty text — otherwise no further partials would ever
            // be issued.
            self.partial_in_flight = false;
            if result.failed || result.text.is_empty() {
                return Ok(());
            }

            // Stale partials that arrive after SpeechEnded are no
            // longer useful — `last_partial_at` is reset in the
            // SpeechEnded branch, so we just gate on `is_user_speaking`
            // remaining true. (We still cleared the in-flight flag.)
            if !self.is_user_speaking {
                return Ok(());
            }

            let text = result.text;
            let now = Instant::now();
            let changed = self.last_partial_text.as_deref().is_none_or(|t| t != text);
            if changed {
                self.last_partial_text = Some(text.clone());
                self.last_partial_changed_at = Some(now);
                if let Some(ref spec) = self.speculation {
                    if spec.input_text != text {
                        self.abort_speculation();
                    }
                }
            }

            self.event_tx
                .send(PipelineEvent::PartialTranscript {
                    text: text.clone(),
                    at: result.emitted_at,
                })
                .await?;

            if self.speculation_enabled
                && self.speculation.is_none()
                && self
                    .last_partial_changed_at
                    .is_some_and(|t| now.saturating_duration_since(t) >= SPECULATION_STABILITY)
            {
                self.start_speculation(text).await?;
            }
        }

        Ok(())
    }

    fn abort_speculation(&mut self) {
        if let Some(spec) = self.speculation.take() {
            spec.abort_flag.store(true, Ordering::Release);
            spec.decision.notify_waiters();
        }
    }

    async fn start_speculation(&mut self, text: String) -> Result<()> {
        let speech_started_at = self
            .current_turn
            .as_ref()
            .map_or_else(Instant::now, |t| t.speech_started_at);

        let abort_flag = Arc::new(AtomicBool::new(false));
        let commit_flag = Arc::new(AtomicBool::new(false));
        let buffered: Arc<StdMutex<Vec<LlmEvent>>> = Arc::new(StdMutex::new(Vec::new()));
        let turn_id_slot = Arc::new(AtomicU64::new(0));
        let speech_ended_slot: Arc<StdMutex<Option<Instant>>> = Arc::new(StdMutex::new(None));
        let stt_final_latency_slot = Arc::new(StdMutex::new(Duration::ZERO));
        let first_token_at = Arc::new(StdMutex::new(None));
        let first_sentence_at = Arc::new(StdMutex::new(None));
        let decision = Arc::new(Notify::new());

        let mut llm = self.llm.lock().await;
        let (llm_tx, llm_rx) = mpsc::channel::<LlmEvent>(32);
        llm.generate_stream(
            GenerationRequest::from_user(text.clone()),
            llm_tx,
            abort_flag.clone(),
        )?;
        drop(llm);

        let controller = self.barge_in.clone();
        spawn_speculation_forwarder(SpeculationForwarderArgs {
            llm_rx,
            event_tx: self.event_tx.clone(),
            controller,
            abort_flag: abort_flag.clone(),
            commit_flag: commit_flag.clone(),
            buffered: buffered.clone(),
            turn_id_slot: turn_id_slot.clone(),
            speech_started_at,
            speech_ended_slot: speech_ended_slot.clone(),
            stt_final_latency_slot: stt_final_latency_slot.clone(),
            first_token_at: first_token_at.clone(),
            first_sentence_at: first_sentence_at.clone(),
            decision: decision.clone(),
        });

        self.speculation = Some(Speculation {
            input_text: text,
            abort_flag,
            commit_flag,
            turn_id_slot,
            speech_ended_slot,
            stt_final_latency_slot,
            decision,
        });

        Ok(())
    }
}

/// Launch a normal (non-speculative) LLM turn. The spawned task owns
/// the per-turn state and handles the tool-dispatch loop in-line:
/// when the model emits `Finished { reason: ToolCall }` and there are
/// outstanding pending tool calls, the task waits on the tool-result
/// bus, builds a continuation `GenerationRequest`, and re-launches
/// the LLM with the same `turn_id`. Tokens from the continuation flow
/// through as if it were one generation.
async fn spawn_normal_llm_run<L: LlmProvider + Send + 'static>(
    llm: Arc<Mutex<L>>,
    user_text: String,
    event_tx: mpsc::Sender<PipelineEvent>,
    barge: BargeInController,
    speech_started_at: Instant,
    speech_ended_at: Instant,
    stt_final_latency: Duration,
    speculation_hit: Option<bool>,
    tool_result_bus: Option<ToolResultBus>,
    tool_timeout: Duration,
) -> Result<()> {
    let turn_id = barge.reset_for_new_generation();
    let abort_signal = barge.abort_flag();
    let controller = barge;

    let initial_request = GenerationRequest::from_user(user_text);
    let (initial_tx, initial_rx) = mpsc::channel::<LlmEvent>(32);
    {
        let mut guard = llm.lock().await;
        guard.generate_stream(initial_request.clone(), initial_tx, abort_signal.clone())?;
    }

    // Subscribe to the tool-result bus BEFORE the LLM emits anything,
    // so submissions that fire in response to a ToolCall event reach
    // a subscriber that already exists. (broadcast::send only delivers
    // to subscribers existing at send time.)
    let mut tool_sub = tool_result_bus
        .as_ref()
        .map(tokio::sync::broadcast::Sender::subscribe);

    tokio::spawn(async move {
        let mut current_request = initial_request;
        let mut llm_rx = initial_rx;
        let mut first_token_at: Option<Instant> = None;
        let mut first_sentence_at: Option<Instant> = None;
        let mut assistant_text_so_far = String::new();
        let mut pending_calls: Vec<ToolCall> = Vec::new();

        'turn: loop {
            while let Some(event) = llm_rx.recv().await {
                if controller.generation() != turn_id {
                    return;
                }
                let pipe_event = match event {
                    LlmEvent::Token(t) => {
                        if first_token_at.is_none() {
                            first_token_at = Some(t.emitted_at);
                        }
                        assistant_text_so_far.push_str(&t.text);
                        PipelineEvent::LlmToken {
                            text: t.text,
                            at: t.emitted_at,
                            turn_id,
                        }
                    }
                    LlmEvent::SentenceBoundary(s) => {
                        if first_sentence_at.is_none() {
                            first_sentence_at = Some(s.emitted_at);
                        }
                        PipelineEvent::LlmSentence {
                            text: s.text,
                            at: s.emitted_at,
                            turn_id,
                        }
                    }
                    LlmEvent::ToolCall(call) => {
                        pending_calls.push(call.clone());
                        PipelineEvent::LlmToolCall {
                            call,
                            at: Instant::now(),
                            turn_id,
                        }
                    }
                    LlmEvent::Finished { reason } => {
                        // Tool dispatch hand-off path: only when this is
                        // a tool-call pause AND we have a bus AND there
                        // are outstanding calls to wait on. Otherwise
                        // (incl. plain ToolCall reason with no calls or
                        // no bus configured) finalise the turn.
                        let dispatchable = matches!(reason, FinishReason::ToolCall)
                            && !pending_calls.is_empty()
                            && tool_sub.is_some();
                        if dispatchable {
                            let sub = tool_sub.as_mut().unwrap();
                            let dispatch_result = await_tool_results(
                                sub,
                                turn_id,
                                &pending_calls,
                                tool_timeout,
                                &controller,
                            )
                            .await;
                            match dispatch_result {
                                ToolDispatchOutcome::Complete(results) => {
                                    let cont = build_continuation_request(
                                        &current_request,
                                        &assistant_text_so_far,
                                        &pending_calls,
                                        &results,
                                    );
                                    let (cont_tx, cont_rx) = mpsc::channel::<LlmEvent>(32);
                                    let launch_result = {
                                        let mut guard = llm.lock().await;
                                        guard.generate_stream(
                                            cont.clone(),
                                            cont_tx,
                                            abort_signal.clone(),
                                        )
                                    };
                                    if let Err(e) = launch_result {
                                        emit_finished_with_metrics(
                                            &event_tx,
                                            turn_id,
                                            speech_started_at,
                                            speech_ended_at,
                                            stt_final_latency,
                                            first_token_at,
                                            first_sentence_at,
                                            speculation_hit,
                                            FinishReason::Error(format!(
                                                "tool continuation launch failed: {e}"
                                            )),
                                        )
                                        .await;
                                        return;
                                    }
                                    current_request = cont;
                                    llm_rx = cont_rx;
                                    pending_calls.clear();
                                    assistant_text_so_far.clear();
                                    continue 'turn;
                                }
                                ToolDispatchOutcome::Aborted => return,
                                ToolDispatchOutcome::TimedOut => {
                                    emit_finished_with_metrics(
                                        &event_tx,
                                        turn_id,
                                        speech_started_at,
                                        speech_ended_at,
                                        stt_final_latency,
                                        first_token_at,
                                        first_sentence_at,
                                        speculation_hit,
                                        FinishReason::Error("tool call timed out".into()),
                                    )
                                    .await;
                                    return;
                                }
                            }
                        }
                        emit_finished_with_metrics(
                            &event_tx,
                            turn_id,
                            speech_started_at,
                            speech_ended_at,
                            stt_final_latency,
                            first_token_at,
                            first_sentence_at,
                            speculation_hit,
                            reason,
                        )
                        .await;
                        return;
                    }
                };
                if event_tx.send(pipe_event).await.is_err() {
                    return;
                }
            }
            // llm_rx closed without Finished. Treat as EOS.
            return;
        }
    });
    Ok(())
}

enum ToolDispatchOutcome {
    Complete(HashMap<String, String>),
    TimedOut,
    Aborted,
}

async fn await_tool_results(
    sub: &mut broadcast::Receiver<ToolResultSubmission>,
    turn_id: u64,
    pending: &[ToolCall],
    timeout: Duration,
    controller: &BargeInController,
) -> ToolDispatchOutcome {
    let needed: HashSet<String> = pending.iter().map(|c| c.call_id.clone()).collect();
    let mut results: HashMap<String, String> = HashMap::new();
    let deadline = tokio::time::Instant::now() + timeout;

    while results.len() < needed.len() {
        if controller.generation() != turn_id {
            return ToolDispatchOutcome::Aborted;
        }
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            return ToolDispatchOutcome::TimedOut;
        }
        match tokio::time::timeout(remaining, sub.recv()).await {
            Ok(Ok(submission)) => {
                if submission.turn_id == turn_id && needed.contains(&submission.call_id) {
                    results.insert(submission.call_id, submission.result);
                }
            }
            Ok(Err(_lagged)) => {
                // Broadcast lagged — try again. Submissions for this
                // turn may have been dropped, in which case the
                // deadline will catch it.
            }
            Err(_elapsed) => return ToolDispatchOutcome::TimedOut,
        }
    }
    ToolDispatchOutcome::Complete(results)
}

fn build_continuation_request(
    original: &GenerationRequest,
    assistant_text_so_far: &str,
    pending: &[ToolCall],
    results: &HashMap<String, String>,
) -> GenerationRequest {
    let mut messages = original.messages.clone();
    if !assistant_text_so_far.is_empty() {
        messages.push(Message::assistant(assistant_text_so_far));
    }
    for call in pending {
        let result = results.get(&call.call_id).cloned().unwrap_or_default();
        messages.push(Message::tool(result, &call.call_id));
    }
    GenerationRequest {
        messages,
        system_prompt: original.system_prompt.clone(),
        sampling: original.sampling.clone(),
        max_tokens: original.max_tokens,
        stop: original.stop.clone(),
        tools: original.tools.clone(),
    }
}

#[allow(clippy::too_many_arguments)]
async fn emit_finished_with_metrics(
    event_tx: &mpsc::Sender<PipelineEvent>,
    turn_id: u64,
    speech_started_at: Instant,
    speech_ended_at: Instant,
    stt_final_latency: Duration,
    first_token_at: Option<Instant>,
    first_sentence_at: Option<Instant>,
    speculation_hit: Option<bool>,
    reason: FinishReason,
) {
    let now = Instant::now();
    let _ = event_tx
        .send(PipelineEvent::LlmFinished {
            at: now,
            turn_id,
            reason: reason.clone(),
        })
        .await;
    let metrics = TurnMetrics {
        turn_id,
        speech_started_at,
        speech_ended_at,
        stt_final_latency,
        llm_ttft: first_token_at.map(|t| t.saturating_duration_since(speech_ended_at)),
        llm_first_sentence: first_sentence_at.map(|t| t.saturating_duration_since(speech_ended_at)),
        llm_total: now.saturating_duration_since(speech_ended_at),
        speculation_hit,
        finish_reason: Some(reason),
    };
    let _ = event_tx.send(PipelineEvent::TurnMetrics(metrics)).await;
}

struct SpeculationForwarderArgs {
    llm_rx: mpsc::Receiver<LlmEvent>,
    event_tx: mpsc::Sender<PipelineEvent>,
    controller: BargeInController,
    abort_flag: Arc<AtomicBool>,
    commit_flag: Arc<AtomicBool>,
    buffered: Arc<StdMutex<Vec<LlmEvent>>>,
    turn_id_slot: Arc<AtomicU64>,
    speech_started_at: Instant,
    speech_ended_slot: Arc<StdMutex<Option<Instant>>>,
    stt_final_latency_slot: Arc<StdMutex<Duration>>,
    first_token_at: Arc<StdMutex<Option<Instant>>>,
    first_sentence_at: Arc<StdMutex<Option<Instant>>>,
    decision: Arc<Notify>,
}

/// The forwarder has two phases: Buffering (before commit/abort) and
/// Passthrough (after commit). In Buffering it appends every `LlmEvent`
/// to a shared Vec. On the commit signal it drains the buffer and
/// switches to Passthrough, emitting subsequent events directly.
/// If the LLM finishes while still Buffering, the task waits on the
/// `decision` Notify for commit or abort before exiting.
fn spawn_speculation_forwarder(args: SpeculationForwarderArgs) {
    let SpeculationForwarderArgs {
        mut llm_rx,
        event_tx,
        controller,
        abort_flag,
        commit_flag,
        buffered,
        turn_id_slot,
        speech_started_at,
        speech_ended_slot,
        stt_final_latency_slot,
        first_token_at,
        first_sentence_at,
        decision,
    } = args;

    tokio::spawn(async move {
        let mut committed = false;
        loop {
            tokio::select! {
                () = decision.notified() => {
                    // Wake on commit OR abort — re-check flags at the
                    // top of the loop. Acquire pairs with the
                    // Release store of `commit_flag` so when we next
                    // read `turn_id_slot` we see the id that was
                    // published alongside the commit.
                    if abort_flag.load(Ordering::Acquire) {
                        return;
                    }
                    // commit_flag path falls through to the Passthrough
                    // transition below on next iteration.
                }
                maybe = llm_rx.recv() => {
                    let event = match maybe {
                        Some(e) => e,
                        None => {
                            // llm_rx closed. If we already committed
                            // and emitted Finished, we've already
                            // returned; getting here means the LLM
                            // ended without a Finished event, which is
                            // an error we handle by silently stopping.
                            if committed {
                                return;
                            }
                            // Not yet committed: wait for a decision.
                            // `Notify::notify_waiters` doesn't store a
                            // permit, so we must register the waiter
                            // (via `.enable()`) BEFORE re-checking the
                            // flags. Otherwise a commit/abort that
                            // lands between the flag check and the
                            // await is lost and the forwarder hangs.
                            loop {
                                let notified = decision.notified();
                                tokio::pin!(notified);
                                notified.as_mut().enable();
                                if abort_flag.load(Ordering::Acquire) {
                                    return;
                                }
                                if commit_flag.load(Ordering::Acquire) {
                                    break;
                                }
                                notified.await;
                            }
                            // Commit landed after llm_rx closed. Drain.
                            commit_and_drain(
                                &event_tx,
                                &buffered,
                                &turn_id_slot,
                                speech_started_at,
                                &speech_ended_slot,
                                &stt_final_latency_slot,
                                &first_token_at,
                                &first_sentence_at,
                                &controller,
                            )
                            .await;
                            return;
                        }
                    };
                    if abort_flag.load(Ordering::Acquire) {
                        return;
                    }

                    // Record first-time stamps regardless of commit state.
                    match &event {
                        LlmEvent::Token(t) => {
                            let mut slot = first_token_at.lock().unwrap();
                            if slot.is_none() {
                                *slot = Some(t.emitted_at);
                            }
                        }
                        LlmEvent::SentenceBoundary(s) => {
                            let mut slot = first_sentence_at.lock().unwrap();
                            if slot.is_none() {
                                *slot = Some(s.emitted_at);
                            }
                        }
                        _ => {}
                    }

                    if !committed && commit_flag.load(Ordering::Acquire) {
                        // Transition: drain buffer, switch to passthrough.
                        // The Acquire above pairs with the pipeline's
                        // Release store of commit_flag, so the
                        // subsequent turn_id_slot load sees the id
                        // that was published alongside the commit.
                        committed = true;
                        let drained: Vec<LlmEvent> = {
                            let mut buf = buffered.lock().unwrap();
                            std::mem::take(&mut *buf)
                        };
                        let turn_id = turn_id_slot.load(Ordering::Relaxed);
                        for ev in drained {
                            if controller.generation() != turn_id {
                                return;
                            }
                            if let Some(pe) = to_pipe_event(ev, turn_id) {
                                if event_tx.send(pe).await.is_err() {
                                    return;
                                }
                            }
                        }
                    }

                    if committed {
                        let turn_id = turn_id_slot.load(Ordering::Relaxed);
                        if controller.generation() != turn_id {
                            return;
                        }
                        match event {
                            LlmEvent::Finished { reason } => {
                                emit_finished(
                                    &event_tx,
                                    turn_id,
                                    speech_started_at,
                                    &speech_ended_slot,
                                    &stt_final_latency_slot,
                                    &first_token_at,
                                    &first_sentence_at,
                                    reason,
                                )
                                .await;
                                return;
                            }
                            other => {
                                if let Some(pe) = to_pipe_event(other, turn_id) {
                                    if event_tx.send(pe).await.is_err() {
                                        return;
                                    }
                                }
                            }
                        }
                    } else {
                        buffered.lock().unwrap().push(event);
                    }
                }
            }
        }
    });
}

async fn commit_and_drain(
    event_tx: &mpsc::Sender<PipelineEvent>,
    buffered: &Arc<StdMutex<Vec<LlmEvent>>>,
    turn_id_slot: &Arc<AtomicU64>,
    speech_started_at: Instant,
    speech_ended_slot: &Arc<StdMutex<Option<Instant>>>,
    stt_final_latency_slot: &Arc<StdMutex<Duration>>,
    first_token_at: &Arc<StdMutex<Option<Instant>>>,
    first_sentence_at: &Arc<StdMutex<Option<Instant>>>,
    controller: &BargeInController,
) {
    let turn_id = turn_id_slot.load(Ordering::Relaxed);
    if controller.generation() != turn_id {
        return;
    }
    let drained: Vec<LlmEvent> = {
        let mut buf = buffered.lock().unwrap();
        std::mem::take(&mut *buf)
    };
    let mut finish_reason: Option<FinishReason> = None;
    for ev in drained {
        if let LlmEvent::Finished { reason } = ev {
            finish_reason = Some(reason);
            continue;
        }
        if let Some(pe) = to_pipe_event(ev, turn_id) {
            if event_tx.send(pe).await.is_err() {
                return;
            }
        }
    }
    if let Some(reason) = finish_reason {
        emit_finished(
            event_tx,
            turn_id,
            speech_started_at,
            speech_ended_slot,
            stt_final_latency_slot,
            first_token_at,
            first_sentence_at,
            reason,
        )
        .await;
    }
}

async fn emit_finished(
    event_tx: &mpsc::Sender<PipelineEvent>,
    turn_id: u64,
    speech_started_at: Instant,
    speech_ended_slot: &Arc<StdMutex<Option<Instant>>>,
    stt_final_latency_slot: &Arc<StdMutex<Duration>>,
    first_token_at: &Arc<StdMutex<Option<Instant>>>,
    first_sentence_at: &Arc<StdMutex<Option<Instant>>>,
    reason: FinishReason,
) {
    let now = Instant::now();
    let speech_ended_at = speech_ended_slot.lock().unwrap().unwrap_or(now);
    let stt_latency = *stt_final_latency_slot.lock().unwrap();
    let ttft = first_token_at
        .lock()
        .unwrap()
        .map(|t| t.saturating_duration_since(speech_ended_at));
    let first_sent = first_sentence_at
        .lock()
        .unwrap()
        .map(|t| t.saturating_duration_since(speech_ended_at));
    let _ = event_tx
        .send(PipelineEvent::LlmFinished {
            at: now,
            turn_id,
            reason: reason.clone(),
        })
        .await;
    let metrics = TurnMetrics {
        turn_id,
        speech_started_at,
        speech_ended_at,
        stt_final_latency: stt_latency,
        llm_ttft: ttft,
        llm_first_sentence: first_sent,
        llm_total: now.saturating_duration_since(speech_ended_at),
        speculation_hit: Some(true),
        finish_reason: Some(reason),
    };
    let _ = event_tx.send(PipelineEvent::TurnMetrics(metrics)).await;
}

fn to_pipe_event(event: LlmEvent, turn_id: u64) -> Option<PipelineEvent> {
    match event {
        LlmEvent::Token(t) => Some(PipelineEvent::LlmToken {
            text: t.text,
            at: t.emitted_at,
            turn_id,
        }),
        LlmEvent::SentenceBoundary(s) => Some(PipelineEvent::LlmSentence {
            text: s.text,
            at: s.emitted_at,
            turn_id,
        }),
        LlmEvent::ToolCall(call) => Some(PipelineEvent::LlmToolCall {
            call,
            at: Instant::now(),
            turn_id,
        }),
        LlmEvent::Finished { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::vad::VadDecision;
    use crate::inference::llm::LlmEvent;
    use crate::inference::stt::Transcript;
    use crate::media::TokenFrame;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    fn frame(n: usize) -> AudioFrame {
        AudioFrame::new_mono(vec![0.0; n], 16_000)
    }

    struct ToggleMockVad {
        is_speech: bool,
    }

    impl VadProvider for ToggleMockVad {
        fn process(&mut self, _frame: &AudioFrame) -> Result<crate::audio::vad::VadDecision> {
            let state = if self.is_speech {
                VadState::Speech
            } else {
                VadState::Silence
            };
            let p = if self.is_speech { 1.0 } else { 0.0 };
            Ok(crate::audio::vad::VadDecision::new(state, p))
        }
    }

    struct FixedStt {
        text: String,
    }
    impl SttProvider for FixedStt {
        fn push_audio(&mut self, _frame: &AudioFrame) {}
        fn clear_buffer(&mut self) {}
        fn set_start_offset(&mut self) {}
        fn transcribe(&mut self, _is_final: bool) -> Result<Transcript> {
            Ok(Transcript::now(self.text.clone(), true))
        }
    }

    struct MockStt;
    impl SttProvider for MockStt {
        fn push_audio(&mut self, _frame: &AudioFrame) {}
        fn clear_buffer(&mut self) {}
        fn set_start_offset(&mut self) {}
        fn transcribe(&mut self, _is_final: bool) -> Result<Transcript> {
            Ok(Transcript::now("Hello machine".to_string(), true))
        }
    }

    fn mock_capabilities(name: &str) -> crate::inference::llm::Capabilities {
        crate::inference::llm::Capabilities {
            backend: "mock-test",
            model_name: name.to_string(),
            context_length: 0,
            device: "test".into(),
            supports_tools: false,
        }
    }

    struct MockLlm;
    impl LlmProvider for MockLlm {
        fn capabilities(&self) -> crate::inference::llm::Capabilities {
            mock_capabilities("MockLlm")
        }
        fn generate_stream(
            &mut self,
            _request: GenerationRequest,
            tx: mpsc::Sender<LlmEvent>,
            _abort: Arc<AtomicBool>,
        ) -> Result<()> {
            tokio::spawn(async move {
                tx.send(LlmEvent::Token(TokenFrame::now("Hi"))).await.ok();
                tx.send(LlmEvent::Finished {
                    reason: FinishReason::EndOfStream,
                })
                .await
                .ok();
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

    /// VAD-call counter wrapped around an arbitrary inner VAD provider.
    /// Used by the STT-blocking regression test to measure how many
    /// times `process()` ran while STT inference was busy.
    struct CountingVad<V: VadProvider> {
        inner: V,
        count: Arc<AtomicUsize>,
    }
    impl<V: VadProvider> VadProvider for CountingVad<V> {
        fn process(&mut self, frame: &AudioFrame) -> Result<VadDecision> {
            self.count.fetch_add(1, Ordering::Relaxed);
            self.inner.process(frame)
        }
    }

    /// STT mock whose `transcribe` blocks `delay` on a real OS thread.
    /// Mirrors the cost of a synchronous Whisper-tiny call (200–800 ms
    /// per partial). Counts every transcribe invocation so we can assert
    /// late-partial dropping behaviour.
    struct SlowStt {
        delay: Duration,
        transcribe_calls: Arc<AtomicUsize>,
        partial_calls: Arc<AtomicUsize>,
        text: String,
    }
    impl SttProvider for SlowStt {
        fn push_audio(&mut self, _frame: &AudioFrame) {}
        fn clear_buffer(&mut self) {}
        fn set_start_offset(&mut self) {}
        fn transcribe(&mut self, is_final: bool) -> Result<Transcript> {
            self.transcribe_calls.fetch_add(1, Ordering::Relaxed);
            if !is_final {
                self.partial_calls.fetch_add(1, Ordering::Relaxed);
            }
            // Use thread-blocking sleep so a synchronous caller (the
            // pre-refactor pipeline) is provably blocked, and the worker
            // post-refactor is provably running on `spawn_blocking`.
            std::thread::sleep(self.delay);
            Ok(Transcript::now(self.text.clone(), is_final))
        }
    }

    /// Regression test for the architecture defect that the async-STT
    /// worker fixes: a synchronous `stt.transcribe(...)` call inside the
    /// audio-receive task starves VAD of frames, which then never sees
    /// speech-end and the LLM never runs. Pre-refactor, with a 250 ms
    /// transcribe blocking the loop, VAD `process()` gets called only
    /// a handful of times across 2 s of input. Post-refactor, with STT
    /// off the audio path, VAD runs at the audio cadence (~30/s).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn stt_inference_must_not_stall_audio_loop() {
        let vad_count = Arc::new(AtomicUsize::new(0));
        let inner_vad = ToggleMockVad { is_speech: true };
        let vad = CountingVad {
            inner: inner_vad,
            count: vad_count.clone(),
        };
        let stt = SlowStt {
            delay: Duration::from_millis(500),
            transcribe_calls: Arc::new(AtomicUsize::new(0)),
            partial_calls: Arc::new(AtomicUsize::new(0)),
            text: "hi".into(),
        };

        let (tx, mut rx) = mpsc::channel::<PipelineEvent>(512);
        let pipeline = Pipeline::new(vad, stt, MockLlm, tx).with_speculation(false);

        let (audio_tx, audio_rx) = mpsc::channel::<AudioFrame>(256);
        let pump = tokio::spawn(async move {
            pipeline.run_loop(audio_rx).await.ok();
        });

        // Drain events on a background task so the channel doesn't fill
        // up and back-pressure the pipeline.
        let drain_task = tokio::spawn(async move { while rx.recv().await.is_some() {} });

        // Pump 60 frames of ~30 ms apart. Total wall-clock ≈ 1.8 s.
        for _ in 0..60 {
            audio_tx
                .send(AudioFrame::new_mono(vec![0.0; 480], 16_000))
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(30)).await;
        }

        let observed = vad_count.load(Ordering::Relaxed);
        drop(audio_tx);
        let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;
        drain_task.abort();

        assert!(
            observed >= 50,
            "VAD must process audio at the audio cadence — got only {observed} \
             calls across 60 frames at 30 ms intervals. STT inference is \
             blocking the audio loop (regression!)."
        );
    }

    /// `SpeechEnded` MUST fire immediately at VAD-silence, decoupled
    /// from `FinalTranscript` which arrives after the worker finishes
    /// transcription. Post-refactor we expect SpeechEnded < FinalTranscript.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn speech_ended_fires_before_final_transcript() {
        let vad_count = Arc::new(AtomicUsize::new(0));
        let inner_vad = ToggleMockVad { is_speech: false };
        let vad = CountingVad {
            inner: inner_vad,
            count: vad_count,
        };
        let stt = SlowStt {
            delay: Duration::from_millis(300),
            transcribe_calls: Arc::new(AtomicUsize::new(0)),
            partial_calls: Arc::new(AtomicUsize::new(0)),
            text: "hello".into(),
        };

        let (tx, mut rx) = mpsc::channel::<PipelineEvent>(64);
        let pipeline = Pipeline::new(vad, stt, MockLlm, tx).with_speculation(false);
        // Stash a handle to flip VAD state from outside.
        let vad_handle = pipeline.vad.clone();
        let (audio_tx, audio_rx) = mpsc::channel::<AudioFrame>(64);
        let pump = tokio::spawn(async move { pipeline.run_loop(audio_rx).await.ok() });

        // Frame 1: enter speech.
        {
            let mut g = vad_handle.lock().await;
            g.inner.is_speech = true;
        }
        audio_tx
            .send(AudioFrame::new_mono(vec![0.0; 512], 16_000))
            .await
            .unwrap();

        // Wait for SpeechStarted.
        let mut saw_started = false;
        let deadline = tokio::time::Instant::now() + Duration::from_millis(500);
        while !saw_started && tokio::time::Instant::now() < deadline {
            if let Ok(Some(ev)) =
                tokio::time::timeout(Duration::from_millis(50), rx.recv()).await
            {
                if matches!(ev, PipelineEvent::SpeechStarted { .. }) {
                    saw_started = true;
                }
            }
        }
        assert!(saw_started, "did not observe SpeechStarted");

        // Frame 2: silence.
        {
            let mut g = vad_handle.lock().await;
            g.inner.is_speech = false;
        }
        audio_tx
            .send(AudioFrame::new_mono(vec![0.0; 512], 16_000))
            .await
            .unwrap();

        // Now collect events for up to a second and assert that
        // SpeechEnded arrives BEFORE FinalTranscript.
        let mut speech_ended_at: Option<Instant> = None;
        let mut final_at: Option<Instant> = None;
        let collect_deadline = tokio::time::Instant::now() + Duration::from_secs(1);
        while (speech_ended_at.is_none() || final_at.is_none())
            && tokio::time::Instant::now() < collect_deadline
        {
            match tokio::time::timeout(Duration::from_millis(100), rx.recv()).await {
                Ok(Some(PipelineEvent::SpeechEnded { .. })) => {
                    speech_ended_at = Some(Instant::now());
                }
                Ok(Some(PipelineEvent::FinalTranscript { .. })) => {
                    final_at = Some(Instant::now());
                }
                Ok(Some(_)) => {}
                _ => {}
            }
        }

        drop(audio_tx);
        let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;

        let se = speech_ended_at.expect("SpeechEnded never fired");
        let ft = final_at.expect("FinalTranscript never fired");
        assert!(
            se <= ft,
            "SpeechEnded must arrive at-or-before FinalTranscript \
             (worker decouples them); got SpeechEnded later"
        );
    }

    /// While a partial transcribe is in flight, additional partial-due
    /// triggers must NOT enqueue more partial Transcribe commands —
    /// they'd stack up and starve the worker. Finals are exempt.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn late_partials_are_dropped_while_one_in_flight() {
        let partial_calls = Arc::new(AtomicUsize::new(0));
        let stt = SlowStt {
            delay: Duration::from_millis(800),
            transcribe_calls: Arc::new(AtomicUsize::new(0)),
            partial_calls: partial_calls.clone(),
            text: "hi".into(),
        };
        let vad_count = Arc::new(AtomicUsize::new(0));
        let vad = CountingVad {
            inner: ToggleMockVad { is_speech: true },
            count: vad_count,
        };

        let (tx, mut rx) = mpsc::channel::<PipelineEvent>(128);
        let pipeline = Pipeline::new(vad, stt, MockLlm, tx).with_speculation(false);

        let (audio_tx, audio_rx) = mpsc::channel::<AudioFrame>(64);
        let pump = tokio::spawn(async move { pipeline.run_loop(audio_rx).await.ok() });

        // Drain events without blocking the pipeline.
        let drain_task = tokio::spawn(async move { while rx.recv().await.is_some() {} });

        // Pump 30 frames at a 30 ms cadence — about 900 ms wall clock,
        // a hair longer than one in-flight transcribe (800 ms). With
        // late-partial dropping we should see at most ~2 partial calls
        // (one immediate, possibly one more after the first completes).
        // Without dropping we'd stack ~4-5 partials in 900 ms.
        for _ in 0..30 {
            audio_tx
                .send(AudioFrame::new_mono(vec![0.0; 480], 16_000))
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(30)).await;
        }

        let observed = partial_calls.load(Ordering::Relaxed);

        drop(audio_tx);
        let _ = tokio::time::timeout(Duration::from_secs(3), pump).await;
        drain_task.abort();

        assert!(
            observed <= 3,
            "late partials must be dropped while one is in flight; got {observed} \
             partial transcribe calls in ~900 ms (one in-flight is 800 ms)"
        );
    }

    /// Helpers shared by tests that drive a pipeline via the public
    /// `run_loop` (the only supported entry post-refactor — the audio
    /// path is no longer reachable synchronously). Returns the VAD
    /// handle so the test can flip its mock state mid-run, plus the
    /// audio sender and the JoinHandle for clean teardown.
    fn drive<V, S, L>(
        pipeline: Pipeline<V, S, L>,
    ) -> (
        Arc<Mutex<V>>,
        mpsc::Sender<AudioFrame>,
        tokio::task::JoinHandle<()>,
    )
    where
        V: VadProvider + Send + 'static,
        S: SttProvider + Send + 'static,
        L: LlmProvider + Send + 'static,
    {
        let vad_handle = pipeline.vad.clone();
        let (audio_tx, audio_rx) = mpsc::channel::<AudioFrame>(64);
        let pump = tokio::spawn(async move { pipeline.run_loop(audio_rx).await.ok().unwrap_or(()) });
        (vad_handle, audio_tx, pump)
    }

    /// Wait until at least one event matching `pred` arrives or the
    /// deadline expires. Returns `true` on success. Used post-refactor
    /// because `recv_non_probability` blindly consumed events without
    /// the option to filter on intermediate types.
    async fn await_event<F>(
        rx: &mut mpsc::Receiver<PipelineEvent>,
        timeout: Duration,
        mut pred: F,
    ) -> bool
    where
        F: FnMut(&PipelineEvent) -> bool,
    {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return false;
            }
            match tokio::time::timeout(remaining, rx.recv()).await {
                Ok(Some(ev)) => {
                    if pred(&ev) {
                        return true;
                    }
                }
                _ => return false,
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_pipeline_full_cycle() {
        let (tx, mut rx) = mpsc::channel(64);
        let vad = ToggleMockVad { is_speech: false };
        let pipeline = Pipeline::new(vad, MockStt, MockLlm, tx).with_speculation(false);
        let (vad_handle, audio_tx, pump) = drive(pipeline);

        {
            let mut g = vad_handle.lock().await;
            g.is_speech = true;
        }
        audio_tx.send(frame(512)).await.unwrap();
        assert!(
            await_event(&mut rx, Duration::from_millis(500), |e| matches!(
                e,
                PipelineEvent::SpeechStarted { .. }
            ))
            .await,
            "expected SpeechStarted"
        );

        {
            let mut g = vad_handle.lock().await;
            g.is_speech = false;
        }
        audio_tx.send(frame(512)).await.unwrap();

        // Collect the rest. With the worker, the order is now
        // SpeechEnded -> FinalTranscript -> LlmToken / Finished /
        // TurnMetrics. We don't care about the exact ordering between
        // FinalTranscript and SpeechEnded vs LLM events here — only
        // that all the expected event types fire.
        let rest = drain(&mut rx, Duration::from_millis(500)).await;
        let has_speech_ended = rest
            .iter()
            .any(|e| matches!(e, PipelineEvent::SpeechEnded { .. }));
        let final_text = rest.iter().find_map(|e| match e {
            PipelineEvent::FinalTranscript { text, .. } => Some(text.clone()),
            _ => None,
        });
        let has_token = rest
            .iter()
            .any(|e| matches!(e, PipelineEvent::LlmToken { text, .. } if text == "Hi"));
        let has_finished = rest
            .iter()
            .any(|e| matches!(e, PipelineEvent::LlmFinished { .. }));
        let has_metrics = rest
            .iter()
            .any(|e| matches!(e, PipelineEvent::TurnMetrics(_)));

        assert!(has_speech_ended, "expected SpeechEnded in {rest:?}");
        assert_eq!(
            final_text.as_deref(),
            Some("Hello machine"),
            "expected FinalTranscript with mock text in {rest:?}"
        );
        assert!(has_token, "expected LlmToken `Hi` in {rest:?}");
        assert!(has_finished, "expected LlmFinished in {rest:?}");
        assert!(has_metrics, "expected TurnMetrics in {rest:?}");

        drop(audio_tx);
        let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn turn_metrics_records_ttft_and_totals() {
        let (tx, mut rx) = mpsc::channel(64);
        let vad = ToggleMockVad { is_speech: false };
        let pipeline = Pipeline::new(vad, MockStt, MockLlm, tx).with_speculation(false);
        let (vad_handle, audio_tx, pump) = drive(pipeline);

        {
            let mut g = vad_handle.lock().await;
            g.is_speech = true;
        }
        audio_tx.send(frame(512)).await.unwrap();
        // Wait for SpeechStarted before flipping back to silence so
        // the state machine actually sees the (true, Speech) -> (true,
        // Silence) transition (otherwise the second frame can land
        // before the first has updated `is_user_speaking`).
        assert!(
            await_event(&mut rx, Duration::from_millis(500), |e| matches!(
                e,
                PipelineEvent::SpeechStarted { .. }
            ))
            .await
        );
        {
            let mut g = vad_handle.lock().await;
            g.is_speech = false;
        }
        audio_tx.send(frame(512)).await.unwrap();

        let events = drain(&mut rx, Duration::from_millis(500)).await;
        let metrics = events
            .into_iter()
            .find_map(|e| match e {
                PipelineEvent::TurnMetrics(m) => Some(m),
                _ => None,
            })
            .expect("TurnMetrics should fire");

        assert!(metrics.llm_ttft.is_some());
        assert!(metrics.llm_total >= metrics.llm_ttft.unwrap());
        assert_eq!(metrics.turn_id, 2);
        assert!(
            metrics.speculation_hit.is_none(),
            "no speculation was attempted (disabled)"
        );

        drop(audio_tx);
        let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;
    }

    #[tokio::test]
    async fn barge_in_drops_stale_llm_events_and_suppresses_metrics() {
        struct SlowLlm;
        impl LlmProvider for SlowLlm {
            fn capabilities(&self) -> crate::inference::llm::Capabilities {
                mock_capabilities("SlowLlm")
            }
            fn generate_stream(
                &mut self,
                _request: GenerationRequest,
                tx: mpsc::Sender<LlmEvent>,
                abort: Arc<AtomicBool>,
            ) -> Result<()> {
                tokio::spawn(async move {
                    for _ in 0..50 {
                        if abort.load(Ordering::Relaxed) {
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(5)).await;
                        if tx
                            .send(LlmEvent::Token(TokenFrame::now("x")))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    tx.send(LlmEvent::Finished {
                        reason: FinishReason::EndOfStream,
                    })
                    .await
                    .ok();
                });
                Ok(())
            }
        }

        let (tx, mut rx) = mpsc::channel(128);
        let vad = ToggleMockVad { is_speech: false };
        let pipeline = Pipeline::new(vad, MockStt, SlowLlm, tx).with_speculation(false);
        let (vad_handle, audio_tx, pump) = drive(pipeline);

        {
            let mut g = vad_handle.lock().await;
            g.is_speech = true;
        }
        audio_tx.send(frame(512)).await.unwrap();
        assert!(
            await_event(&mut rx, Duration::from_millis(500), |e| matches!(
                e,
                PipelineEvent::SpeechStarted { .. }
            ))
            .await
        );

        {
            let mut g = vad_handle.lock().await;
            g.is_speech = false;
        }
        audio_tx.send(frame(512)).await.unwrap();
        // Wait for the FinalTranscript that the worker emits — until
        // it arrives the LLM hasn't been launched yet.
        assert!(
            await_event(&mut rx, Duration::from_millis(500), |e| matches!(
                e,
                PipelineEvent::FinalTranscript { .. }
            ))
            .await
        );

        // Let SlowLlm emit a few tokens before we barge in so the
        // pre-barge stream has actually started.
        tokio::time::sleep(Duration::from_millis(20)).await;

        {
            let mut g = vad_handle.lock().await;
            g.is_speech = true;
        }
        audio_tx.send(frame(512)).await.unwrap();
        assert!(
            await_event(&mut rx, Duration::from_millis(500), |e| matches!(
                e,
                PipelineEvent::SpeechStarted { .. }
            ))
            .await
        );

        // Now drain for a window long enough for the SlowLlm to have
        // emitted more tokens / Finished if barge-in hadn't worked.
        let deadline = tokio::time::Instant::now() + Duration::from_millis(200);
        let mut tokens_after_barge = 0;
        let mut metrics_after_barge = 0;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, rx.recv()).await {
                Ok(Some(PipelineEvent::LlmToken { .. })) => tokens_after_barge += 1,
                Ok(Some(PipelineEvent::TurnMetrics(_))) => metrics_after_barge += 1,
                Ok(Some(_)) => {}
                _ => break,
            }
        }
        assert_eq!(tokens_after_barge, 0, "no tokens may flow after barge-in");
        assert_eq!(
            metrics_after_barge, 0,
            "no metrics may fire for the aborted turn"
        );

        drop(audio_tx);
        let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;
    }

    /// Drives the pipeline through SpeechStarted, two stable partials
    /// across the speculation-stability window, then a final whose
    /// text matches the speculated partial. Speculation should commit;
    /// `TurnMetrics.speculation_hit` = Some(true).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn speculation_hit_commits_and_drains_buffered_tokens() {
        let (tx, mut rx) = mpsc::channel::<PipelineEvent>(128);
        let vad = ToggleMockVad { is_speech: false };
        let stt = FixedStt {
            text: "open the pod bay doors".to_string(),
        };
        let pipeline = Pipeline::new(vad, stt, MockLlm, tx);
        let (vad_handle, audio_tx, pump) = drive(pipeline);

        {
            let mut g = vad_handle.lock().await;
            g.is_speech = true;
        }
        audio_tx.send(frame(512)).await.unwrap();
        assert!(
            await_event(&mut rx, Duration::from_millis(500), |e| matches!(
                e,
                PipelineEvent::SpeechStarted { .. }
            ))
            .await
        );

        // First partial — wait for it to surface so
        // `last_partial_changed_at` is set.
        audio_tx.send(frame(512)).await.unwrap();
        assert!(
            await_event(&mut rx, Duration::from_millis(500), |e| matches!(
                e,
                PipelineEvent::PartialTranscript { .. }
            ))
            .await
        );

        // Sleep past the stability window, then send a second partial
        // (same text). On its arrival the pipeline should kick off
        // speculation.
        tokio::time::sleep(SPECULATION_STABILITY + Duration::from_millis(50)).await;
        audio_tx.send(frame(512)).await.unwrap();
        // Wait for the second partial to ensure speculation kicked off.
        let _ = drain(&mut rx, Duration::from_millis(150)).await;

        // End speech.
        {
            let mut g = vad_handle.lock().await;
            g.is_speech = false;
        }
        audio_tx.send(frame(512)).await.unwrap();

        let rest = drain(&mut rx, Duration::from_millis(500)).await;
        let metrics = rest
            .iter()
            .find_map(|e| match e {
                PipelineEvent::TurnMetrics(m) => Some(m.clone()),
                _ => None,
            })
            .expect("TurnMetrics should fire on committed speculation");
        assert_eq!(metrics.speculation_hit, Some(true));
        let token_texts: Vec<&str> = rest
            .iter()
            .filter_map(|e| {
                if let PipelineEvent::LlmToken { text, .. } = e {
                    Some(text.as_str())
                } else {
                    None
                }
            })
            .collect();
        assert!(
            token_texts.contains(&"Hi"),
            "buffered speculation tokens should be drained to event stream, got {token_texts:?}"
        );

        drop(audio_tx);
        let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;
    }
}
