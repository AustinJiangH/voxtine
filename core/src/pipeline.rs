use crate::audio::core::barge_in::BargeInController;
use crate::audio::vad::{VadProvider, VadState};
use crate::inference::llm::{
    FinishReason, GenerationRequest, LlmEvent, LlmProvider, Message, SamplingParams, ToolCall,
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

/// Control command sent from the engine surface (or a UI "start call" /
/// "end call" button) to the running pipeline. Received on a dedicated
/// channel inside `run_loop` so it can't be starved by audio flow.
#[derive(Debug, Clone)]
pub enum ConversationCommand {
    /// Mark the conversation as active. Audio starts driving the VAD /
    /// STT / LLM / TTS flow. No history is touched — calling `Start`
    /// mid-conversation is a no-op.
    Start,
    /// End the current conversation cleanly:
    /// 1. Trigger barge-in so any in-flight LLM/TTS turn drops its work.
    /// 2. Clear rolling conversation history.
    /// 3. Call `LlmProvider::reset_conversation()` so the backend drops
    ///    its KV cache (no leftover tokens from the ended conversation
    ///    polluting the next one).
    /// 4. Mark the conversation inactive — audio is drained but no VAD
    ///    / STT / LLM work happens until `Start` fires again.
    End,
}

/// Sender handle for conversation commands. Held by the engine surface
/// so start/end can fire from the application without touching the
/// Pipeline directly.
pub type ConversationCommandSender = mpsc::Sender<ConversationCommand>;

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
    /// Number of prompt tokens the backend reused from its KV cache
    /// (via longest-common-prefix). `None` for backends that don't
    /// emit `LlmEvent::PromptProcessed` (the mock, for instance).
    /// On turn 1 expect ~0 (no history to reuse); on turn N+1 expect
    /// ~everything except the new user message.
    pub prompt_tokens_reused: Option<usize>,
    /// Number of prompt tokens the backend actually decoded this turn.
    /// Pairs with `prompt_tokens_reused` to tell you the reuse ratio.
    pub prompt_tokens_new: Option<usize>,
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
    /// Optional system prompt prepended to every LLM request.
    system_prompt: Option<String>,
    /// Sampling params applied to every LLM request.
    sampling: SamplingParams,
    /// Rolling conversation history (user + assistant turns, oldest first).
    /// Shared with the spawned LLM tasks so they can commit user/assistant
    /// messages after launch succeeds and after the model finishes
    /// naturally. Speculative runs only commit on the commit path; aborted
    /// runs commit nothing.
    history: Arc<StdMutex<Vec<Message>>>,
    /// Cap on history length (counts each message). Oldest dropped first.
    /// `None` = unbounded; the caller is responsible for staying inside
    /// the model's context window.
    history_limit: Option<usize>,
    /// Whether the conversation is currently active. When false, audio
    /// frames are drained (so the cpal channel doesn't backpressure)
    /// but VAD / STT / LLM / TTS work is skipped entirely. Defaults to
    /// true to preserve the auto-start behaviour existing tests + demos
    /// rely on; opt into deferred-start via `EngineBuilder::with_manual_start`.
    conversation_active: bool,
    /// Control-command receiver paired with the sender held by the
    /// engine. `None` when the pipeline is used directly (in-crate
    /// tests, bespoke integrations); the engine builder always wires a
    /// channel. Drained inside `run_loop` so `Start` / `End` commands
    /// arrive promptly regardless of audio flow.
    conv_rx: Option<mpsc::Receiver<ConversationCommand>>,
    /// Set true when an LLM turn launches; cleared on natural finish.
    /// Read in `Decision::SpeechStarted` so the barge-in log only fires
    /// when there's actually something to interrupt — the first user
    /// utterance of a fresh conversation shouldn't be flagged as an
    /// interruption. Shared with the spawned LLM task so it can clear
    /// the flag from anywhere.
    bot_response_in_flight: Arc<AtomicBool>,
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
            system_prompt: None,
            sampling: SamplingParams::default(),
            history: Arc::new(StdMutex::new(Vec::new())),
            history_limit: None,
            conversation_active: true,
            conv_rx: None,
            bot_response_in_flight: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Wire a conversation control channel. The engine builder calls
    /// this when constructing the pipeline; direct callers (tests,
    /// bespoke integrations) can skip it and the pipeline will run in
    /// the historical "always active" mode.
    ///
    /// `start_active` controls the initial state: `true` mirrors the
    /// pre-lifecycle behaviour (audio drives the pipeline immediately);
    /// `false` defers all voice work until a `Start` command arrives.
    pub fn with_conversation_control(
        mut self,
        rx: mpsc::Receiver<ConversationCommand>,
        start_active: bool,
    ) -> Self {
        self.conv_rx = Some(rx);
        self.conversation_active = start_active;
        self
    }

    /// Opt out of speculative LLM on partial transcripts. Useful for
    /// determinism-sensitive tests and for backends where a second
    /// in-flight LLM call would conflict on a shared KV cache.
    pub fn with_speculation(mut self, enabled: bool) -> Self {
        self.speculation_enabled = enabled;
        self
    }

    /// Prepend this system prompt to every LLM request the pipeline
    /// dispatches. Mirrors `LlmBrain::with_system_prompt` so Direct mode
    /// and Agent mode behave the same way.
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Override the default sampling params for every LLM request the
    /// pipeline dispatches.
    pub fn with_sampling(mut self, sampling: SamplingParams) -> Self {
        self.sampling = sampling;
        self
    }

    /// Cap rolling history at this many messages (user + assistant each
    /// count as one). Oldest dropped first when the limit is exceeded.
    pub fn with_history_limit(mut self, n: usize) -> Self {
        self.history_limit = Some(n);
        self
    }

    /// Number of messages in the rolling conversation history. Useful
    /// for tests and for surfacing "context fullness" to a UI.
    pub fn history_len(&self) -> usize {
        self.history.lock().unwrap().len()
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

        // Take the conversation-command receiver out of self so we can
        // select on it without holding a mutable borrow. If the pipeline
        // wasn't wired with a control channel, we skip that select arm
        // via `std::future::pending()` so the loop just waits on audio +
        // STT like before.
        let mut conv_rx = self.conv_rx.take();

        loop {
            tokio::select! {
                biased;
                // Conversation commands win over audio. Without this,
                // a Start arriving concurrently with a burst of frames
                // would be processed after the frames, and those frames
                // would be dropped as "inactive" instead of driving the
                // just-started conversation. Commands are rare (one per
                // user intent, not per audio frame) so giving them
                // priority costs ~nothing.
                maybe_cmd = conv_recv(&mut conv_rx) => {
                    match maybe_cmd {
                        Some(ConversationCommand::Start) => self.handle_start_conversation(),
                        Some(ConversationCommand::End) => {
                            self.handle_end_conversation().await;
                        }
                        None => {
                            // Channel closed — engine dropped its sender.
                            // Fall back to the "no control" behaviour for
                            // the rest of the loop.
                            conv_rx = None;
                        }
                    }
                }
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

    /// Handle `ConversationCommand::Start`. Idempotent — calling while
    /// already active is a no-op. Doesn't touch history (that's the
    /// responsibility of `End`), so it's safe to start/stop/start the
    /// same conversation without losing context.
    fn handle_start_conversation(&mut self) {
        if self.conversation_active {
            return;
        }
        self.conversation_active = true;
        log::info!("pipeline: conversation started");
    }

    /// Handle `ConversationCommand::End`. Aborts any in-flight turn,
    /// clears history, resets the LLM backend's KV cache, and marks the
    /// pipeline inactive so subsequent audio frames are drained but not
    /// processed. Also resets per-turn state (speculation, partial
    /// tracking, the VAD speaking flag) so the next `Start` begins from
    /// a clean slate.
    async fn handle_end_conversation(&mut self) {
        if !self.conversation_active {
            return;
        }
        log::info!("pipeline: ending conversation — clearing history + KV cache");

        // 1. Trigger barge-in so any in-flight LLM / TTS turn drops work
        //    and downstream sinks flush.
        self.barge_in.trigger();
        self.abort_speculation();

        // 2. Reset per-turn transient state. Without this, stale
        //    `pending_final` / `partial_in_flight` could corrupt the
        //    next conversation's first turn.
        self.is_user_speaking = false;
        self.last_partial_at = None;
        self.last_partial_text = None;
        self.last_partial_changed_at = None;
        self.partial_in_flight = false;
        self.pending_final = None;
        self.current_turn = None;

        // 3. Drop every message in rolling history — the next
        //    conversation starts from system-prompt + first user turn.
        self.history.lock().unwrap().clear();

        // 4. Reset the backend's conversational state. For llama.cpp
        //    that drops the KV cache so the next turn's prompt decodes
        //    from scratch (no leftover tokens from the ended
        //    conversation polluting prefix matching).
        self.llm.lock().await.reset_conversation();

        self.conversation_active = false;
    }

    /// Audio-side handler: VAD + state machine + command emission.
    /// MUST stay cheap; everything expensive runs on the worker.
    async fn handle_audio_frame(
        &mut self,
        frame: AudioFrame,
        stt_cmd_tx: &mpsc::Sender<SttCommand>,
    ) -> Result<()> {
        // Conversation inactive: drain the frame but don't touch VAD,
        // the STT worker, or the audio-driven state machine. Dropping
        // on the floor is correct here — there's no downstream work to
        // do, and we MUST keep reading from `audio_rx` or the cpal
        // source's bounded channel would backpressure the OS callback.
        if !self.conversation_active {
            // Track for observability: if the audio loop is "running"
            // but we're silently dropping, the trace tells us that at
            // the TRACE level without spamming INFO-level logs.
            tracing::trace!(
                "pipeline: dropping audio frame — conversation inactive"
            );
            let _ = frame;
            let _ = stt_cmd_tx;
            return Ok(());
        }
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
                // Read BEFORE trigger so we know whether this transition
                // actually interrupted something. Use Acquire to pair
                // with the Release-store the LLM forwarder makes when it
                // sets the flag at turn launch.
                let was_responding =
                    self.bot_response_in_flight.swap(false, Ordering::AcqRel);
                self.barge_in.trigger();
                self.abort_speculation();
                if was_responding {
                    // The bot was mid-response (LLM still streaming or
                    // TTS still playing) when the user spoke — that's a
                    // real interruption. Aborted turns don't reach the
                    // metrics-emit point, so without this log the turn
                    // simply vanishes from the log timeline. Keep the
                    // emoji distinct from `🎙 speech started` so it's
                    // scannable in a long session.
                    tracing::info!(target: "pipeline", "🛑 barge-in — user interrupted bot response");
                }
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
                    // Release paired with the forwarder's Acquire load
                    // on turn_id_slot: even though commit_flag's
                    // Release below is what the forwarder gates on, we
                    // keep this write Release so any reader that skips
                    // the commit_flag check (e.g. a future code path)
                    // still sees a consistent view.
                    spec.turn_id_slot.store(turn_id, Ordering::Release);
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
                        self.system_prompt.clone(),
                        self.sampling.clone(),
                        self.history.clone(),
                        self.history_limit,
                        self.bot_response_in_flight.clone(),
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
                    self.system_prompt.clone(),
                    self.sampling.clone(),
                    self.history.clone(),
                    self.history_limit,
                    self.bot_response_in_flight.clone(),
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
        let prompt_token_slot: Arc<StdMutex<Option<(usize, usize)>>> =
            Arc::new(StdMutex::new(None));
        let decision = Arc::new(Notify::new());

        // Build the request from history + the speculative user message.
        // The user message is NOT yet committed to history — speculation
        // may abort if the partial doesn't match the final transcript,
        // in which case the user message is recorded by the
        // `spawn_normal_llm_run` fall-through path instead.
        let user_message = Message::user(text.clone());
        let request = build_request_with_history(
            &self.history,
            self.history_limit,
            self.system_prompt.clone(),
            self.sampling.clone(),
            user_message.clone(),
        );

        let mut llm = self.llm.lock().await;
        let (llm_tx, llm_rx) = mpsc::channel::<LlmEvent>(32);
        llm.generate_stream(request, llm_tx, abort_flag.clone())?;
        drop(llm);
        // Speculation has launched the LLM — mark the response in
        // flight so the next SpeechStarted is identifiable as a real
        // interruption. Cleared by the spec forwarder at exit.
        self.bot_response_in_flight.store(true, Ordering::Release);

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
            history: self.history.clone(),
            history_limit: self.history_limit,
            prompt_token_slot: prompt_token_slot.clone(),
            user_message,
            bot_response_in_flight: self.bot_response_in_flight.clone(),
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
///
/// History semantics: the full conversation history is prepended to
/// the request so the model has cross-turn context. *Nothing* commits
/// to history until natural finish (EOS or MaxTokens). On natural
/// finish we append the user message + the structured turn segments
/// (assistant-with-tool-calls + tool results + final assistant text)
/// in one atomic batch so the next turn sees the full structure.
/// Barge-in, error, and tool-timeout outcomes commit nothing — those
/// turns "didn't happen" from the model's perspective, which is the
/// right model: a barge-in means the user moved on, and a tool-timeout
/// or backend error means the assistant never produced a coherent
/// reply.
#[allow(clippy::too_many_arguments)]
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
    system_prompt: Option<String>,
    sampling: SamplingParams,
    history: Arc<StdMutex<Vec<Message>>>,
    history_limit: Option<usize>,
    bot_response_in_flight: Arc<AtomicBool>,
) -> Result<()> {
    let turn_id = barge.reset_for_new_generation();
    let abort_signal = barge.abort_flag();
    let controller = barge;

    let user_message = Message::user(user_text);
    let initial_request = build_request_with_history(
        &history,
        history_limit,
        system_prompt,
        sampling,
        user_message.clone(),
    );
    let (initial_tx, initial_rx) = mpsc::channel::<LlmEvent>(32);
    {
        let mut guard = llm.lock().await;
        guard.generate_stream(initial_request.clone(), initial_tx, abort_signal.clone())?;
    }
    // LLM launched — mark response in-flight so the next SpeechStarted
    // can correctly identify itself as a barge-in. Cleared at every
    // exit point of the spawned task below (natural finish, error,
    // tool-dispatch failure).
    bot_response_in_flight.store(true, Ordering::Release);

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
        // KV-reuse counters. Accumulate across in-turn continuations —
        // tool dispatch fires `generate_stream` again, and each invocation
        // emits its own `PromptProcessed`. We sum them so TurnMetrics
        // reflects the whole turn's cost, not just the final continuation.
        let mut prompt_tokens_reused: Option<usize> = None;
        let mut prompt_tokens_new: Option<usize> = None;
        // Structured per-turn segments: each in-turn tool dispatch
        // produces an `assistant_with_tool_calls` segment + one
        // `tool` segment per call. The final assistant reply (if any)
        // gets appended on natural finish. All segments commit together
        // to history at natural finish, with the user message at the
        // front — preserving the full sequence so the next turn sees
        // structurally what happened in this turn.
        let mut turn_segments: Vec<Message> = Vec::new();

        'turn: loop {
            while let Some(event) = llm_rx.recv().await {
                if controller.generation() != turn_id {
                    return;
                }
                let pipe_event = match event {
                    LlmEvent::PromptProcessed { reused_tokens, new_tokens } => {
                        // Sum across continuations; see comment at the
                        // accumulator declaration.
                        *prompt_tokens_reused.get_or_insert(0) += reused_tokens;
                        *prompt_tokens_new.get_or_insert(0) += new_tokens;
                        // Not surfaced as a PipelineEvent — the numbers
                        // land in TurnMetrics at the turn's end.
                        continue;
                    }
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
                                    // Structured commit of this segment:
                                    // an assistant message that lists the
                                    // tool calls it requested, followed
                                    // by one tool-result message per call.
                                    // These join `turn_segments` and are
                                    // included in the continuation
                                    // request alongside everything from
                                    // earlier in the turn — the model
                                    // sees the full chain.
                                    let calls_for_segment = pending_calls.clone();
                                    turn_segments.push(Message::assistant_with_tool_calls(
                                        std::mem::take(&mut assistant_text_so_far),
                                        calls_for_segment,
                                    ));
                                    for call in &pending_calls {
                                        let result = results
                                            .get(&call.call_id)
                                            .cloned()
                                            .unwrap_or_default();
                                        turn_segments
                                            .push(Message::tool(result, &call.call_id));
                                    }
                                    let cont = build_continuation_request_with_segments(
                                        &current_request,
                                        &history,
                                        history_limit,
                                        &user_message,
                                        &turn_segments,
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
                                            prompt_tokens_reused,
                                            prompt_tokens_new,
                                        )
                                        .await;
                                        return;
                                    }
                                    current_request = cont;
                                    llm_rx = cont_rx;
                                    pending_calls.clear();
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
                                        prompt_tokens_reused,
                                        prompt_tokens_new,
                                    )
                                    .await;
                                    return;
                                }
                            }
                        }
                        // Natural finish (or error from a backend that
                        // returned a non-tool Finished). On EOS or
                        // MaxTokens, atomically commit the user message
                        // + every accumulated turn segment + the final
                        // assistant reply. Any other reason (Error,
                        // ToolCall-without-dispatch) leaves history
                        // untouched — the turn didn't really produce a
                        // reply, so the next turn shouldn't see one.
                        if matches!(reason, FinishReason::EndOfStream | FinishReason::MaxTokens)
                        {
                            // Push the final assistant segment if any
                            // text accumulated since the last tool
                            // dispatch (or the whole turn if there was
                            // no dispatch at all).
                            if !assistant_text_so_far.is_empty() {
                                turn_segments.push(Message::assistant(std::mem::take(
                                    &mut assistant_text_so_far,
                                )));
                            }
                            // Atomic batch: lock once, push everything.
                            // (The lock is uncontended — the pipeline
                            // doesn't peek at history mid-turn.)
                            commit_turn_to_history(
                                &history,
                                history_limit,
                                user_message.clone(),
                                std::mem::take(&mut turn_segments),
                            );
                        }
                        // Bot response is no longer in flight. The next
                        // SpeechStarted shouldn't log "barge-in" because
                        // there's nothing to interrupt.
                        bot_response_in_flight.store(false, Ordering::Release);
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
                            prompt_tokens_reused,
                            prompt_tokens_new,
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

/// Await a conversation command, falling back to `pending()` when the
/// pipeline wasn't wired with a control channel. Pulled out into its
/// own helper so the `tokio::select!` arm stays a single expression.
async fn conv_recv(
    rx: &mut Option<mpsc::Receiver<ConversationCommand>>,
) -> Option<ConversationCommand> {
    match rx {
        Some(r) => r.recv().await,
        None => std::future::pending().await,
    }
}

/// Build a `GenerationRequest` from rolling history + a fresh user
/// message. The history is cloned (we don't want the LLM call to hold
/// the lock across an async/spawn boundary) and the user message is
/// appended in the returned messages list — but NOT pushed into history
/// itself. Callers commit the user message to history separately, after
/// `generate_stream` returns Ok.
fn build_request_with_history(
    history: &Arc<StdMutex<Vec<Message>>>,
    history_limit: Option<usize>,
    system_prompt: Option<String>,
    sampling: SamplingParams,
    user_message: Message,
) -> GenerationRequest {
    let mut messages = {
        let h = history.lock().unwrap();
        h.clone()
    };
    messages.push(user_message);
    if let Some(limit) = history_limit {
        if messages.len() > limit {
            let drop = messages.len() - limit;
            messages.drain(0..drop);
        }
    }
    GenerationRequest {
        messages,
        system_prompt,
        sampling,
        max_tokens: None,
        stop: Vec::new(),
        tools: Vec::new(),
    }
}

/// Append `msg` to history and trim to `history_limit` from the front.
fn push_history_with_limit(
    history: &Arc<StdMutex<Vec<Message>>>,
    history_limit: Option<usize>,
    msg: Message,
) {
    let mut h = history.lock().unwrap();
    h.push(msg);
    if let Some(limit) = history_limit {
        if h.len() > limit {
            let drop = h.len() - limit;
            h.drain(0..drop);
        }
    }
}

/// Build a continuation request after a tool dispatch. Messages are
/// re-derived from scratch — history snapshot + the (uncommitted) user
/// message + every segment accumulated in the turn so far — so the
/// model sees the full structure: prior turns, this turn's user input,
/// and every assistant/tool exchange that's happened in the turn.
///
/// `template` is the originating request, used only for the
/// non-message fields (system_prompt, sampling, tools, max_tokens,
/// stop) — its `messages` field is intentionally ignored because we're
/// rebuilding from authoritative state.
fn build_continuation_request_with_segments(
    template: &GenerationRequest,
    history: &Arc<StdMutex<Vec<Message>>>,
    history_limit: Option<usize>,
    user_message: &Message,
    turn_segments: &[Message],
) -> GenerationRequest {
    let mut messages: Vec<Message> = history.lock().unwrap().clone();
    messages.push(user_message.clone());
    messages.extend(turn_segments.iter().cloned());
    if let Some(limit) = history_limit {
        if messages.len() > limit {
            let drop = messages.len() - limit;
            messages.drain(0..drop);
        }
    }
    GenerationRequest {
        messages,
        system_prompt: template.system_prompt.clone(),
        sampling: template.sampling.clone(),
        max_tokens: template.max_tokens,
        stop: template.stop.clone(),
        tools: template.tools.clone(),
    }
}

/// Atomically commit a completed turn to history: the user message,
/// followed by every accumulated turn segment (assistant-with-calls,
/// tool results, final assistant text). Trim to `history_limit` once
/// at the end. Holding the lock for the whole batch is safe — the
/// pipeline doesn't read history mid-turn, so there's no contention.
fn commit_turn_to_history(
    history: &Arc<StdMutex<Vec<Message>>>,
    history_limit: Option<usize>,
    user_message: Message,
    turn_segments: Vec<Message>,
) {
    let mut h = history.lock().unwrap();
    h.push(user_message);
    h.extend(turn_segments);
    if let Some(limit) = history_limit {
        if h.len() > limit {
            let drop = h.len() - limit;
            h.drain(0..drop);
        }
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
    prompt_tokens_reused: Option<usize>,
    prompt_tokens_new: Option<usize>,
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
        prompt_tokens_reused,
        prompt_tokens_new,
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
    /// Conversation history shared with the pipeline. Speculation
    /// commits both `user_message` and the final assistant text
    /// here on the commit + natural-finish path. Aborted speculations
    /// commit nothing — the fall-through `spawn_normal_llm_run` handles
    /// history for the actual final transcript.
    history: Arc<StdMutex<Vec<Message>>>,
    history_limit: Option<usize>,
    user_message: Message,
    /// Captured prompt-reuse counts from `LlmEvent::PromptProcessed`.
    /// Speculation only fires `generate_stream` once so a single
    /// `(reused, new)` pair is sufficient — no accumulator needed.
    prompt_token_slot: Arc<StdMutex<Option<(usize, usize)>>>,
    /// Cleared by the forwarder on natural finish (committed-EOS path).
    /// The pipeline's `Decision::SpeechStarted` reads this to decide
    /// whether to log a barge-in notification — set to true here when
    /// speculation launches the LLM, cleared when the response wraps
    /// up cleanly. Aborted speculations don't need to clear it
    /// explicitly: the next SpeechStarted's swap-false will handle it.
    bot_response_in_flight: Arc<AtomicBool>,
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
        history,
        history_limit,
        user_message,
        prompt_token_slot,
        bot_response_in_flight,
    } = args;

    tokio::spawn(async move {
        let mut committed = false;
        // Full assistant text accumulated across both Buffering and
        // Passthrough phases. Committed to history iff the forwarder
        // reaches a natural finish (EndOfStream / MaxTokens) in the
        // committed state.
        let mut assistant_text = String::new();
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
                            // Commit landed after llm_rx closed. Drain
                            // and commit history (the LLM emitted a
                            // complete reply during the user's silence;
                            // user_message becomes the turn's input,
                            // assistant_text the turn's reply).
                            push_history_with_limit(
                                &history,
                                history_limit,
                                user_message.clone(),
                            );
                            commit_and_drain(
                                &event_tx,
                                &buffered,
                                &turn_id_slot,
                                speech_started_at,
                                &speech_ended_slot,
                                &stt_final_latency_slot,
                                &first_token_at,
                                &first_sentence_at,
                                &prompt_token_slot,
                                &controller,
                                &history,
                                history_limit,
                                std::mem::take(&mut assistant_text),
                            )
                            .await;
                            // commit_and_drain emits Finished; the spec
                            // run is over so the in-flight flag clears.
                            bot_response_in_flight
                                .store(false, Ordering::Release);
                            return;
                        }
                    };
                    if abort_flag.load(Ordering::Acquire) {
                        return;
                    }

                    // Record first-time stamps regardless of commit state.
                    // Also accumulate token text — we need the full
                    // assistant reply for history if the run commits and
                    // finishes naturally. PromptProcessed arrives before
                    // the first token; stash it so `emit_finished` can
                    // stamp TurnMetrics.
                    match &event {
                        LlmEvent::Token(t) => {
                            let mut slot = first_token_at.lock().unwrap();
                            if slot.is_none() {
                                *slot = Some(t.emitted_at);
                            }
                            assistant_text.push_str(&t.text);
                        }
                        LlmEvent::SentenceBoundary(s) => {
                            let mut slot = first_sentence_at.lock().unwrap();
                            if slot.is_none() {
                                *slot = Some(s.emitted_at);
                            }
                        }
                        LlmEvent::PromptProcessed { reused_tokens, new_tokens } => {
                            *prompt_token_slot.lock().unwrap() =
                                Some((*reused_tokens, *new_tokens));
                            // Don't forward / buffer: this event is
                            // pipeline-internal metadata, not a token.
                            continue;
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
                        // Commit the speculative user message NOW that we
                        // know the speculation matched the final transcript.
                        // (Aborts return early before this block, so
                        // history is never polluted on a miss.)
                        push_history_with_limit(
                            &history,
                            history_limit,
                            user_message.clone(),
                        );
                        let drained: Vec<LlmEvent> = {
                            let mut buf = buffered.lock().unwrap();
                            std::mem::take(&mut *buf)
                        };
                        let turn_id = turn_id_slot.load(Ordering::Acquire);
                        for ev in drained {
                            if controller.generation() != turn_id {
                                return;
                            }
                            // PromptProcessed is pipeline-internal
                            // metadata, not a pipe event. Without this
                            // explicit capture the in-line commit path
                            // silently loses the KV-reuse metric — the
                            // commit_and_drain helper handles it, but
                            // this active-recv path (the common case
                            // for speculation hits) previously fell
                            // through `to_pipe_event` which returns
                            // None for PromptProcessed and dropped it.
                            if let LlmEvent::PromptProcessed {
                                reused_tokens,
                                new_tokens,
                            } = &ev
                            {
                                *prompt_token_slot.lock().unwrap() =
                                    Some((*reused_tokens, *new_tokens));
                                continue;
                            }
                            if let Some(pe) = to_pipe_event(ev, turn_id) {
                                if event_tx.send(pe).await.is_err() {
                                    return;
                                }
                            }
                        }
                    }

                    if committed {
                        let turn_id = turn_id_slot.load(Ordering::Acquire);
                        if controller.generation() != turn_id {
                            return;
                        }
                        match event {
                            LlmEvent::Finished { reason } => {
                                if matches!(
                                    reason,
                                    FinishReason::EndOfStream | FinishReason::MaxTokens
                                ) && !assistant_text.is_empty()
                                {
                                    push_history_with_limit(
                                        &history,
                                        history_limit,
                                        Message::assistant(std::mem::take(&mut assistant_text)),
                                    );
                                }
                                // Spec response done — clear the in-flight
                                // flag for accurate barge-in logging next
                                // SpeechStarted.
                                bot_response_in_flight
                                    .store(false, Ordering::Release);
                                emit_finished(
                                    &event_tx,
                                    turn_id,
                                    speech_started_at,
                                    &speech_ended_slot,
                                    &stt_final_latency_slot,
                                    &first_token_at,
                                    &first_sentence_at,
                                    &prompt_token_slot,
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

#[allow(clippy::too_many_arguments)]
async fn commit_and_drain(
    event_tx: &mpsc::Sender<PipelineEvent>,
    buffered: &Arc<StdMutex<Vec<LlmEvent>>>,
    turn_id_slot: &Arc<AtomicU64>,
    speech_started_at: Instant,
    speech_ended_slot: &Arc<StdMutex<Option<Instant>>>,
    stt_final_latency_slot: &Arc<StdMutex<Duration>>,
    first_token_at: &Arc<StdMutex<Option<Instant>>>,
    first_sentence_at: &Arc<StdMutex<Option<Instant>>>,
    prompt_token_slot: &Arc<StdMutex<Option<(usize, usize)>>>,
    controller: &BargeInController,
    history: &Arc<StdMutex<Vec<Message>>>,
    history_limit: Option<usize>,
    assistant_text_so_far: String,
) {
    let turn_id = turn_id_slot.load(Ordering::Acquire);
    if controller.generation() != turn_id {
        return;
    }
    let drained: Vec<LlmEvent> = {
        let mut buf = buffered.lock().unwrap();
        std::mem::take(&mut *buf)
    };
    let mut finish_reason: Option<FinishReason> = None;
    // `assistant_text_so_far` already carries every Token's text — the
    // forwarder's main loop pushed to it in the match-arm on Token
    // before buffering. Re-accumulating from drained tokens here would
    // double the text committed to history. We only forward drained
    // events (and capture metadata below); we DON'T re-append tokens.
    let assistant_text = assistant_text_so_far;
    for ev in drained {
        if let LlmEvent::PromptProcessed { reused_tokens, new_tokens } = &ev {
            *prompt_token_slot.lock().unwrap() = Some((*reused_tokens, *new_tokens));
            continue;
        }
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
        if matches!(reason, FinishReason::EndOfStream | FinishReason::MaxTokens)
            && !assistant_text.is_empty()
        {
            push_history_with_limit(history, history_limit, Message::assistant(assistant_text));
        }
        emit_finished(
            event_tx,
            turn_id,
            speech_started_at,
            speech_ended_slot,
            stt_final_latency_slot,
            first_token_at,
            first_sentence_at,
            prompt_token_slot,
            reason,
        )
        .await;
    }
}

#[allow(clippy::too_many_arguments)]
async fn emit_finished(
    event_tx: &mpsc::Sender<PipelineEvent>,
    turn_id: u64,
    speech_started_at: Instant,
    speech_ended_slot: &Arc<StdMutex<Option<Instant>>>,
    stt_final_latency_slot: &Arc<StdMutex<Duration>>,
    first_token_at: &Arc<StdMutex<Option<Instant>>>,
    first_sentence_at: &Arc<StdMutex<Option<Instant>>>,
    prompt_token_slot: &Arc<StdMutex<Option<(usize, usize)>>>,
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
    let (prompt_reused, prompt_new) = match *prompt_token_slot.lock().unwrap() {
        Some((r, n)) => (Some(r), Some(n)),
        None => (None, None),
    };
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
        prompt_tokens_reused: prompt_reused,
        prompt_tokens_new: prompt_new,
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
        // PromptProcessed is pipeline-internal metadata — captured into
        // TurnMetrics directly, not re-emitted to subscribers.
        LlmEvent::PromptProcessed { .. } => None,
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

    // ---- Multi-turn history tests ---------------------------------------

    /// STT provider that returns a different transcript per `transcribe`
    /// call, drawing from a queue. Used by the multi-turn history tests
    /// so each turn's user message is distinct (and thus traceable into
    /// the next turn's request.messages).
    struct SequenceStt {
        transcripts: Arc<StdMutex<Vec<String>>>,
        next: Arc<AtomicUsize>,
    }
    impl SttProvider for SequenceStt {
        fn push_audio(&mut self, _frame: &AudioFrame) {}
        fn clear_buffer(&mut self) {}
        fn set_start_offset(&mut self) {}
        fn transcribe(&mut self, _is_final: bool) -> Result<Transcript> {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            let text = self
                .transcripts
                .lock()
                .unwrap()
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("transcript-{i}"));
            Ok(Transcript::now(text, true))
        }
    }

    /// LLM that records every `GenerationRequest` it receives (so tests
    /// can assert what messages / system_prompt the pipeline sent) and
    /// emits a per-turn reply from a queue.
    struct CapturingLlm {
        requests: Arc<StdMutex<Vec<GenerationRequest>>>,
        replies: Arc<StdMutex<Vec<String>>>,
        next: Arc<AtomicUsize>,
    }
    impl LlmProvider for CapturingLlm {
        fn capabilities(&self) -> crate::inference::llm::Capabilities {
            mock_capabilities("CapturingLlm")
        }
        fn generate_stream(
            &mut self,
            request: GenerationRequest,
            tx: mpsc::Sender<LlmEvent>,
            _abort: Arc<AtomicBool>,
        ) -> Result<()> {
            self.requests.lock().unwrap().push(request);
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            let reply = self
                .replies
                .lock()
                .unwrap()
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("reply-{i}"));
            tokio::spawn(async move {
                tx.send(LlmEvent::Token(TokenFrame::now(reply))).await.ok();
                tx.send(LlmEvent::Finished {
                    reason: FinishReason::EndOfStream,
                })
                .await
                .ok();
            });
            Ok(())
        }
    }

    /// Run one turn through the pipeline and wait for `TurnMetrics` to
    /// fire (the unambiguous "turn is over" signal).
    async fn drive_one_turn(
        vad_handle: &Arc<Mutex<ToggleMockVad>>,
        audio_tx: &mpsc::Sender<AudioFrame>,
        rx: &mut mpsc::Receiver<PipelineEvent>,
    ) {
        // Speech start.
        {
            let mut g = vad_handle.lock().await;
            g.is_speech = true;
        }
        audio_tx.send(frame(512)).await.unwrap();
        assert!(
            await_event(rx, Duration::from_millis(500), |e| matches!(
                e,
                PipelineEvent::SpeechStarted { .. }
            ))
            .await,
            "expected SpeechStarted"
        );
        // Speech end.
        {
            let mut g = vad_handle.lock().await;
            g.is_speech = false;
        }
        audio_tx.send(frame(512)).await.unwrap();
        // Wait for the turn to wrap up (TurnMetrics is the last event).
        assert!(
            await_event(rx, Duration::from_millis(1000), |e| matches!(
                e,
                PipelineEvent::TurnMetrics(_)
            ))
            .await,
            "expected TurnMetrics within timeout"
        );
    }

    /// Two-turn integration test: confirm the second turn's
    /// `GenerationRequest.messages` carries the first turn's user
    /// message AND the first turn's assistant reply. This is the
    /// regression test for the bug where Direct mode launched every
    /// LLM call as a fresh `from_user(text)` and the model had no
    /// cross-turn context.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pipeline_passes_history_across_turns() {
        let requests: Arc<StdMutex<Vec<GenerationRequest>>> = Arc::new(StdMutex::new(Vec::new()));
        let llm = CapturingLlm {
            requests: requests.clone(),
            replies: Arc::new(StdMutex::new(vec!["reply-A".into(), "reply-B".into()])),
            next: Arc::new(AtomicUsize::new(0)),
        };
        let stt = SequenceStt {
            transcripts: Arc::new(StdMutex::new(vec!["hello".into(), "follow up".into()])),
            next: Arc::new(AtomicUsize::new(0)),
        };
        let (tx, mut rx) = mpsc::channel::<PipelineEvent>(128);
        let pipeline = Pipeline::new(ToggleMockVad { is_speech: false }, stt, llm, tx)
            .with_speculation(false);
        let (vad_handle, audio_tx, pump) = drive(pipeline);

        drive_one_turn(&vad_handle, &audio_tx, &mut rx).await;
        drive_one_turn(&vad_handle, &audio_tx, &mut rx).await;

        let captured = requests.lock().unwrap().clone();
        assert_eq!(
            captured.len(),
            2,
            "expected exactly 2 LLM launches, got {}",
            captured.len()
        );

        // Turn 1: just the new user message.
        assert_eq!(captured[0].messages.len(), 1);
        assert_eq!(captured[0].messages[0].role, crate::inference::llm::Role::User);
        assert_eq!(captured[0].messages[0].content, "hello");

        // Turn 2: prior user + prior assistant + new user.
        assert_eq!(
            captured[1].messages.len(),
            3,
            "turn 2 must include prior user + prior assistant + new user, got {:?}",
            captured[1]
                .messages
                .iter()
                .map(|m| (m.role, m.content.clone()))
                .collect::<Vec<_>>()
        );
        assert_eq!(captured[1].messages[0].role, crate::inference::llm::Role::User);
        assert_eq!(captured[1].messages[0].content, "hello");
        assert_eq!(
            captured[1].messages[1].role,
            crate::inference::llm::Role::Assistant
        );
        assert_eq!(captured[1].messages[1].content, "reply-A");
        assert_eq!(captured[1].messages[2].role, crate::inference::llm::Role::User);
        assert_eq!(captured[1].messages[2].content, "follow up");

        drop(audio_tx);
        let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;
    }

    /// `Pipeline::with_system_prompt` sets the request's `system_prompt`
    /// field on every launch.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pipeline_passes_system_prompt_to_llm() {
        let requests: Arc<StdMutex<Vec<GenerationRequest>>> = Arc::new(StdMutex::new(Vec::new()));
        let llm = CapturingLlm {
            requests: requests.clone(),
            replies: Arc::new(StdMutex::new(vec!["ok".into()])),
            next: Arc::new(AtomicUsize::new(0)),
        };
        let stt = SequenceStt {
            transcripts: Arc::new(StdMutex::new(vec!["hi".into()])),
            next: Arc::new(AtomicUsize::new(0)),
        };
        let (tx, mut rx) = mpsc::channel::<PipelineEvent>(64);
        let pipeline = Pipeline::new(ToggleMockVad { is_speech: false }, stt, llm, tx)
            .with_speculation(false)
            .with_system_prompt("be terse");
        let (vad_handle, audio_tx, pump) = drive(pipeline);

        drive_one_turn(&vad_handle, &audio_tx, &mut rx).await;

        let captured = requests.lock().unwrap().clone();
        assert_eq!(captured.len(), 1);
        assert_eq!(
            captured[0].system_prompt.as_deref(),
            Some("be terse"),
            "system_prompt must reach the LLM"
        );

        drop(audio_tx);
        let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;
    }

    /// `with_history_limit(n)` caps the messages handed to the LLM.
    /// Drive 3 turns with a limit of 2: by turn 3 the pipeline should
    /// have dropped the oldest messages so the request carries only
    /// the most-recent 2.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pipeline_history_respects_limit() {
        let requests: Arc<StdMutex<Vec<GenerationRequest>>> = Arc::new(StdMutex::new(Vec::new()));
        let llm = CapturingLlm {
            requests: requests.clone(),
            replies: Arc::new(StdMutex::new(vec![
                "r1".into(),
                "r2".into(),
                "r3".into(),
            ])),
            next: Arc::new(AtomicUsize::new(0)),
        };
        let stt = SequenceStt {
            transcripts: Arc::new(StdMutex::new(vec![
                "u1".into(),
                "u2".into(),
                "u3".into(),
            ])),
            next: Arc::new(AtomicUsize::new(0)),
        };
        let (tx, mut rx) = mpsc::channel::<PipelineEvent>(128);
        let pipeline = Pipeline::new(ToggleMockVad { is_speech: false }, stt, llm, tx)
            .with_speculation(false)
            .with_history_limit(2);
        let (vad_handle, audio_tx, pump) = drive(pipeline);

        drive_one_turn(&vad_handle, &audio_tx, &mut rx).await;
        drive_one_turn(&vad_handle, &audio_tx, &mut rx).await;
        drive_one_turn(&vad_handle, &audio_tx, &mut rx).await;

        let captured = requests.lock().unwrap().clone();
        assert_eq!(captured.len(), 3);
        // Turn 3's request must be capped at 2 messages — the limit
        // applies post-append, so the oldest get dropped.
        assert_eq!(
            captured[2].messages.len(),
            2,
            "history_limit=2 should clamp messages handed to the LLM, got {:?}",
            captured[2]
                .messages
                .iter()
                .map(|m| (m.role, m.content.clone()))
                .collect::<Vec<_>>()
        );
        // The most-recent assistant + new user must be what's kept
        // (turn-2 assistant "r2" + turn-3 user "u3").
        assert_eq!(captured[2].messages[0].content, "r2");
        assert_eq!(captured[2].messages[1].content, "u3");

        drop(audio_tx);
        let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;
    }

    // ---- Helper fn unit tests -------------------------------------------

    #[test]
    fn helper_build_request_with_history_appends_user_message() {
        let history = Arc::new(StdMutex::new(vec![
            Message::user("u1".to_string()),
            Message::assistant("a1".to_string()),
        ]));
        let req = build_request_with_history(
            &history,
            None,
            Some("system".to_string()),
            SamplingParams::default(),
            Message::user("u2".to_string()),
        );
        assert_eq!(req.system_prompt.as_deref(), Some("system"));
        assert_eq!(req.messages.len(), 3);
        assert_eq!(req.messages[0].content, "u1");
        assert_eq!(req.messages[1].content, "a1");
        assert_eq!(req.messages[2].content, "u2");
        // Helper must NOT mutate the source history; that's the
        // caller's responsibility (they commit only after launch
        // succeeds).
        assert_eq!(history.lock().unwrap().len(), 2);
    }

    #[test]
    fn helper_build_request_with_history_caps_at_limit() {
        let history = Arc::new(StdMutex::new(vec![
            Message::user("u1".to_string()),
            Message::assistant("a1".to_string()),
            Message::user("u2".to_string()),
            Message::assistant("a2".to_string()),
        ]));
        let req = build_request_with_history(
            &history,
            Some(2),
            None,
            SamplingParams::default(),
            Message::user("u3".to_string()),
        );
        // 4 historical + 1 new = 5; capped to 2 keeps the last 2.
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.messages[0].content, "a2");
        assert_eq!(req.messages[1].content, "u3");
    }

    #[test]
    fn helper_push_history_with_limit_drops_oldest() {
        let history = Arc::new(StdMutex::new(vec![
            Message::user("u1".to_string()),
            Message::assistant("a1".to_string()),
        ]));
        push_history_with_limit(&history, Some(2), Message::user("u2".to_string()));
        let h = history.lock().unwrap();
        assert_eq!(h.len(), 2);
        assert_eq!(h[0].content, "a1");
        assert_eq!(h[1].content, "u2");
    }

    #[test]
    fn helper_push_history_with_limit_no_cap_grows_unbounded() {
        let history = Arc::new(StdMutex::new(Vec::new()));
        for i in 0..10 {
            push_history_with_limit(&history, None, Message::user(format!("u{i}")));
        }
        assert_eq!(history.lock().unwrap().len(), 10);
    }

    // ---- Structured tool-call history tests -----------------------------

    /// LLM mock: first `generate_stream` emits a tool call + Finished{ToolCall};
    /// every subsequent call emits a final reply + Finished{EndOfStream}.
    /// Captures every received request so tests can assert on what the
    /// continuation saw.
    struct ToolCallingLlm {
        requests: Arc<StdMutex<Vec<GenerationRequest>>>,
        next: Arc<AtomicUsize>,
        tool_call: ToolCall,
        final_text: String,
    }
    impl LlmProvider for ToolCallingLlm {
        fn capabilities(&self) -> crate::inference::llm::Capabilities {
            mock_capabilities("ToolCallingLlm")
        }
        fn generate_stream(
            &mut self,
            request: GenerationRequest,
            tx: mpsc::Sender<LlmEvent>,
            _abort: Arc<AtomicBool>,
        ) -> Result<()> {
            self.requests.lock().unwrap().push(request);
            let n = self.next.fetch_add(1, Ordering::Relaxed);
            let call = self.tool_call.clone();
            let final_text = self.final_text.clone();
            tokio::spawn(async move {
                if n == 0 {
                    tx.send(LlmEvent::Token(TokenFrame::now("checking"))).await.ok();
                    tx.send(LlmEvent::ToolCall(call)).await.ok();
                    tx.send(LlmEvent::Finished {
                        reason: FinishReason::ToolCall,
                    })
                    .await
                    .ok();
                } else {
                    tx.send(LlmEvent::Token(TokenFrame::now(final_text))).await.ok();
                    tx.send(LlmEvent::Finished {
                        reason: FinishReason::EndOfStream,
                    })
                    .await
                    .ok();
                }
            });
            Ok(())
        }
    }

    /// A turn that goes through tool dispatch must commit the full
    /// structured chain to history: user → assistant_with_tool_calls →
    /// tool result → final assistant. The next turn's request must see
    /// all four. This is the regression test for tool-call structure
    /// being dropped from cross-turn history.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tool_call_turn_commits_structured_history() {
        let requests: Arc<StdMutex<Vec<GenerationRequest>>> = Arc::new(StdMutex::new(Vec::new()));
        let llm = ToolCallingLlm {
            requests: requests.clone(),
            next: Arc::new(AtomicUsize::new(0)),
            tool_call: ToolCall {
                call_id: "call_paris".into(),
                name: "get_weather".into(),
                arguments: r#"{"city":"Paris"}"#.into(),
            },
            final_text: "It's 20C in Paris.".into(),
        };
        let stt = SequenceStt {
            transcripts: Arc::new(StdMutex::new(vec!["weather".into(), "thanks".into()])),
            next: Arc::new(AtomicUsize::new(0)),
        };
        let (tx, mut rx) = mpsc::channel::<PipelineEvent>(128);
        let (bus, _bus_rx) = tokio::sync::broadcast::channel::<ToolResultSubmission>(8);
        let pipeline = Pipeline::new(ToggleMockVad { is_speech: false }, stt, llm, tx)
            .with_speculation(false)
            .with_tool_dispatch(bus.clone(), Duration::from_secs(2));
        let history_handle = pipeline.history.clone();
        let (vad_handle, audio_tx, pump) = drive(pipeline);

        // Spawn a tool handler: when an LlmToolCall arrives on the event
        // stream, submit a canned result via the bus. This drives the
        // pipeline's tool-dispatch loop forward.
        let bus_for_handler = bus.clone();
        let handler = tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                if let PipelineEvent::LlmToolCall { call, turn_id, .. } = ev {
                    let _ = bus_for_handler.send(ToolResultSubmission {
                        turn_id,
                        call_id: call.call_id,
                        result: "20C sunny".into(),
                    });
                }
            }
        });

        // Drive turn 1 (the tool-dispatch turn).
        {
            let mut g = vad_handle.lock().await;
            g.is_speech = true;
        }
        audio_tx.send(frame(512)).await.unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        {
            let mut g = vad_handle.lock().await;
            g.is_speech = false;
        }
        audio_tx.send(frame(512)).await.unwrap();

        // Wait for history to grow to 4 (user + assistant_with_calls +
        // tool result + final assistant). Polling rather than relying on
        // a specific event because TurnMetrics fires after the commit
        // but ordering across mpsc + spawned task isn't deterministic.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            if history_handle.lock().unwrap().len() >= 4 {
                break;
            }
            if tokio::time::Instant::now() >= deadline {
                let h = history_handle.lock().unwrap().clone();
                panic!(
                    "history did not reach 4 messages within timeout. Got {}: {:?}",
                    h.len(),
                    h.iter()
                        .map(|m| (m.role, m.content.clone(), m.tool_calls.len()))
                        .collect::<Vec<_>>()
                );
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        let history = history_handle.lock().unwrap().clone();
        assert_eq!(history.len(), 4, "expected 4 messages, got {history:?}");

        // Position 0: user input.
        assert_eq!(history[0].role, crate::inference::llm::Role::User);
        assert_eq!(history[0].content, "weather");

        // Position 1: assistant with the tool call structurally captured.
        assert_eq!(history[1].role, crate::inference::llm::Role::Assistant);
        assert_eq!(history[1].content, "checking");
        assert_eq!(
            history[1].tool_calls.len(),
            1,
            "tool_calls must be preserved on the assistant message"
        );
        assert_eq!(history[1].tool_calls[0].call_id, "call_paris");
        assert_eq!(history[1].tool_calls[0].name, "get_weather");

        // Position 2: tool result with matching call_id.
        assert_eq!(history[2].role, crate::inference::llm::Role::Tool);
        assert_eq!(history[2].content, "20C sunny");
        assert_eq!(history[2].tool_call_id.as_deref(), Some("call_paris"));

        // Position 3: final assistant reply (no tool calls).
        assert_eq!(history[3].role, crate::inference::llm::Role::Assistant);
        assert_eq!(history[3].content, "It's 20C in Paris.");
        assert!(history[3].tool_calls.is_empty());

        // The continuation request (request #2) must include the
        // structured chain so the model knows what tool result it just
        // received. Without this the second LLM call would see only
        // "user said weather, assistant said checking" and would have
        // no idea how to respond — that's the bug we're fixing here.
        let captured = requests.lock().unwrap().clone();
        assert!(captured.len() >= 2, "expected at least 2 LLM calls");
        let cont = &captured[1];
        assert_eq!(
            cont.messages.len(),
            3,
            "continuation must include user + assistant_with_calls + tool_result"
        );
        assert_eq!(cont.messages[0].content, "weather");
        assert_eq!(cont.messages[1].content, "checking");
        assert_eq!(cont.messages[1].tool_calls.len(), 1);
        assert_eq!(cont.messages[2].role, crate::inference::llm::Role::Tool);
        assert_eq!(cont.messages[2].content, "20C sunny");

        drop(audio_tx);
        handler.abort();
        let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;
    }

    /// Default `Pipeline::new` reports zero history before any turn
    /// runs, then increments by 2 after a clean turn (user + assistant).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pipeline_history_len_grows_on_clean_turn() {
        let llm = CapturingLlm {
            requests: Arc::new(StdMutex::new(Vec::new())),
            replies: Arc::new(StdMutex::new(vec!["ok".into()])),
            next: Arc::new(AtomicUsize::new(0)),
        };
        let stt = SequenceStt {
            transcripts: Arc::new(StdMutex::new(vec!["hi".into()])),
            next: Arc::new(AtomicUsize::new(0)),
        };
        let (tx, mut rx) = mpsc::channel::<PipelineEvent>(64);
        let pipeline = Pipeline::new(ToggleMockVad { is_speech: false }, stt, llm, tx)
            .with_speculation(false);
        // Capture the history Arc BEFORE moving the pipeline into the
        // background task — Pipeline doesn't expose history after
        // run_loop consumes it.
        let history_handle = pipeline.history.clone();
        assert_eq!(history_handle.lock().unwrap().len(), 0);

        let (vad_handle, audio_tx, pump) = drive(pipeline);
        drive_one_turn(&vad_handle, &audio_tx, &mut rx).await;

        // Give the spawned LLM task a moment to commit assistant text.
        tokio::time::sleep(Duration::from_millis(50)).await;
        let len = history_handle.lock().unwrap().len();
        assert_eq!(
            len, 2,
            "one clean turn should record one user + one assistant message (got {len})"
        );

        drop(audio_tx);
        let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;
    }

    // ---- Conversation lifecycle tests ------------------------------------

    /// LLM that counts how many times `reset_conversation` was called.
    /// Used by the lifecycle tests to assert End actually propagates to
    /// the backend's KV-clear hook.
    struct ResetCountingLlm {
        reset_count: Arc<AtomicUsize>,
        inner_reply: String,
    }
    impl LlmProvider for ResetCountingLlm {
        fn capabilities(&self) -> crate::inference::llm::Capabilities {
            mock_capabilities("ResetCountingLlm")
        }
        fn generate_stream(
            &mut self,
            _request: GenerationRequest,
            tx: mpsc::Sender<LlmEvent>,
            _abort: Arc<AtomicBool>,
        ) -> Result<()> {
            let reply = self.inner_reply.clone();
            tokio::spawn(async move {
                tx.send(LlmEvent::Token(TokenFrame::now(reply))).await.ok();
                tx.send(LlmEvent::Finished {
                    reason: FinishReason::EndOfStream,
                })
                .await
                .ok();
            });
            Ok(())
        }
        fn reset_conversation(&mut self) {
            self.reset_count.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// When the pipeline is wired with a control channel AND
    /// `start_active: false`, audio frames must be drained but not
    /// processed — VAD never runs, STT worker never gets a PushAudio.
    /// This is the safety check for the "mic light off until start"
    /// behaviour that `EngineBuilder::with_manual_start` promises.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pipeline_with_manual_start_drops_audio_until_start() {
        let vad_count = Arc::new(AtomicUsize::new(0));
        let inner_vad = ToggleMockVad { is_speech: true };
        let vad = CountingVad {
            inner: inner_vad,
            count: vad_count.clone(),
        };
        let (conv_tx, conv_rx) = mpsc::channel::<ConversationCommand>(4);
        let (tx, mut rx) = mpsc::channel::<PipelineEvent>(64);
        let pipeline = Pipeline::new(vad, MockStt, MockLlm, tx)
            .with_speculation(false)
            .with_conversation_control(conv_rx, false);
        let (audio_tx, audio_rx) = mpsc::channel::<AudioFrame>(64);
        let pump = tokio::spawn(async move { pipeline.run_loop(audio_rx).await.ok() });

        // Push 20 frames while "inactive". VAD must never see them.
        for _ in 0..20 {
            audio_tx.send(frame(512)).await.unwrap();
        }
        // Drain pipeline events — there shouldn't be any voice-side
        // events, just confirmation that nothing's happening.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let events = drain(&mut rx, Duration::from_millis(50)).await;
        assert!(
            events.is_empty(),
            "expected no pipeline events while inactive, got {events:?}"
        );
        assert_eq!(
            vad_count.load(Ordering::Relaxed),
            0,
            "VAD must not run when conversation is inactive"
        );

        // Now start. Further frames should drive VAD.
        conv_tx.send(ConversationCommand::Start).await.unwrap();
        for _ in 0..5 {
            audio_tx.send(frame(512)).await.unwrap();
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            vad_count.load(Ordering::Relaxed) > 0,
            "VAD must run after Start command"
        );

        drop(audio_tx);
        drop(conv_tx);
        let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;
    }

    /// `ConversationCommand::End` must clear pipeline history, call
    /// `LlmProvider::reset_conversation()` on the backend, and mark the
    /// pipeline inactive so subsequent audio drops again.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pipeline_end_clears_history_and_calls_reset() {
        let reset_count = Arc::new(AtomicUsize::new(0));
        let llm = ResetCountingLlm {
            reset_count: reset_count.clone(),
            inner_reply: "ack".into(),
        };
        let stt = SequenceStt {
            transcripts: Arc::new(StdMutex::new(vec!["hi".into()])),
            next: Arc::new(AtomicUsize::new(0)),
        };
        let (conv_tx, conv_rx) = mpsc::channel::<ConversationCommand>(4);
        let (tx, mut rx) = mpsc::channel::<PipelineEvent>(64);
        let pipeline = Pipeline::new(ToggleMockVad { is_speech: false }, stt, llm, tx)
            .with_speculation(false)
            .with_conversation_control(conv_rx, true);
        let history_handle = pipeline.history.clone();
        let (vad_handle, audio_tx, pump) = drive(pipeline);

        drive_one_turn(&vad_handle, &audio_tx, &mut rx).await;
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(history_handle.lock().unwrap().len(), 2, "one turn → 2 msgs");
        assert_eq!(
            reset_count.load(Ordering::Relaxed),
            0,
            "reset must not have fired yet"
        );

        conv_tx.send(ConversationCommand::End).await.unwrap();
        // Give the command a moment to propagate through the select loop.
        tokio::time::sleep(Duration::from_millis(50)).await;

        assert_eq!(
            history_handle.lock().unwrap().len(),
            0,
            "End must clear pipeline history"
        );
        assert_eq!(
            reset_count.load(Ordering::Relaxed),
            1,
            "End must call LlmProvider::reset_conversation exactly once"
        );

        drop(audio_tx);
        drop(conv_tx);
        let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;
    }

    /// A full End → Start cycle must leave the pipeline running with
    /// empty history, ready for a new conversation.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pipeline_end_then_start_starts_fresh() {
        let reset_count = Arc::new(AtomicUsize::new(0));
        let llm = ResetCountingLlm {
            reset_count: reset_count.clone(),
            inner_reply: "ack".into(),
        };
        let stt = SequenceStt {
            transcripts: Arc::new(StdMutex::new(vec![
                "first".into(),
                "second-conversation".into(),
            ])),
            next: Arc::new(AtomicUsize::new(0)),
        };
        let (conv_tx, conv_rx) = mpsc::channel::<ConversationCommand>(4);
        let (tx, mut rx) = mpsc::channel::<PipelineEvent>(64);
        let pipeline = Pipeline::new(ToggleMockVad { is_speech: false }, stt, llm, tx)
            .with_speculation(false)
            .with_conversation_control(conv_rx, true);
        let history_handle = pipeline.history.clone();
        let (vad_handle, audio_tx, pump) = drive(pipeline);

        // Conversation 1.
        drive_one_turn(&vad_handle, &audio_tx, &mut rx).await;
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(history_handle.lock().unwrap().len(), 2);

        // End conversation 1.
        conv_tx.send(ConversationCommand::End).await.unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(history_handle.lock().unwrap().len(), 0);

        // Start conversation 2.
        conv_tx.send(ConversationCommand::Start).await.unwrap();
        tokio::time::sleep(Duration::from_millis(30)).await;
        drive_one_turn(&vad_handle, &audio_tx, &mut rx).await;
        tokio::time::sleep(Duration::from_millis(30)).await;

        // Conversation 2 starts from scratch — only its own 2 messages.
        assert_eq!(
            history_handle.lock().unwrap().len(),
            2,
            "conversation 2 must not carry conversation 1's history"
        );
        let h = history_handle.lock().unwrap().clone();
        assert_eq!(
            h[0].content, "second-conversation",
            "user message should be conversation 2's input, not conversation 1's"
        );

        drop(audio_tx);
        drop(conv_tx);
        let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;
    }
}
