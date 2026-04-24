//! Engine facade — declarative assembly of pipeline + I/O + TTS.
//!
//! The four inference stages (VAD / STT / LLM / TTS) are generic
//! parameters. Audio I/O — the capture source and playback sink — flows
//! through `Box<dyn AudioSource>` and `Arc<dyn AudioSink>`, so the same
//! engine drives a CPAL mic/speakers pair today, a Twilio `ConversationRelay`
//! pair tomorrow, and a pair of test harness stubs in CI. The convenience
//! `cpal_defaults()` wires up the CPAL pair and handles the keep-alive
//! dance for the playback stream.

use crate::audio::vad::VadProvider;
use crate::audio::{
    AudioDriverConfig, AudioSink, AudioSource, BargeInController, CpalAudioSource,
    CpalPlaybackSink, Flushable, PlaybackConfig, Resampler, ResamplingAudioSource,
};
use crate::media::AudioFrame;
use crate::event::EngineEvent;
use crate::inference::llm::{LlmProvider, ToolCall};
use crate::inference::stt::SttProvider;
use crate::inference::tts::TtsProvider;
use crate::pipeline::{
    ConversationCommand, ConversationCommandSender, Pipeline, PipelineEvent, ToolResultBus,
    ToolResultSubmission, TurnMetrics,
};
use anyhow::{anyhow, Result};
use std::any::Any;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{broadcast, mpsc};
use tokio::task::JoinHandle;

/// Capacity of the event broadcast channel. Subscribers that fall
/// further behind than this drop intermediate events with `Lagged` —
/// fine for high-rate signals (`SpeechProbability`) where only the
/// latest value matters; consumers that need every event should keep
/// up or use a dedicated mpsc bridge.
const EVENT_BROADCAST_CAPACITY: usize = 256;

/// Capacity of the tool-result broadcast channel. Tool results are
/// small and rare per turn; 64 is plenty to absorb bursts.
const TOOL_RESULT_BROADCAST_CAPACITY: usize = 64;

/// How long the LLM forwarder waits for tool-call results before
/// giving up and emitting `FinishReason::Error("tool call timed out")`.
/// Configurable via `EngineBuilder::with_tool_timeout`.
const DEFAULT_TOOL_TIMEOUT: Duration = Duration::from_secs(30);

/// Handle handed to consumers (handler hooks, broadcast subscribers,
/// SDK adapters) so they can submit tool-call results back to the
/// engine. Cheaply cloneable; submit from any thread / task.
#[derive(Clone)]
pub struct AgentContext {
    bus: ToolResultBus,
}

impl AgentContext {
    /// Submit a tool-call result. `turn_id` and `call_id` come from the
    /// `EngineEvent::LlmToolCall` (or `AgentHandler::on_tool_call`'s
    /// `ToolCall` argument) the engine emitted.
    pub fn submit_tool_result(
        &self,
        turn_id: u64,
        call_id: impl Into<String>,
        result: impl Into<String>,
    ) -> Result<()> {
        let submission = ToolResultSubmission {
            turn_id,
            call_id: call_id.into(),
            result: result.into(),
        };
        // `send` only errors if there are zero subscribers — meaning
        // no LLM forwarder is currently waiting for this result. That
        // happens when the user barges in mid-tool-call: discard the
        // result, the engine doesn't want it any more.
        let _ = self.bus.send(submission);
        Ok(())
    }
}

/// Observational hooks fired as the pipeline processes a conversation.
pub trait AgentHandler: Send + 'static {
    fn on_speech_started(&mut self) {}
    fn on_speech_ended(&mut self) {}
    fn on_partial_transcript(&mut self, _text: &str) {}
    fn on_final_transcript(&mut self, _text: &str) {}
    fn on_token(&mut self, _text: &str) {}
    fn on_sentence(&mut self, _text: &str) {}
    /// LLM is requesting a tool be invoked. Handlers call
    /// `ctx.submit_tool_result(turn_id, &call.call_id, result)` once
    /// the result is ready (synchronously or from a spawned task —
    /// `AgentContext` is `Clone + Send`).
    fn on_tool_call(&mut self, _turn_id: u64, _call: &ToolCall, _ctx: &AgentContext) {}
    fn on_turn_metrics(&mut self, _metrics: &TurnMetrics) {}
}

pub struct NoOpHandler;
impl AgentHandler for NoOpHandler {}

/// Declarative builder for a voice engine.
pub struct EngineBuilder<V, S, L, T>
where
    V: VadProvider + Send + 'static,
    S: SttProvider + Send + 'static,
    L: LlmProvider + Send + 'static,
    T: TtsProvider + Send + 'static,
{
    vad: V,
    stt: S,
    llm: L,
    tts: T,
    source: Option<Box<dyn AudioSource>>,
    sink: Option<Arc<dyn AudioSink>>,
    /// Objects whose lifetime must extend for as long as the engine
    /// runs — most commonly a CPAL `CpalPlaybackSink` whose handle is
    /// used as the actual `AudioSink` while the parent struct owns the
    /// `cpal::Stream`. These drop when `RunningEngine` drops.
    keep_alive: Vec<Box<dyn Any>>,
    tool_timeout: Duration,
    /// Sample rate the pipeline (VAD, STT) expects to receive. Defaults
    /// to 16 kHz — the Silero / Whisper sweet spot. When set and the
    /// configured `AudioSource` reports a different native rate, the
    /// source is auto-wrapped in a [`ResamplingAudioSource`]. A value of
    /// `None` leaves the source untouched (caller guarantees the rates
    /// match — e.g. a test harness injecting 16 kHz directly).
    target_capture_rate: Option<u32>,
    /// System prompt prepended to every LLM request the pipeline runs.
    /// Forwarded to `Pipeline::with_system_prompt`.
    system_prompt: Option<String>,
    /// Cap on how many history messages the pipeline keeps for the LLM.
    /// Forwarded to `Pipeline::with_history_limit`.
    history_limit: Option<usize>,
    /// If true, the pipeline starts in the "inactive" state and audio
    /// is drained but not processed until a `ConversationCommand::Start`
    /// arrives (via `RunningEngine::start_conversation`). Default false
    /// preserves the auto-start behaviour every existing test / example
    /// relies on.
    manual_start: bool,
}

impl<V, S, L, T> EngineBuilder<V, S, L, T>
where
    V: VadProvider + Send + 'static,
    S: SttProvider + Send + 'static,
    L: LlmProvider + Send + 'static,
    T: TtsProvider + Send + 'static,
{
    pub fn new(vad: V, stt: S, llm: L, tts: T) -> Self {
        Self {
            vad,
            stt,
            llm,
            tts,
            source: None,
            sink: None,
            keep_alive: Vec::new(),
            tool_timeout: DEFAULT_TOOL_TIMEOUT,
            target_capture_rate: Some(16_000),
            system_prompt: None,
            history_limit: None,
            manual_start: false,
        }
    }

    /// Defer conversation start until `RunningEngine::start_conversation`
    /// is called. Without this, the pipeline runs VAD / STT / LLM / TTS
    /// as soon as audio arrives (the historical behaviour). Opt into
    /// manual lifecycle when an app has a "start call / end call" UI
    /// and doesn't want the mic to be "live" the moment `run()` returns.
    pub fn with_manual_start(mut self) -> Self {
        self.manual_start = true;
        self
    }

    /// Set a system prompt the pipeline will prepend to every LLM
    /// request. Without this, Direct mode runs with no system prompt
    /// and no cross-turn history persona — set it for any
    /// conversational use case.
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Cap on rolling history length (user + assistant messages). Oldest
    /// dropped first. `None` (default) is unbounded — caller must keep
    /// the conversation inside the LLM's context window.
    pub fn with_history_limit(mut self, n: usize) -> Self {
        self.history_limit = Some(n);
        self
    }

    /// Set the sample rate at which the pipeline should receive audio.
    /// Defaults to 16 kHz (VAD/STT native rate). If the installed
    /// [`AudioSource`] reports a different rate, the source is
    /// auto-wrapped in a [`ResamplingAudioSource`] at `run()` time.
    pub fn with_target_capture_rate(mut self, rate: u32) -> Self {
        self.target_capture_rate = Some(rate);
        self
    }

    /// Disable the capture-side resampler. The pipeline receives
    /// frames at whatever rate the [`AudioSource`] emits. Useful for
    /// tests that deliberately want to see the source's native frames,
    /// or for callers whose source already emits at the rate VAD/STT
    /// want.
    pub fn without_capture_resampling(mut self) -> Self {
        self.target_capture_rate = None;
        self
    }

    /// How long the LLM forwarder waits for tool-call results before
    /// emitting `Finished { reason: Error("tool call timed out") }`.
    pub fn with_tool_timeout(mut self, timeout: Duration) -> Self {
        self.tool_timeout = timeout;
        self
    }

    /// Install a custom audio source (Twilio WebSocket, WAV replay,
    /// generator, …). Overwrites any previously configured source.
    pub fn with_source<A: AudioSource>(mut self, source: A) -> Self {
        self.source = Some(Box::new(source));
        self
    }

    /// Install a custom audio sink. Overwrites any previously
    /// configured sink.
    pub fn with_sink(mut self, sink: Arc<dyn AudioSink>) -> Self {
        self.sink = Some(sink);
        self
    }

    /// Attach an arbitrary value to the engine's lifetime. Useful when
    /// the actual sink/source is a handle whose parent owns an
    /// OS-resource that must stay alive (e.g. `CpalPlaybackSink` owns
    /// the `cpal::Stream`; its `handle()` is the `AudioSink`).
    pub fn keep_alive<K: 'static>(mut self, value: K) -> Self {
        self.keep_alive.push(Box::new(value));
        self
    }

    /// Convenience: wire in a CPAL mic source and CPAL speaker sink,
    /// using device defaults. Stashes the playback sink in the builder's
    /// keep-alive list so the stream survives for the engine's lifetime.
    pub fn cpal_defaults(self) -> Result<Self> {
        self.cpal(AudioDriverConfig::default(), PlaybackConfig::default())
    }

    pub fn cpal(mut self, capture: AudioDriverConfig, playback: PlaybackConfig) -> Result<Self> {
        let source = CpalAudioSource::new(capture)?;
        let sink = CpalPlaybackSink::new(playback)?;
        let handle = sink.handle();
        self.source = Some(Box::new(source));
        self.sink = Some(Arc::new(handle));
        self.keep_alive.push(Box::new(sink));
        Ok(self)
    }

    /// Same as [`cpal`] but lets the caller pick a specific input
    /// device by a case-insensitive name substring (output still uses
    /// default). Primary use case: working around Windows picking a
    /// DSP-enabled "Communications" endpoint that nukes the mic
    /// during simultaneous TTS playback. When `None`, behaves like
    /// [`cpal`].
    pub fn cpal_with_input(
        mut self,
        capture: AudioDriverConfig,
        playback: PlaybackConfig,
        input_device_name: Option<&str>,
    ) -> Result<Self> {
        let source = CpalAudioSource::new_with_name(capture, input_device_name)?;
        let sink = CpalPlaybackSink::new(playback)?;
        let handle = sink.handle();
        self.source = Some(Box::new(source));
        self.sink = Some(Arc::new(handle));
        self.keep_alive.push(Box::new(sink));
        Ok(self)
    }

    /// Build and start the engine.
    pub fn run<H: AgentHandler>(self, handler: H) -> Result<RunningEngine> {
        let raw_source = self.source.ok_or_else(|| {
            anyhow!(
                "EngineBuilder requires an audio source — call cpal_defaults() or with_source()"
            )
        })?;
        let sink = self.sink.ok_or_else(|| {
            anyhow!("EngineBuilder requires an audio sink — call cpal_defaults() or with_sink()")
        })?;

        // Auto-wrap the source in a ResamplingAudioSource when the
        // configured target rate differs from the native rate. This
        // keeps downstream stages (VAD/STT) ignorant of the device's
        // quirks — the common case (48 kHz laptop mic → 16 kHz
        // Whisper) just works.
        let mut source: Box<dyn AudioSource> = match self.target_capture_rate {
            Some(target) if raw_source.sample_rate() != target => {
                log::info!(
                    "engine: wrapping audio source {} Hz -> {} Hz (ResamplingAudioSource)",
                    raw_source.sample_rate(),
                    target,
                );
                Box::new(ResamplingAudioSource::new(BoxedSource(raw_source), target))
            }
            _ => raw_source,
        };

        log::info!(
            "engine: capture {} Hz | playback {} Hz × {} ch",
            source.sample_rate(),
            sink.sample_rate(),
            sink.channels(),
        );

        let (event_tx, event_rx) = mpsc::channel::<PipelineEvent>(128);
        let (broadcast_tx, _) = broadcast::channel::<EngineEvent>(EVENT_BROADCAST_CAPACITY);
        let (tool_result_bus, _) =
            broadcast::channel::<ToolResultSubmission>(TOOL_RESULT_BROADCAST_CAPACITY);
        // Conversation control channel: small because commands are
        // user-driven (a button click, an API call), not event-loop
        // traffic. 8 is generous — if more than 8 are queued the user
        // mashed the button and we're fine to coalesce.
        let (conv_tx, conv_rx) = mpsc::channel::<ConversationCommand>(8);
        let mut pipeline = Pipeline::new(self.vad, self.stt, self.llm, event_tx)
            .with_tool_dispatch(tool_result_bus.clone(), self.tool_timeout)
            .with_conversation_control(conv_rx, !self.manual_start);
        if let Some(prompt) = self.system_prompt {
            pipeline = pipeline.with_system_prompt(prompt);
        }
        if let Some(limit) = self.history_limit {
            pipeline = pipeline.with_history_limit(limit);
        }
        let barge = pipeline.barge_in();
        // AudioSink: Flushable, so the same Arc satisfies both contracts.
        barge.register_flushable(Arc::clone(&sink) as Arc<dyn Flushable>);

        // Lifecycle: announce the engine is up. We send before the
        // tasks start so a subscriber attached *after* run() returns
        // still observes the right state via the subsequent events.
        let _ = broadcast_tx.send(EngineEvent::EngineStarted { at: Instant::now() });

        // --- TTS worker task -----------------------------------------
        // Synthesis runs on its own task so a slow backend (Piper can
        // take 50-200 ms per sentence) never back-pressures LLM token
        // handling or starves the pipeline loop. The worker checks the
        // barge-in generation before and after each synthesis so stale
        // sentences are dropped cleanly. Progress events
        // (TtsSynthesisStarted / TtsChunkReady / TtsSentenceCompleted)
        // go onto the broadcast so the frontend can sync the orb's
        // "Speaking" animation with actual playback activity.
        let (synth_tx, mut synth_rx) = mpsc::channel::<SynthRequest>(32);
        let synth_sink = Arc::clone(&sink);
        let synth_barge = barge.clone();
        let synth_broadcast = broadcast_tx.clone();
        let mut tts = self.tts;
        let tts_task = tokio::spawn(async move {
            while let Some(req) = synth_rx.recv().await {
                // Drop work queued before a barge-in.
                if synth_barge.generation() != req.turn_id {
                    continue;
                }

                let _ = synth_broadcast.send(EngineEvent::TtsSynthesisStarted {
                    turn_id: req.turn_id,
                    sentence: req.text.clone(),
                    at: Instant::now(),
                });

                let barge_for_emit = synth_barge.clone();
                let sink_for_emit = Arc::clone(&synth_sink);
                let broadcast_for_emit = synth_broadcast.clone();
                let turn_id = req.turn_id;

                // Hand the synthesis off to the blocking-thread pool.
                // ORT/Kokoro is CPU-bound synchronous work that can run
                // for 5-14 s on a long sentence; running it inline on
                // an async worker pinned that worker, and on machines
                // with few async workers it competed with the audio
                // loop — observed as multi-second heartbeat gaps and
                // dead barge-in mid-response. spawn_blocking moves it
                // onto tokio's blocking pool (default 512 threads,
                // grows on demand), which is exactly what voixful does
                // with its dedicated `tts-worker` OS thread.
                //
                // We move `tts` in and recover it from the join so the
                // next iteration can reuse the same engine (no model
                // reload). Most TTS backends (Piper especially)
                // synthesize at their own native rate (22050 Hz for
                // many voices, 24000 for some). The playback sink is
                // typically 48000 Hz (cpal default). The stateful
                // resampler is built lazily on the first frame so
                // filter delay carries across frames inside a single
                // utterance (no clicks at chunk boundaries).
                let sink_rate = sink_for_emit.sample_rate();
                let req_text = req.text;
                let join = tokio::task::spawn_blocking(move || {
                    let mut chunks_emitted = 0usize;
                    let mut resampler: Option<(u32, Resampler)> = None;
                    let synth_result = tts.synthesize_stream(&req_text, &mut |frame| {
                        if barge_for_emit.generation() != turn_id {
                            return false;
                        }

                        let out_frame = if frame.sample_rate == sink_rate {
                            frame
                        } else {
                            let src_rate = frame.sample_rate;
                            let need_rebuild = resampler
                                .as_ref()
                                .map_or(true, |(r, _)| *r != src_rate);
                            if need_rebuild {
                                match Resampler::new(src_rate, sink_rate) {
                                    Ok(r) => resampler = Some((src_rate, r)),
                                    Err(e) => {
                                        log::warn!(
                                            "tts resampler init failed ({src_rate}→{sink_rate}): {e}"
                                        );
                                        return false;
                                    }
                                }
                            }
                            let (_, rs) = resampler.as_mut().unwrap();
                            let samples = rs.process(&frame.samples);
                            if samples.is_empty() {
                                return true;
                            }
                            AudioFrame::new_mono(samples, sink_rate)
                        };

                        let pushed_samples = out_frame.samples.len();
                        let pushed_duration_ms = out_frame.duration().as_millis() as u32;
                        if let Err(e) = sink_for_emit.push_frame(&out_frame) {
                            log::warn!("tts frame rejected by sink: {e}");
                            return false;
                        }
                        chunks_emitted += 1;
                        let _ = broadcast_for_emit.send(EngineEvent::TtsChunkReady {
                            turn_id,
                            samples: pushed_samples,
                            duration_ms: pushed_duration_ms,
                            at: Instant::now(),
                        });
                        true
                    });

                    // Flush any remaining samples stuck in the
                    // resampler's filter delay (typically ~33 samples
                    // at the tail — otherwise they're lost at EOS).
                    if let Some((_, mut rs)) = resampler {
                        let tail = rs.flush();
                        if !tail.is_empty() && barge_for_emit.generation() == turn_id {
                            let tail_frame = AudioFrame::new_mono(tail, sink_rate);
                            let _ = sink_for_emit.push_frame(&tail_frame);
                        }
                    }

                    (tts, synth_result, chunks_emitted)
                })
                .await;

                match join {
                    Ok((returned_tts, synth_result, chunks_emitted)) => {
                        tts = returned_tts;
                        match synth_result {
                            Ok(()) if chunks_emitted > 0 => {
                                let _ = synth_broadcast.send(EngineEvent::TtsSentenceCompleted {
                                    turn_id,
                                    at: Instant::now(),
                                });
                            }
                            Ok(()) => {
                                // No chunks emitted — barge-in landed
                                // before the first chunk. Nothing to
                                // "complete".
                            }
                            Err(e) => log::warn!("tts synth failed: {e}"),
                        }
                    }
                    Err(join_err) => {
                        // spawn_blocking panicked or was cancelled. The
                        // moved `tts` is gone — the worker can't
                        // recover, so exit the loop. The next sentence
                        // would just hit the same panic anyway.
                        log::error!("tts spawn_blocking failed: {join_err}");
                        break;
                    }
                }
            }
        });

        // --- Event consumer task ------------------------------------
        // Receives PipelineEvents from the pipeline, fans them out two
        // ways: (a) broadcast to all subscribers as EngineEvent, and
        // (b) dispatch to the in-process AgentHandler. The TTS sentence
        // path additionally forwards a SynthRequest to the worker.
        let mut handler = handler;
        let agent_ctx = AgentContext {
            bus: tool_result_bus.clone(),
        };
        let event_broadcast = broadcast_tx.clone();
        let event_task = tokio::spawn(async move {
            let mut rx = event_rx;
            while let Some(ev) = rx.recv().await {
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
                    match synth_tx.try_send(SynthRequest {
                        text: text.clone(),
                        turn_id,
                    }) {
                        Ok(()) => {}
                        Err(TrySendError::Full(req)) => {
                            log::warn!(
                                "synth_rx full; dropping LlmSentence for turn {} ({} chars)",
                                req.turn_id,
                                req.text.len()
                            );
                        }
                        Err(TrySendError::Closed(_)) => break,
                    }
                }

                // Handler dispatch. Runs against the live PipelineEvent
                // before it's converted, so handler hooks see the same
                // shape they always did. Probability stream isn't
                // surfaced through AgentHandler — frontends that want
                // it should subscribe to the broadcast.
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
                    PipelineEvent::LlmToolCall { call, turn_id, .. } => {
                        handler.on_tool_call(*turn_id, call, &agent_ctx);
                    }
                    PipelineEvent::LlmFinished { .. } => {}
                    PipelineEvent::TurnMetrics(m) => handler.on_turn_metrics(m),
                }

                // Broadcast — `send` errors only when there are zero
                // subscribers, which is fine; events without listeners
                // are silently dropped.
                let _ = event_broadcast.send(EngineEvent::from(ev));
            }
        });

        // Hand the pipeline its own channel end; the source pushes into it.
        let (audio_tx, audio_rx) = mpsc::channel(64);
        source.start(audio_tx)?;

        let pipeline_task: JoinHandle<Result<()>> = tokio::spawn(pipeline.run_loop(audio_rx));

        Ok(RunningEngine::from_core(RunningEngineCore {
            source,
            sink,
            keep_alive: self.keep_alive,
            pipeline_task,
            event_task,
            tts_task,
            barge,
            event_broadcast: broadcast_tx,
            tool_result_bus: Some(tool_result_bus),
            conv_cmd_tx: Some(conv_tx),
        }))
    }
}

/// Work item handed from the event consumer to the TTS worker.
struct SynthRequest {
    text: String,
    turn_id: u64,
}

/// Adapter: make `Box<dyn AudioSource>` itself satisfy `AudioSource` so
/// it can be used as the `S` parameter of `ResamplingAudioSource<S>`.
/// `ResamplingAudioSource` takes its inner source by generic to
/// preserve zero-overhead passthrough in the no-wrap case, so we need
/// a concrete type here. Trivially forwards every method to the box.
struct BoxedSource(Box<dyn AudioSource>);

impl AudioSource for BoxedSource {
    fn start(&mut self, tx: mpsc::Sender<crate::media::AudioFrame>) -> Result<()> {
        self.0.start(tx)
    }
    fn stop(&mut self) -> Result<()> {
        self.0.stop()
    }
    fn is_capturing(&self) -> bool {
        self.0.is_capturing()
    }
    fn sample_rate(&self) -> u32 {
        self.0.sample_rate()
    }
}

/// Internal state of a running engine. Produced by both
/// `EngineBuilder` (Direct mode) and `BrainEngineBuilder` (Agent
/// mode); `RunningEngine` wraps it with a stable public API.
///
/// Brain mode has no tool-result bus (tool dispatch is a Direct-mode
/// concern). Leave `tool_result_bus` as `None` there.
pub struct RunningEngineCore {
    pub source: Box<dyn AudioSource>,
    pub sink: Arc<dyn AudioSink>,
    pub keep_alive: Vec<Box<dyn Any>>,
    pub pipeline_task: JoinHandle<Result<()>>,
    pub event_task: JoinHandle<()>,
    pub tts_task: JoinHandle<()>,
    pub barge: BargeInController,
    pub event_broadcast: broadcast::Sender<EngineEvent>,
    pub tool_result_bus: Option<ToolResultBus>,
    /// Sender for conversation start/end commands. `None` on Agent-mode
    /// builders that don't wire the control channel (only Direct mode
    /// has been plumbed for now). Clone before calling — every
    /// start_conversation / end_conversation hits this.
    pub conv_cmd_tx: Option<ConversationCommandSender>,
}

/// Handle to a live engine.
pub struct RunningEngine {
    core: RunningEngineCore,
}

impl RunningEngine {
    pub fn from_core(core: RunningEngineCore) -> Self {
        Self { core }
    }

    /// Shared barge-in controller — register extra `Flushable`s or
    /// trigger a manual barge-in from code.
    pub fn barge_in(&self) -> BargeInController {
        self.core.barge.clone()
    }

    /// Hand out an `AgentContext` for non-handler consumers that need
    /// to submit tool-call results. Returns `None` in Agent mode
    /// because tool dispatch only exists in Direct mode — Agent-mode
    /// brains handle their own tools inline.
    pub fn context(&self) -> Option<AgentContext> {
        self.core
            .tool_result_bus
            .as_ref()
            .map(|bus| AgentContext { bus: bus.clone() })
    }

    /// Subscribe to the engine's event stream. Multiple subscribers
    /// are supported (Tauri bridge, logger, metrics exporter, your own
    /// handler). A subscriber that lags behind by more than
    /// `EVENT_BROADCAST_CAPACITY` events will see `RecvError::Lagged`.
    pub fn subscribe(&self) -> broadcast::Receiver<EngineEvent> {
        self.core.event_broadcast.subscribe()
    }

    /// Mark the conversation as active. After this returns, audio
    /// frames begin driving VAD → STT → LLM → TTS. Idempotent — calling
    /// while already active is a no-op. Returns an error only if the
    /// pipeline task has already terminated (you'd see that from a
    /// prior `shutdown()` or a crashed worker).
    pub async fn start_conversation(&self) -> Result<()> {
        if let Some(tx) = self.core.conv_cmd_tx.as_ref() {
            tx.send(ConversationCommand::Start)
                .await
                .map_err(|_| anyhow!("pipeline is no longer running"))?;
        }
        Ok(())
    }

    /// End the current conversation. Triggers barge-in to abort any
    /// in-flight turn, clears the rolling history, and calls
    /// `LlmProvider::reset_conversation()` on the backend so its KV
    /// cache is dropped. After this returns, audio is still captured
    /// (the mic stream stays live) but no pipeline work happens until
    /// `start_conversation()` is called again.
    ///
    /// Use this on a "end call" button, before switching to a different
    /// system prompt, or any time the semantic conversation context
    /// should be wiped.
    pub async fn end_conversation(&self) -> Result<()> {
        if let Some(tx) = self.core.conv_cmd_tx.as_ref() {
            tx.send(ConversationCommand::End)
                .await
                .map_err(|_| anyhow!("pipeline is no longer running"))?;
        }
        Ok(())
    }

    /// Await the pipeline task until the audio channel closes.
    pub async fn wait(self) -> Result<()> {
        let pipeline_result = self.core.pipeline_task.await;
        let _ = self
            .core
            .event_broadcast
            .send(EngineEvent::EngineStopped { at: Instant::now() });
        self.core.event_task.abort();
        self.core.tts_task.abort();
        pipeline_result.map_err(anyhow::Error::from)?
    }

    /// Stop capture and abort background tasks. Returns immediately.
    pub fn shutdown(mut self) -> Result<()> {
        self.core.source.stop()?;
        let _ = self
            .core
            .event_broadcast
            .send(EngineEvent::EngineStopped { at: Instant::now() });
        self.core.pipeline_task.abort();
        self.core.event_task.abort();
        self.core.tts_task.abort();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::test_support::{CapturingSink, ChannelSource};
    use crate::audio::vad::{VadDecision, VadProvider, VadState};
    use crate::inference::llm::{LlmEvent, LlmProvider};
    use crate::inference::stt::{SttProvider, Transcript};
    use crate::inference::tts::{ChunkedSineTts, SineToneTts};
    use crate::media::{AudioFrame, TokenFrame};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
    use std::sync::Mutex as StdMutex;
    use std::time::Duration;

    /// VAD that flips between Silence and Speech each call. Lets a
    /// test push two frames and observe a full turn cycle.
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
        fn transcribe(&mut self, is_final: bool) -> Result<Transcript> {
            Ok(Transcript::now("hi.".to_string(), is_final))
        }
    }

    struct CannedLlm;
    impl LlmProvider for CannedLlm {
        fn capabilities(&self) -> crate::inference::llm::Capabilities {
            crate::inference::llm::Capabilities {
                backend: "canned-test",
                model_name: "CannedLlm".into(),
                context_length: 0,
                device: "test".into(),
                supports_tools: false,
            }
        }
        fn generate_stream(
            &mut self,
            _request: crate::inference::llm::GenerationRequest,
            tx: mpsc::Sender<LlmEvent>,
            _abort: Arc<AtomicBool>,
        ) -> Result<()> {
            tokio::spawn(async move {
                tx.send(LlmEvent::Token(TokenFrame::now("Hello")))
                    .await
                    .ok();
                tx.send(LlmEvent::SentenceBoundary(TokenFrame::now("Hello.")))
                    .await
                    .ok();
                tx.send(LlmEvent::Finished {
                    reason: crate::inference::llm::FinishReason::EndOfStream,
                })
                .await
                .ok();
            });
            Ok(())
        }
    }

    #[derive(Default)]
    struct CountingHandler {
        speech_started: AtomicUsize,
        speech_ended: AtomicUsize,
        finals: StdMutex<Vec<String>>,
        sentences: StdMutex<Vec<String>>,
        ttfts_ms: StdMutex<Vec<u128>>,
    }

    impl CountingHandler {
        fn shared() -> Arc<Self> {
            Arc::new(Self::default())
        }
    }

    struct SharedHandler(Arc<CountingHandler>);
    impl AgentHandler for SharedHandler {
        fn on_speech_started(&mut self) {
            self.0.speech_started.fetch_add(1, AtomicOrdering::Relaxed);
        }
        fn on_speech_ended(&mut self) {
            self.0.speech_ended.fetch_add(1, AtomicOrdering::Relaxed);
        }
        fn on_final_transcript(&mut self, text: &str) {
            self.0.finals.lock().unwrap().push(text.to_string());
        }
        fn on_sentence(&mut self, text: &str) {
            self.0.sentences.lock().unwrap().push(text.to_string());
        }
        fn on_turn_metrics(&mut self, m: &TurnMetrics) {
            if let Some(d) = m.llm_ttft {
                self.0.ttfts_ms.lock().unwrap().push(d.as_millis());
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn engine_runs_headlessly_with_custom_source_and_sink() {
        let (source, feed) = ChannelSource::new(16_000);
        let sink = Arc::new(CapturingSink::new(16_000, 1));
        let observed = CountingHandler::shared();

        let engine = EngineBuilder::new(
            ToggleVad { flip: false },
            CannedStt,
            CannedLlm,
            SineToneTts::new(16_000),
        )
        .with_source(source)
        .with_sink(sink.clone() as Arc<dyn AudioSink>)
        .run(SharedHandler(observed.clone()))
        .expect("engine starts");

        // Two frames: first triggers SpeechStarted (flip → Speech),
        // second triggers SpeechEnded → STT → LLM → TTS → sink.
        let f = AudioFrame::new_mono(vec![0.0; 512], 16_000);
        feed.push(f.clone()).await.unwrap();
        feed.push(f).await.unwrap();

        // Wait briefly for async LLM + TTS to flow through.
        for _ in 0..40 {
            if !sink.frames().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        assert_eq!(observed.speech_started.load(AtomicOrdering::Relaxed), 1);
        assert_eq!(observed.speech_ended.load(AtomicOrdering::Relaxed), 1);
        assert_eq!(
            observed.finals.lock().unwrap().as_slice(),
            &["hi.".to_string()]
        );
        assert_eq!(
            observed.sentences.lock().unwrap().as_slice(),
            &["Hello.".to_string()]
        );

        let frames = sink.frames();
        assert!(!frames.is_empty(), "TTS audio never reached the sink");
        assert!(frames.iter().all(|f| f.sample_rate == 16_000));
        assert!(frames.iter().any(|f| !f.samples.is_empty()));

        engine.shutdown().expect("clean shutdown");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn chunked_tts_produces_multiple_sink_frames_per_sentence() {
        let (source, feed) = ChannelSource::new(16_000);
        let sink = Arc::new(CapturingSink::new(16_000, 1));

        let engine = EngineBuilder::new(
            ToggleVad { flip: false },
            CannedStt,
            CannedLlm,
            ChunkedSineTts::new(16_000, 5, 20), // 5 chunks of 20 ms each
        )
        .with_source(source)
        .with_sink(sink.clone() as Arc<dyn AudioSink>)
        .run(NoOpHandler)
        .expect("engine starts");

        let f = AudioFrame::new_mono(vec![0.0; 512], 16_000);
        feed.push(f.clone()).await.unwrap();
        feed.push(f).await.unwrap();

        for _ in 0..80 {
            if sink.frames().len() >= 5 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        let frames = sink.frames();
        assert!(
            frames.len() >= 5,
            "expected ≥5 streamed chunks, got {}",
            frames.len()
        );
        engine.shutdown().expect("clean shutdown");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn subscribe_delivers_engine_events_to_external_consumer() {
        let (source, feed) = ChannelSource::new(16_000);
        let sink = Arc::new(CapturingSink::new(16_000, 1));

        let engine = EngineBuilder::new(
            ToggleVad { flip: false },
            CannedStt,
            CannedLlm,
            SineToneTts::new(16_000),
        )
        .with_source(source)
        .with_sink(sink.clone() as Arc<dyn AudioSink>)
        .run(NoOpHandler)
        .expect("engine starts");

        // Subscribe BEFORE driving the pipeline so we observe the
        // SpeechStarted/SpeechEnded etc. events.
        let mut events = engine.subscribe();

        let f = AudioFrame::new_mono(vec![0.0; 512], 16_000);
        feed.push(f.clone()).await.unwrap();
        feed.push(f).await.unwrap();

        // Collect events for a short window.
        let deadline = tokio::time::Instant::now() + Duration::from_millis(400);
        let mut saw_speech_started = false;
        let mut saw_speech_ended = false;
        let mut saw_final = false;
        let mut saw_metrics = false;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, events.recv()).await {
                Ok(Ok(EngineEvent::SpeechStarted { .. })) => saw_speech_started = true,
                Ok(Ok(EngineEvent::SpeechEnded { .. })) => saw_speech_ended = true,
                Ok(Ok(EngineEvent::FinalTranscript { .. })) => saw_final = true,
                Ok(Ok(EngineEvent::TurnMetrics(_))) => saw_metrics = true,
                Ok(Ok(_)) => {}
                _ => break,
            }
        }

        assert!(saw_speech_started, "broadcast missed SpeechStarted");
        assert!(saw_speech_ended, "broadcast missed SpeechEnded");
        assert!(saw_final, "broadcast missed FinalTranscript");
        assert!(saw_metrics, "broadcast missed TurnMetrics");

        engine.shutdown().expect("clean shutdown");
    }

    /// Stateful mock: first call emits a `ToolCall` + `Finished{ToolCall}`;
    /// subsequent calls emit normal text + `Finished{EndOfStream}`. Lets
    /// the dispatch round-trip be exercised end-to-end.
    struct ToolThenAnswerLlm {
        call_count: Arc<std::sync::atomic::AtomicUsize>,
    }
    impl LlmProvider for ToolThenAnswerLlm {
        fn capabilities(&self) -> crate::inference::llm::Capabilities {
            crate::inference::llm::Capabilities {
                backend: "tool-then-answer-mock",
                model_name: "ToolThenAnswerLlm".into(),
                context_length: 0,
                device: "test".into(),
                supports_tools: true,
            }
        }
        fn generate_stream(
            &mut self,
            _request: crate::inference::llm::GenerationRequest,
            tx: mpsc::Sender<LlmEvent>,
            _abort: Arc<AtomicBool>,
        ) -> Result<()> {
            let n = self
                .call_count
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            tokio::spawn(async move {
                if n == 0 {
                    // First call: emit a tool call, then pause.
                    tx.send(LlmEvent::ToolCall(crate::inference::llm::ToolCall {
                        call_id: "call_42".into(),
                        name: "get_weather".into(),
                        arguments: r#"{"city":"Toronto"}"#.into(),
                    }))
                    .await
                    .ok();
                    tx.send(LlmEvent::Finished {
                        reason: crate::inference::llm::FinishReason::ToolCall,
                    })
                    .await
                    .ok();
                } else {
                    // Continuation: emit a normal sentence + EOS.
                    tx.send(LlmEvent::Token(crate::media::TokenFrame::now("It's 65°F.")))
                        .await
                        .ok();
                    tx.send(LlmEvent::SentenceBoundary(crate::media::TokenFrame::now(
                        "It's 65°F.",
                    )))
                    .await
                    .ok();
                    tx.send(LlmEvent::Finished {
                        reason: crate::inference::llm::FinishReason::EndOfStream,
                    })
                    .await
                    .ok();
                }
            });
            Ok(())
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tool_call_round_trip_handler_submits_engine_relaunches() {
        use std::sync::Mutex as StdMutex;

        /// Handler that, on each tool call, submits a canned result via
        /// the `AgentContext`. Simulates a real handler doing async work
        /// — `tokio::spawn` so the submission isn't strictly inline.
        struct EchoToolHandler {
            seen: Arc<StdMutex<Vec<(u64, String)>>>,
        }
        impl AgentHandler for EchoToolHandler {
            fn on_tool_call(
                &mut self,
                turn_id: u64,
                call: &crate::inference::llm::ToolCall,
                ctx: &AgentContext,
            ) {
                self.seen
                    .lock()
                    .unwrap()
                    .push((turn_id, call.call_id.clone()));
                let _ = ctx.submit_tool_result(turn_id, &call.call_id, "65°F partly cloudy");
            }
        }

        let seen = Arc::new(StdMutex::new(Vec::new()));
        let handler = EchoToolHandler { seen: seen.clone() };

        let (source, feed) = ChannelSource::new(16_000);
        let sink = Arc::new(CapturingSink::new(16_000, 1));
        let llm = ToolThenAnswerLlm {
            call_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        };

        let engine = EngineBuilder::new(
            ToggleVad { flip: false },
            CannedStt,
            llm,
            SineToneTts::new(16_000),
        )
        .with_source(source)
        .with_sink(sink.clone() as Arc<dyn AudioSink>)
        .with_tool_timeout(Duration::from_secs(2))
        .run(handler)
        .expect("engine starts");

        let mut events = engine.subscribe();

        let f = AudioFrame::new_mono(vec![0.0; 512], 16_000);
        feed.push(f.clone()).await.unwrap();
        feed.push(f).await.unwrap();

        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        let mut saw_tool_call = false;
        let mut saw_continuation_token = false;
        let mut final_reason = None;
        let mut metrics_finish_reason = None;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, events.recv()).await {
                Ok(Ok(EngineEvent::LlmToolCall { call, .. })) => {
                    assert_eq!(call.call_id, "call_42");
                    saw_tool_call = true;
                }
                Ok(Ok(EngineEvent::LlmToken { text, .. })) => {
                    if text.contains("65°F") {
                        saw_continuation_token = true;
                    }
                }
                Ok(Ok(EngineEvent::LlmFinished { reason, .. })) => {
                    final_reason = Some(reason);
                }
                Ok(Ok(EngineEvent::TurnMetrics(m))) => {
                    metrics_finish_reason = m.finish_reason.clone();
                    break;
                }
                Ok(Ok(_)) => {}
                _ => break,
            }
        }

        assert!(saw_tool_call, "LlmToolCall should reach broadcast");
        assert!(
            saw_continuation_token,
            "continuation LlmToken should reach broadcast after dispatch"
        );
        assert!(
            matches!(
                final_reason,
                Some(crate::inference::llm::FinishReason::EndOfStream)
            ),
            "final Finished should be EndOfStream, got {final_reason:?}"
        );
        assert!(
            matches!(
                metrics_finish_reason,
                Some(crate::inference::llm::FinishReason::EndOfStream)
            ),
            "TurnMetrics.finish_reason should be EndOfStream"
        );
        assert_eq!(
            seen.lock().unwrap().len(),
            1,
            "handler should see 1 tool call"
        );

        engine.shutdown().expect("clean shutdown");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tool_dispatch_times_out_when_handler_never_submits() {
        // Handler does nothing — never submits a result. Dispatch
        // should hit the configured timeout and emit Finished{Error}.
        struct SilentHandler;
        impl AgentHandler for SilentHandler {}

        let (source, feed) = ChannelSource::new(16_000);
        let sink = Arc::new(CapturingSink::new(16_000, 1));
        let llm = ToolThenAnswerLlm {
            call_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        };

        let engine = EngineBuilder::new(
            ToggleVad { flip: false },
            CannedStt,
            llm,
            SineToneTts::new(16_000),
        )
        .with_source(source)
        .with_sink(sink.clone() as Arc<dyn AudioSink>)
        .with_tool_timeout(Duration::from_millis(200))
        .run(SilentHandler)
        .expect("engine starts");

        let mut events = engine.subscribe();
        let f = AudioFrame::new_mono(vec![0.0; 512], 16_000);
        feed.push(f.clone()).await.unwrap();
        feed.push(f).await.unwrap();

        let deadline = tokio::time::Instant::now() + Duration::from_millis(800);
        let mut error_finish = None;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, events.recv()).await {
                Ok(Ok(EngineEvent::LlmFinished { reason, .. })) => {
                    if matches!(reason, crate::inference::llm::FinishReason::Error(_)) {
                        error_finish = Some(reason);
                        break;
                    }
                }
                Ok(Ok(_)) => {}
                _ => break,
            }
        }
        assert!(
            matches!(
                error_finish,
                Some(crate::inference::llm::FinishReason::Error(_))
            ),
            "expected Finished{{Error}} on tool timeout, got {error_finish:?}"
        );
        engine.shutdown().expect("clean shutdown");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn speech_probability_events_reach_subscribers() {
        let (source, feed) = ChannelSource::new(16_000);
        let sink = Arc::new(CapturingSink::new(16_000, 1));

        let engine = EngineBuilder::new(
            ToggleVad { flip: false },
            CannedStt,
            CannedLlm,
            SineToneTts::new(16_000),
        )
        .with_source(source)
        .with_sink(sink.clone() as Arc<dyn AudioSink>)
        .run(NoOpHandler)
        .expect("engine starts");

        let mut events = engine.subscribe();
        let f = AudioFrame::new_mono(vec![0.0; 512], 16_000);
        for _ in 0..3 {
            feed.push(f.clone()).await.unwrap();
        }

        let mut probabilities = Vec::new();
        let deadline = tokio::time::Instant::now() + Duration::from_millis(200);
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, events.recv()).await {
                Ok(Ok(EngineEvent::SpeechProbability { value, .. })) => probabilities.push(value),
                Ok(Ok(_)) => {}
                _ => break,
            }
        }
        assert!(
            probabilities.len() >= 3,
            "expected ≥3 SpeechProbability events, got {}",
            probabilities.len()
        );
        for p in &probabilities {
            assert!((0.0..=1.0).contains(p), "probability out of range: {p}");
        }

        engine.shutdown().expect("clean shutdown");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tts_progress_events_fire_with_chunked_backend() {
        let (source, feed) = ChannelSource::new(16_000);
        let sink = Arc::new(CapturingSink::new(16_000, 1));

        let engine = EngineBuilder::new(
            ToggleVad { flip: false },
            CannedStt,
            CannedLlm,
            ChunkedSineTts::new(16_000, 3, 20),
        )
        .with_source(source)
        .with_sink(sink.clone() as Arc<dyn AudioSink>)
        .run(NoOpHandler)
        .expect("engine starts");

        let mut events = engine.subscribe();

        let f = AudioFrame::new_mono(vec![0.0; 512], 16_000);
        feed.push(f.clone()).await.unwrap();
        feed.push(f).await.unwrap();

        let deadline = tokio::time::Instant::now() + Duration::from_millis(500);
        let mut started = 0;
        let mut chunks = 0;
        let mut completed = 0;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, events.recv()).await {
                Ok(Ok(EngineEvent::TtsSynthesisStarted { sentence, .. })) => {
                    assert_eq!(sentence, "Hello.");
                    started += 1;
                }
                Ok(Ok(EngineEvent::TtsChunkReady {
                    samples,
                    duration_ms,
                    ..
                })) => {
                    assert!(samples > 0);
                    assert!(duration_ms > 0);
                    chunks += 1;
                }
                Ok(Ok(EngineEvent::TtsSentenceCompleted { .. })) => {
                    completed += 1;
                }
                Ok(Ok(_)) => {}
                _ => break,
            }
        }
        assert_eq!(started, 1, "expected exactly one TtsSynthesisStarted");
        assert_eq!(completed, 1, "expected exactly one TtsSentenceCompleted");
        assert!(chunks >= 3, "expected ≥3 chunk events, got {chunks}");

        engine.shutdown().expect("clean shutdown");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn multiple_subscribers_each_receive_events_independently() {
        let (source, feed) = ChannelSource::new(16_000);
        let sink = Arc::new(CapturingSink::new(16_000, 1));

        let engine = EngineBuilder::new(
            ToggleVad { flip: false },
            CannedStt,
            CannedLlm,
            SineToneTts::new(16_000),
        )
        .with_source(source)
        .with_sink(sink.clone() as Arc<dyn AudioSink>)
        .run(NoOpHandler)
        .expect("engine starts");

        let mut a = engine.subscribe();
        let mut b = engine.subscribe();

        let f = AudioFrame::new_mono(vec![0.0; 512], 16_000);
        feed.push(f.clone()).await.unwrap();
        feed.push(f).await.unwrap();

        let mut a_count = 0usize;
        let mut b_count = 0usize;
        let deadline = tokio::time::Instant::now() + Duration::from_millis(300);
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            tokio::select! {
                ev = a.recv() => if ev.is_ok() { a_count += 1; },
                ev = b.recv() => if ev.is_ok() { b_count += 1; },
                () = tokio::time::sleep(remaining) => break,
            }
        }
        // Both subscribers should have received the same number of
        // events (they're independent broadcast clones).
        assert!(a_count > 0, "subscriber A got nothing");
        assert!(b_count > 0, "subscriber B got nothing");

        engine.shutdown().expect("clean shutdown");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn barge_in_flushes_capturing_sink_via_audiosink_trait() {
        let (source, _feed) = ChannelSource::new(16_000);
        let sink = Arc::new(CapturingSink::new(16_000, 1));

        let engine = EngineBuilder::new(
            ToggleVad { flip: false },
            CannedStt,
            CannedLlm,
            SineToneTts::new(16_000),
        )
        .with_source(source)
        .with_sink(sink.clone() as Arc<dyn AudioSink>)
        .run(NoOpHandler)
        .expect("engine starts");

        // Pre-load some audio to simulate queued playback.
        sink.push_frame(&AudioFrame::new_mono(vec![0.5; 256], 16_000))
            .unwrap();
        assert!(!sink.frames().is_empty());

        // Trigger barge-in via the controller.
        engine.barge_in().trigger();

        // CapturingSink::flush() clears its buffer.
        assert_eq!(sink.flush_count(), 1, "flush should fire exactly once");
        assert!(sink.frames().is_empty(), "buffer should be cleared");

        engine.shutdown().expect("clean shutdown");
    }

    // ---- Conversation lifecycle -----------------------------------------

    /// With `with_manual_start`, the engine starts paused: audio flows
    /// but no `SpeechStarted` / `FinalTranscript` / `LlmToken` surface
    /// until `start_conversation` is called. End-users can then wire
    /// this to a "Start Call" button without holding the mic "live"
    /// between interactions.
    #[tokio::test(flavor = "current_thread")]
    async fn engine_manual_start_holds_until_start_conversation() {
        let (source, feed) = ChannelSource::new(16_000);
        let sink = Arc::new(CapturingSink::new(16_000, 1));
        let engine = EngineBuilder::new(
            ToggleVad { flip: false },
            CannedStt,
            CannedLlm,
            SineToneTts::new(16_000),
        )
        .with_source(source)
        .with_sink(sink.clone() as Arc<dyn AudioSink>)
        .with_manual_start()
        .run(NoOpHandler)
        .expect("engine starts");

        let mut events = engine.subscribe();

        // Push a handful of frames while inactive. Nothing voice-side
        // should surface on the broadcast.
        for _ in 0..3 {
            feed.push(AudioFrame::new_mono(vec![0.0; 512], 16_000))
                .await
                .unwrap();
        }
        let deadline = tokio::time::Instant::now() + Duration::from_millis(150);
        let mut saw_voice_event = false;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, events.recv()).await {
                Ok(Ok(EngineEvent::SpeechStarted { .. }))
                | Ok(Ok(EngineEvent::FinalTranscript { .. }))
                | Ok(Ok(EngineEvent::LlmToken { .. })) => {
                    saw_voice_event = true;
                    break;
                }
                Ok(Ok(_)) => {}
                _ => break,
            }
        }
        assert!(
            !saw_voice_event,
            "no voice events should surface before start_conversation"
        );

        // Now start. A full turn should run and a TurnMetrics event
        // should fire.
        engine.start_conversation().await.expect("start");
        feed.push(AudioFrame::new_mono(vec![0.0; 512], 16_000))
            .await
            .unwrap();
        feed.push(AudioFrame::new_mono(vec![0.0; 512], 16_000))
            .await
            .unwrap();

        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        let mut saw_metrics = false;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, events.recv()).await {
                Ok(Ok(EngineEvent::TurnMetrics(_))) => {
                    saw_metrics = true;
                    break;
                }
                Ok(Ok(_)) => {}
                _ => break,
            }
        }
        assert!(
            saw_metrics,
            "TurnMetrics should fire after start_conversation + a full turn"
        );

        engine.shutdown().expect("clean shutdown");
    }

    /// `end_conversation` must propagate through the command channel
    /// and call `LlmProvider::reset_conversation` on the backend.
    #[tokio::test(flavor = "current_thread")]
    async fn engine_end_conversation_calls_reset_on_backend() {
        struct ResetTrackingLlm {
            reset_count: Arc<StdMutex<usize>>,
        }
        impl LlmProvider for ResetTrackingLlm {
            fn capabilities(&self) -> crate::inference::llm::Capabilities {
                crate::inference::llm::Capabilities {
                    backend: "reset-tracking-test",
                    model_name: "ResetTrackingLlm".into(),
                    context_length: 0,
                    device: "test".into(),
                    supports_tools: false,
                }
            }
            fn generate_stream(
                &mut self,
                _request: crate::inference::llm::GenerationRequest,
                tx: mpsc::Sender<LlmEvent>,
                _abort: Arc<AtomicBool>,
            ) -> Result<()> {
                tokio::spawn(async move {
                    tx.send(LlmEvent::Token(TokenFrame::now("ok"))).await.ok();
                    tx.send(LlmEvent::Finished {
                        reason: crate::inference::llm::FinishReason::EndOfStream,
                    })
                    .await
                    .ok();
                });
                Ok(())
            }
            fn reset_conversation(&mut self) {
                *self.reset_count.lock().unwrap() += 1;
            }
        }

        let reset_count = Arc::new(StdMutex::new(0usize));
        let (source, _feed) = ChannelSource::new(16_000);
        let sink = Arc::new(CapturingSink::new(16_000, 1));
        let engine = EngineBuilder::new(
            ToggleVad { flip: false },
            CannedStt,
            ResetTrackingLlm {
                reset_count: reset_count.clone(),
            },
            SineToneTts::new(16_000),
        )
        .with_source(source)
        .with_sink(sink.clone() as Arc<dyn AudioSink>)
        .run(NoOpHandler)
        .expect("engine starts");

        assert_eq!(*reset_count.lock().unwrap(), 0);
        engine.end_conversation().await.expect("end");
        // Give the pipeline's select loop a moment to process the cmd.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            *reset_count.lock().unwrap(),
            1,
            "end_conversation must call reset_conversation on the backend"
        );

        engine.shutdown().expect("clean shutdown");
    }
}
