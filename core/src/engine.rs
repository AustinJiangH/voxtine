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
use crate::inference::llm::LlmProvider;
use crate::inference::stt::SttProvider;
use crate::inference::tts::TtsProvider;
use crate::pipeline::{
    ConversationCommand, ConversationCommandSender, Pipeline, PipelineEvent, TurnMetrics,
};
use anyhow::{anyhow, Result};
use std::any::Any;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{broadcast, mpsc};
use tokio::task::JoinHandle;

/// Capacity of the event broadcast channel. Subscribers that fall
/// further behind than this drop intermediate events with `Lagged` —
/// fine for high-rate signals (`SpeechProbability`) where only the
/// latest value matters; consumers that need every event should keep
/// up or use a dedicated mpsc bridge.
const EVENT_BROADCAST_CAPACITY: usize = 256;

/// Observational hooks fired as the pipeline processes a conversation.
/// Tool dispatch is NOT a handler hook — it's handled exclusively by
/// the MCP dispatcher (when the `mcp` feature is on and a registry is
/// configured). See `2026-04-23 MCP Client Architecture.md` for the
/// rationale and the in-process MCP server adapter as the escape hatch
/// for app-internal tools.
pub trait AgentHandler: Send + 'static {
    fn on_speech_started(&mut self) {}
    fn on_speech_ended(&mut self) {}
    fn on_partial_transcript(&mut self, _text: &str) {}
    fn on_final_transcript(&mut self, _text: &str) {}
    fn on_token(&mut self, _text: &str) {}
    fn on_sentence(&mut self, _text: &str) {}
    fn on_turn_metrics(&mut self, _metrics: &TurnMetrics) {}
}

pub struct NoOpHandler;
impl AgentHandler for NoOpHandler {}

/// Guidance appended to the user's system prompt when MCP is wired
/// and at least one tool is exposed. Tells the model that tool results
/// arrive as JSON-shaped text and should be summarised conversationally
/// before they reach TTS — without this, small/medium models read keys
/// and braces aloud literally.
const MCP_TTS_GUIDANCE: &str = "\
You may call tools to fulfil user requests. Tool results arrive as \
text (often JSON). When narrating a tool result back to the user, \
summarise it conversationally — do NOT read JSON keys, braces, or \
field names aloud. The user is listening to spoken audio, not reading \
the transcript. Keep replies short.";

/// Compose the effective system prompt the engine hands to the
/// pipeline. Combines the user-supplied prompt (if any) with the MCP
/// narration guidance (when MCP is wired with at least one tool).
///
/// Returns `None` when neither input contributes — pipeline runs with
/// no system prompt in that case.
fn compose_system_prompt(user_prompt: Option<&str>, mcp_has_tools: bool) -> Option<String> {
    match (user_prompt, mcp_has_tools) {
        (None, false) => None,
        (Some(p), false) => Some(p.to_string()),
        (None, true) => Some(MCP_TTS_GUIDANCE.to_string()),
        (Some(p), true) => Some(format!("{p}\n\n{MCP_TTS_GUIDANCE}")),
    }
}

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
    /// MCP registry the engine will use for tool dispatch. When
    /// `Some`, the pipeline routes every `LlmEvent::ToolCall` through
    /// the registry's dispatcher. `None` (default) = no tool dispatch;
    /// tool calls the LLM emits surface on the event stream without
    /// execution. Feature-gated on `mcp`.
    #[cfg(feature = "mcp")]
    mcp_registry: Option<Arc<crate::mcp::McpServerRegistry>>,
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
    /// Greeting to speak on every `start_conversation` call. Default
    /// disabled. See `crate::audio::voice_ux::greeting` for the config
    /// shape; a future settings UI enumerates the built-in variants
    /// and surfaces a file picker for the audio-file path.
    greeting: crate::audio::GreetingConfig,
    /// Filler-audio config. Default disabled. When enabled with a TTS
    /// phrase source, phrases are pre-rendered at `run()` into
    /// sink-rate frames (blocks the builder for the synthesis time —
    /// a handful of short phrases through a warm TTS provider typically
    /// finishes in a couple of seconds). The filler orchestrator runs
    /// as a sidecar task that subscribes to the engine's event stream.
    filler: crate::audio::FillerConfig,
    /// Thinking-sound config. Default disabled. When enabled, a
    /// looping low-volume sound plays during the gap between user
    /// speech end and first real TTS frame, masking arbitrarily
    /// long synthesis waits. See
    /// [[2026-04-26 Per-Response Streaming Latency]].
    thinking_sound: crate::audio::voice_ux::ThinkingSoundConfig,
    /// Phase V dynamic shift state. When `Some`, the engine spawns
    /// an event-listener task that flips `llm_busy` on
    /// `LlmStartedSampling` / `LlmTurnFinished`, so workloads with
    /// a quiet execution mode (Kokoro TTS) pick the quiet path
    /// during LLM-active windows. `None` = no dynamic behaviour.
    runtime_state: Option<std::sync::Arc<crate::runtime::RuntimeState>>,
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
            #[cfg(feature = "mcp")]
            mcp_registry: None,
            target_capture_rate: Some(16_000),
            system_prompt: None,
            history_limit: None,
            manual_start: false,
            greeting: crate::audio::GreetingConfig::default(),
            filler: crate::audio::FillerConfig::default(),
            thinking_sound: crate::audio::voice_ux::ThinkingSoundConfig::default(),
            runtime_state: None,
        }
    }

    /// Plumb a shared [`RuntimeState`] into the engine. When set,
    /// the engine spawns an event-listener task that flips
    /// `llm_busy` per LLM turn boundary, enabling Phase V dynamic
    /// shift in workloads that read it (Kokoro TTS).
    pub fn with_runtime_state(
        mut self,
        state: std::sync::Arc<crate::runtime::RuntimeState>,
    ) -> Self {
        self.runtime_state = Some(state);
        self
    }

    /// Enable a looping thinking sound that plays during the gap
    /// between `SpeechEnded` and the first real TTS frame. Distinct
    /// from [`Self::with_filler`] — the filler plays one short phrase
    /// then stops, the thinking sound loops continuously until first
    /// audio actually lands. Use this to mask multi-second synthesis
    /// waits on slow-CPU paths. Default
    /// [`crate::audio::voice_ux::ThinkingSoundSource::Disabled`].
    pub fn with_thinking_sound(
        mut self,
        thinking_sound: crate::audio::voice_ux::ThinkingSoundConfig,
    ) -> Self {
        self.thinking_sound = thinking_sound;
        self
    }

    /// Enable filler audio: a short "thinking" sound played during
    /// long silences between user speech end and bot response start.
    /// See [`crate::audio::FillerConfig`]. Default is disabled. When
    /// the config specifies TTS phrases, they're synthesised once at
    /// `run()` through the configured TTS backend and cached —
    /// zero-cost per fire thereafter. Audio-file and custom sources
    /// bypass pre-rendering.
    pub fn with_filler(mut self, filler: crate::audio::FillerConfig) -> Self {
        self.filler = filler;
        self
    }

    /// Set a greeting to play at every `start_conversation` call.
    /// Routes through the same TTS worker + sink as any other
    /// assistant audio, so barge-in cancels it cleanly. See
    /// [`crate::audio::GreetingConfig`] for the shape — text / text
    /// variants / pre-recorded audio file / programmatic custom.
    /// Default is [`crate::audio::GreetingSource::Disabled`] (silent
    /// startup).
    pub fn with_greeting(mut self, greeting: crate::audio::GreetingConfig) -> Self {
        self.greeting = greeting;
        self
    }

    /// Wire an MCP server registry. When present, the engine constructs
    /// an [`crate::mcp::McpToolDispatcher`] from the registry and hands
    /// it to the pipeline; every `LlmEvent::ToolCall` routes through
    /// the dispatcher and returns a `Message::tool` result the LLM
    /// sees on its continuation. See
    /// `2026-04-23 MCP Client Architecture.md` for the full design.
    ///
    /// Feature-gated on `mcp`. Without the feature the method doesn't
    /// exist; build a registry under the feature flag.
    #[cfg(feature = "mcp")]
    pub fn with_mcp_registry(
        mut self,
        registry: Arc<crate::mcp::McpServerRegistry>,
    ) -> Self {
        self.mcp_registry = Some(registry);
        self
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

    /// Sample rate of the configured sink, if any. Useful for
    /// callers (e.g. the Tauri app's engine driver) that need to
    /// pre-render audio at the sink's native rate before
    /// `with_thinking_sound(...)` or `with_filler(...)` — `None`
    /// when no sink is wired yet (call `cpal_defaults()` /
    /// `with_sink(...)` first).
    pub fn sink_rate(&self) -> Option<u32> {
        self.sink.as_ref().map(|s| s.sample_rate())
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
    pub fn run<H: AgentHandler>(mut self, handler: H) -> Result<RunningEngine> {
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
        // Conversation control channel: small because commands are
        // user-driven (a button click, an API call), not event-loop
        // traffic. 8 is generous — if more than 8 are queued the user
        // mashed the button and we're fine to coalesce.
        let (conv_tx, conv_rx) = mpsc::channel::<ConversationCommand>(8);

        // MCP dispatcher: construct it if a registry is wired + the
        // feature is on. The dispatcher is what the pipeline actually
        // talks to; it owns the registry handle and emits MCP events
        // onto a channel the engine forwards into the broadcast surface.
        #[cfg(feature = "mcp")]
        let (mcp_dispatcher, mcp_event_rx) = {
            match &self.mcp_registry {
                Some(registry) => {
                    let (tx, rx) = mpsc::unbounded_channel::<crate::mcp::McpEvent>();
                    let dispatcher = Arc::new(crate::mcp::McpToolDispatcher::new(
                        registry.clone(),
                        Some(tx),
                    ));
                    // Announce every connected server's initial tool
                    // count to subscribers so UI can show "ready" from
                    // first paint.
                    for client in registry.clients() {
                        let _ = broadcast_tx.send(EngineEvent::McpServerConnected {
                            server: client.label().to_string(),
                            tool_count: client.tools().len(),
                            at: Instant::now().into(),
                        });
                    }
                    (Some(dispatcher), Some(rx))
                }
                None => (None, None),
            }
        };

        // Compose the effective system prompt: caller-supplied text +
        // MCP narration guidance when MCP is wired with non-empty
        // tools. Without the addendum, small/medium models tend to
        // read JSON tool results literally over TTS ("name colon foo
        // dot txt comma size colon one two three four"). The addendum
        // is added once, before any turn runs, so it lives in the KV
        // cache for the whole conversation — no per-turn cost.
        let composed_prompt = compose_system_prompt(
            self.system_prompt.as_deref(),
            #[cfg(feature = "mcp")]
            mcp_dispatcher.as_ref().map(|d| d.has_tools()).unwrap_or(false),
            #[cfg(not(feature = "mcp"))]
            false,
        );

        // Prime the LLM's KV cache with the real system prompt + tools
        // BEFORE moving `self.llm` into the pipeline. On cold start
        // with a 4B model + large tools block the system prefix can
        // be 900+ tokens and take 10-15 s to decode; priming does
        // that decode synchronously here so the first user turn's
        // LCP match skips it entirely (<1 s to first token instead
        // of 15).
        //
        // `prime` is a no-op default on `LlmProvider`, overridden by
        // backends with real KV caches (llama.cpp today, MLX and
        // OpenVINO when they ship). Errors are logged but not fatal —
        // worst case the first turn pays the cold cost.
        #[cfg(feature = "mcp")]
        let prime_tools: Vec<crate::inference::llm::ToolDef> = mcp_dispatcher
            .as_ref()
            .map(|d| d.tool_defs().to_vec())
            .unwrap_or_default();
        #[cfg(not(feature = "mcp"))]
        let prime_tools: Vec<crate::inference::llm::ToolDef> = Vec::new();
        let should_prime = composed_prompt.is_some() || !prime_tools.is_empty();
        if should_prime {
            let prime_request = crate::inference::llm::GenerationRequest {
                messages: vec![crate::inference::llm::Message::user("hello")],
                system_prompt: composed_prompt.clone(),
                sampling: Default::default(),
                max_tokens: Some(1),
                stop: Vec::new(),
                tools: prime_tools,
            };
            log::info!(
                "engine: priming LLM cache (10–30s on cold cache for a 4B model)"
            );
            let started = Instant::now();
            if let Err(e) = self.llm.prime(prime_request) {
                log::warn!(
                    "engine: LLM prime failed ({e}); first turn will pay the \
                     cold-prefix cost — should still work"
                );
            } else {
                log::info!(
                    "engine: LLM prime done in {:.1}s",
                    started.elapsed().as_secs_f32()
                );
            }
        }

        let mut pipeline = Pipeline::new(self.vad, self.stt, self.llm, event_tx)
            .with_conversation_control(conv_rx, !self.manual_start);
        #[cfg(feature = "mcp")]
        if let Some(dispatcher) = mcp_dispatcher.as_ref() {
            pipeline = pipeline.with_mcp_dispatcher(Arc::clone(dispatcher));
        }
        if let Some(prompt) = composed_prompt {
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
        let _ = broadcast_tx.send(EngineEvent::EngineStarted { at: Instant::now().into() });

        // --- Filler pre-render --------------------------------------
        // If the caller wired a TTS-phrase filler source, synthesise
        // every phrase NOW, before `self.tts` moves into the worker
        // task. One-shot boot cost (a couple of seconds on a warm
        // model for 5 short phrases); zero per-fire cost afterwards,
        // and the orchestrator never contends with the TTS worker for
        // the provider. AudioFile / Custom / Adaptive-without-phrases
        // are left to future work; today those sources don't fire.
        let filler_bank = {
            let sink_rate = sink.sample_rate();
            if self.filler.is_enabled() {
                if let Some(phrases) = self.filler.phrase_pool() {
                    log::info!(
                        "engine: pre-rendering {} filler phrase(s) at {} Hz",
                        phrases.len(),
                        sink_rate
                    );
                    let started = Instant::now();
                    let bank = crate::audio::voice_ux::prerender_phrases(
                        &mut self.tts,
                        &phrases,
                        sink_rate,
                    );
                    log::info!(
                        "engine: filler prerender done in {:.1}s ({} phrase(s))",
                        started.elapsed().as_secs_f32(),
                        bank.phrases.len()
                    );
                    if bank.is_empty() {
                        log::warn!(
                            "engine: filler enabled but prerender produced no audio \
                             — orchestrator will not fire"
                        );
                    }
                    Some(bank)
                } else {
                    log::warn!(
                        "engine: filler source {:?} is not yet supported by the \
                         orchestrator (AudioFile / Custom decode lands in a \
                         follow-up); filler disabled for this session",
                        self.filler.source
                    );
                    None
                }
            } else {
                None
            }
        };

        // --- Greeting prerender ----------------------------------
        // Synthesise the configured text greeting NOW, before
        // `self.tts` moves into the synth task. Cached as
        // `Arc<[AudioFrame]>` per phrase, looked up by text on
        // every `start_conversation` and replayed via the
        // `SynthRequest::Prerendered` variant — first audio
        // reaches the sink with zero synthesis latency (vs ~3-4s
        // with on-demand Kokoro). Mirrors voixful's pattern of
        // warming the greeting at session init
        // (`voixful/session.py:105`).
        //
        // Text + TextVariants prerender (both are static at boot).
        // AudioFile greetings need a WAV decoder we haven't
        // shipped yet; Custom (closure) greetings can change per
        // call so they can't be cached — both fall back to the
        // live `Synthesize` path.
        let greeting_audio: Vec<(String, std::sync::Arc<[AudioFrame]>)> = {
            let sink_rate = sink.sample_rate();
            let texts: Vec<String> = match &self.greeting.source {
                crate::audio::voice_ux::greeting::GreetingSource::Text(t)
                    if !t.trim().is_empty() =>
                {
                    vec![t.clone()]
                }
                crate::audio::voice_ux::greeting::GreetingSource::TextVariants(v) => v
                    .iter()
                    .filter(|s| !s.trim().is_empty())
                    .cloned()
                    .collect(),
                _ => Vec::new(),
            };
            if texts.is_empty() {
                Vec::new()
            } else {
                log::info!(
                    "engine: pre-rendering {} greeting phrase(s) at {} Hz",
                    texts.len(),
                    sink_rate
                );
                let started = Instant::now();
                let bank = crate::audio::voice_ux::prerender_phrases(
                    &mut self.tts,
                    &texts,
                    sink_rate,
                );
                log::info!(
                    "engine: greeting prerender done in {:.1}s ({} phrase(s))",
                    started.elapsed().as_secs_f32(),
                    bank.phrases.len(),
                );
                texts
                    .into_iter()
                    .filter(|t| !t.trim().is_empty())
                    .zip(bank.phrases.into_iter())
                    .collect()
            }
        };

        // --- TTS pipeline (synth + playback) -------------------------
        //
        // Two cooperating tasks. Synth produces frames; playback
        // drains them to the sink.
        //
        // **Frames stream end-to-end**, not batched. Backends like
        // Kokoro and Piper emit multiple frames per LLM sentence
        // (Kokoro splits the input on sentence terminators, Piper
        // chunks within phoneme batches) — buffering them into a
        // `Vec<AudioFrame>` and waiting for synthesis to FINISH
        // before pushing any to the sink delays first-audio by the
        // entire synthesis time of the first sentence. With Kokoro
        // taking ~3-4s for a multi-clause greeting, the user sees
        // multi-second silence after clicking start.
        //
        // The fix: a per-sentence frame channel. Synth's callback
        // pushes each resampled frame to `frame_tx` immediately;
        // playback's `frame_rx.recv()` returns each frame as it
        // arrives. First audio reaches the sink as soon as the
        // first chunk is produced — typically <1s after synth
        // begins.
        //
        // Inter-sentence pipelining still works: synth task awaits
        // spawn_blocking which only completes when the synth
        // callback returns, but playback runs concurrently
        // draining frames. Synth can hand off the frame_rx for
        // sentence N+1 (capacity 2) before playback has finished
        // sentence N.
        //
        // Cancellation:
        //   * synth callback checks `barge.generation()` per frame;
        //     returns false to stop synthesis cleanly.
        //   * blocking_send returns Err when the playback task
        //     drops its receiver (also a stop signal).
        //   * playback's frame loop checks generation per frame
        //     and exits early if the sentence's turn is stale.
        let (synth_tx, mut synth_rx) = mpsc::channel::<SynthRequest>(32);
        let synth_tx_for_core = synth_tx.clone();

        // Hand-off channel from synth → playback. Each request
        // carries the receiver end of the per-sentence frame
        // stream. Capacity 2 = currently-playing + one queued.
        let (playback_tx, mut playback_rx) =
            mpsc::channel::<PlaybackRequest>(2);

        // ---- Synth task: produces frames per sentence ------------
        let synth_barge = barge.clone();
        let synth_broadcast = broadcast_tx.clone();
        let synth_sink_rate = sink.sample_rate();
        let mut tts = self.tts;
        let synth_task = tokio::spawn(async move {
            log::info!(
                "tts: synth task online (sink rate {synth_sink_rate} Hz)"
            );
            while let Some(req) = synth_rx.recv().await {
                let turn_id = req.turn_id();
                // Drop work queued before a barge-in.
                if synth_barge.generation() != turn_id {
                    log::debug!(
                        "tts/synth: dropping stale request turn_id={} (current gen={})",
                        turn_id,
                        synth_barge.generation()
                    );
                    continue;
                }

                // Per-sentence frame channel. Capacity sized to
                // hold a typical sentence's worth of chunks
                // without back-pressuring synth (Kokoro: ~3
                // chunks/sentence; Piper: ~10). 64 covers both
                // without runaway memory.
                let (frame_tx, frame_rx) =
                    mpsc::channel::<AudioFrame>(64);

                // Hand the receiver to playback BEFORE producing
                // any frames so playback is already awaiting.
                if let Err(e) = playback_tx
                    .send(PlaybackRequest {
                        turn_id,
                        frame_rx,
                    })
                    .await
                {
                    log::info!(
                        "playback channel closed; synth task exiting: {e}"
                    );
                    break;
                }

                match req {
                    SynthRequest::Prerendered { frames, label, .. } => {
                        // Short-circuit: audio was synthesized at
                        // engine boot (e.g. greeting). Skip the TTS
                        // backend entirely and stream the cached
                        // frames straight through. First audio
                        // reaches the sink with zero synthesis
                        // latency.
                        log::info!(
                            "tts/synth: prerendered turn_id={} ({} frame(s))",
                            turn_id,
                            frames.len()
                        );
                        let _ = synth_broadcast.send(EngineEvent::TtsSynthesisStarted {
                            turn_id,
                            sentence: label,
                            at: Instant::now().into(),
                        });
                        for frame in frames.iter() {
                            if synth_barge.generation() != turn_id {
                                break;
                            }
                            if frame_tx.send(frame.clone()).await.is_err() {
                                break;
                            }
                        }
                        // tx drops here → playback recv returns None.
                    }
                    SynthRequest::Synthesize { text, .. } => {
                        log::info!(
                            "tts/synth: starting turn_id={} (streaming, {} chars)",
                            turn_id,
                            text.len()
                        );
                        let _ = synth_broadcast.send(EngineEvent::TtsSynthesisStarted {
                            turn_id,
                            sentence: text.clone(),
                            at: Instant::now().into(),
                        });

                        let barge_for_synth = synth_barge.clone();

                        let join = tokio::task::spawn_blocking(move || {
                            let mut resampler: Option<(u32, Resampler)> = None;
                            let synth_result = tts.synthesize_stream(&text, &mut |frame| {
                                if barge_for_synth.generation() != turn_id {
                                    return false;
                                }
                                let out_frame = if frame.sample_rate == synth_sink_rate {
                                    frame
                                } else {
                                    let src_rate = frame.sample_rate;
                                    let need_rebuild = resampler
                                        .as_ref()
                                        .map_or(true, |(r, _)| *r != src_rate);
                                    if need_rebuild {
                                        match Resampler::new(src_rate, synth_sink_rate) {
                                            Ok(r) => resampler = Some((src_rate, r)),
                                            Err(e) => {
                                                log::warn!(
                                                    "tts resampler init failed ({src_rate}→{synth_sink_rate}): {e}"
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
                                    AudioFrame::new_mono(samples, synth_sink_rate)
                                };
                                if out_frame.samples.is_empty() {
                                    return true;
                                }
                                if frame_tx.blocking_send(out_frame).is_err() {
                                    return false;
                                }
                                true
                            });

                            if let Some((_, mut rs)) = resampler {
                                let tail = rs.flush();
                                if !tail.is_empty() {
                                    let _ = frame_tx.blocking_send(
                                        AudioFrame::new_mono(tail, synth_sink_rate),
                                    );
                                }
                            }

                            drop(frame_tx);
                            (tts, synth_result)
                        })
                        .await;

                        match join {
                            Ok((returned_tts, synth_result)) => {
                                tts = returned_tts;
                                if let Err(e) = synth_result {
                                    log::warn!("tts synth failed: {e}");
                                }
                            }
                            Err(join_err) => {
                                log::error!("tts spawn_blocking failed: {join_err}");
                                break;
                            }
                        }
                    }
                }
            }
        });

        // ---- Playback task: drains streamed frames to the sink ----
        let playback_sink = Arc::clone(&sink);
        let playback_barge = barge.clone();
        let playback_broadcast = broadcast_tx.clone();
        let tts_task = tokio::spawn(async move {
            log::info!(
                "tts: playback task online (sink {} Hz, {} ch)",
                playback_sink.sample_rate(),
                playback_sink.channels()
            );
            while let Some(mut req) = playback_rx.recv().await {
                // Barge could have landed while this request was
                // queued. Drop in that case — frame_rx drops too,
                // signalling synth to stop producing.
                if playback_barge.generation() != req.turn_id {
                    log::debug!(
                        "tts/playback: dropping stale request turn_id={} \
                         (current gen={})",
                        req.turn_id,
                        playback_barge.generation()
                    );
                    continue;
                }
                let playback_started_at = Instant::now();
                log::info!("tts/playback: starting turn_id={}", req.turn_id);
                let mut chunks_emitted = 0usize;
                while let Some(frame) = req.frame_rx.recv().await {
                    if playback_barge.generation() != req.turn_id {
                        break;
                    }
                    let pushed_samples = frame.samples.len();
                    let pushed_duration_ms = frame.duration().as_millis() as u32;
                    if let Err(e) = playback_sink.push_frame(&frame) {
                        log::warn!("tts frame rejected by sink: {e}");
                        break;
                    }
                    if chunks_emitted == 0 {
                        // First-frame breadcrumb. Lets log analysis pin
                        // down user-perceived TTFA (the "did the bot
                        // hear me" budget) without inferring it from
                        // gaps between sequential synth starts.
                        log::info!(
                            "tts/playback: first frame turn_id={} hand-off={}ms samples={} dur={}ms",
                            req.turn_id,
                            playback_started_at.elapsed().as_millis(),
                            pushed_samples,
                            pushed_duration_ms,
                        );
                    }
                    chunks_emitted += 1;
                    let _ = playback_broadcast.send(EngineEvent::TtsChunkReady {
                        turn_id: req.turn_id,
                        samples: pushed_samples,
                        duration_ms: pushed_duration_ms,
                        at: Instant::now().into(),
                    });
                }
                if chunks_emitted > 0
                    && playback_barge.generation() == req.turn_id
                {
                    let _ = playback_broadcast.send(EngineEvent::TtsSentenceCompleted {
                        turn_id: req.turn_id,
                        at: Instant::now().into(),
                    });
                }
            }
        });

        // --- Event consumer task ------------------------------------
        // Receives PipelineEvents from the pipeline, fans them out two
        // ways: (a) broadcast to all subscribers as EngineEvent, and
        // (b) dispatch to the in-process AgentHandler. The TTS sentence
        // path additionally forwards a SynthRequest to the worker.
        let mut handler = handler;
        let event_broadcast = broadcast_tx.clone();
        let runtime_state_for_events = self.runtime_state.clone();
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
                    match synth_tx.try_send(SynthRequest::Synthesize {
                        text: text.clone(),
                        turn_id,
                    }) {
                        Ok(()) => {}
                        Err(TrySendError::Full(req)) => {
                            log::warn!(
                                "synth_rx full; dropping LlmSentence for turn {} ({} chars)",
                                req.turn_id(),
                                text.len()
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
                    PipelineEvent::LlmToken { text, .. } => {
                        // Phase V: first token = LLM is now actively
                        // generating, flip `llm_busy` so Kokoro
                        // picks the quiet session for the next
                        // dispatch. Idempotent — set every token.
                        if let Some(state) = &runtime_state_for_events {
                            if !state.llm_busy() {
                                state.set_llm_busy(true);
                                log::info!("runtime: llm_busy → true (token started)");
                            }
                        }
                        handler.on_token(text);
                    }
                    PipelineEvent::LlmSentence { text, .. } => handler.on_sentence(text),
                    PipelineEvent::LlmToolCall { .. } => {
                        // Tool calls are dispatched by the MCP layer
                        // (see `crate::mcp::McpToolDispatcher`). No
                        // handler hook fires for them — the broadcast
                        // still surfaces `EngineEvent::LlmToolCall` so
                        // UI / metrics can observe.
                    }
                    PipelineEvent::LlmFinished { .. } => {
                        // Phase V: LLM idle → Kokoro picks the fast
                        // session for the rest of the turn. Most of
                        // a typical reply's TTS work happens after
                        // this point (LLM finishes ~3 s in, TTS
                        // synthesises clauses for ~10 s after).
                        if let Some(state) = &runtime_state_for_events {
                            state.set_llm_busy(false);
                            log::info!("runtime: llm_busy → false (turn finished)");
                        }
                    }
                    PipelineEvent::TurnMetrics(m) => handler.on_turn_metrics(m),
                }

                // Broadcast — `send` errors only when there are zero
                // subscribers, which is fine; events without listeners
                // are silently dropped.
                let _ = event_broadcast.send(EngineEvent::from(ev));
            }
        });

        // --- Filler orchestrator task -------------------------------
        // Subscribes to the broadcast and runs a tiny state machine:
        // SpeechEnded arms a grace timer; if the timer expires before
        // TtsChunkReady or SpeechStarted cancels, we push one
        // pre-rendered phrase through the sink at real-time frame
        // pacing. See `filler_orchestrator.rs` for the full picture.
        let filler_task = match filler_bank {
            Some(bank) if !bank.is_empty() => {
                let orch = crate::audio::voice_ux::FillerOrchestrator {
                    bank,
                    sink: Arc::clone(&sink),
                    barge: barge.clone(),
                    events: broadcast_tx.subscribe(),
                    grace_window: self.filler.grace_window,
                    max_play_duration: self.filler.max_play_duration,
                };
                Some(tokio::spawn(orch.run()))
            }
            _ => None,
        };

        // --- Thinking-sound orchestrator ---------------------------
        // Sibling to filler: loops a soft ambient sound until the
        // first real TTS frame lands. Builds the playback buffer
        // up-front (gain pre-applied) so the orchestrator's hot loop
        // is just sink pushes. See `thinking_sound_orchestrator.rs`.
        //
        // Mutual exclusivity with filler: both subscribe to
        // `SpeechEnded` and both push to the same sink, but the sink
        // doesn't mix — it concatenates. Enabling both produces
        // audible interleaving rather than layered sound. Bail at
        // build time so this fails loud, not in the wild.
        if self.thinking_sound.is_enabled() && self.filler.is_enabled() {
            anyhow::bail!(
                "engine: filler and thinking-sound are mutually exclusive — \
                 both push to the same sink, which would interleave their \
                 frames audibly. Pick one and disable the other."
            );
        }
        let thinking_sound_task = if self.thinking_sound.is_enabled() {
            use crate::audio::voice_ux::ThinkingSoundBuildOutcome::*;
            let sink_rate = sink.sample_rate();
            match crate::audio::voice_ux::ThinkingSoundBuffer::build(
                &self.thinking_sound,
                sink_rate,
            ) {
                Buffer(buffer) => {
                    log::info!(
                        "engine: thinking sound enabled ({} frame(s) at {} Hz, gain={:.2})",
                        buffer.frames.len(),
                        sink_rate,
                        self.thinking_sound.gain.clamp(0.0, 1.0),
                    );
                    let orch = crate::audio::voice_ux::ThinkingSoundOrchestrator {
                        buffer,
                        sink: Arc::clone(&sink),
                        barge: barge.clone(),
                        events: broadcast_tx.subscribe(),
                        grace_window: self.thinking_sound.grace_window,
                    };
                    Some(tokio::spawn(orch.run()))
                }
                Disabled | Unsupported => None,
                Error(e) => return Err(e.context("thinking-sound build failed")),
            }
        } else {
            None
        };

        // MCP event forwarder: drain the dispatcher's McpEvent channel
        // onto the engine's broadcast surface. Cheap task — it wakes
        // only on dispatch start/complete/fail, which is at most a few
        // per turn.
        #[cfg(feature = "mcp")]
        let mcp_forwarder_task = mcp_event_rx.map(|mut rx| {
            let broadcast = broadcast_tx.clone();
            tokio::spawn(async move {
                while let Some(ev) = rx.recv().await {
                    let _ = broadcast.send(EngineEvent::from(ev));
                }
            })
        });

        // Hand the pipeline its own channel end; the source pushes into it.
        let (audio_tx, audio_rx) = mpsc::channel(64);
        source.start(audio_tx)?;

        let pipeline_task: JoinHandle<Result<()>> = tokio::spawn(pipeline.run_loop(audio_rx));

        let greeting_field = if self.greeting.is_enabled() {
            Some(self.greeting)
        } else {
            None
        };
        Ok(RunningEngine::from_core(RunningEngineCore {
            source,
            sink,
            keep_alive: self.keep_alive,
            pipeline_task,
            event_task,
            tts_task,
            tts_synth_task: Some(synth_task),
            barge,
            event_broadcast: broadcast_tx,
            #[cfg(feature = "mcp")]
            mcp_registry: self.mcp_registry,
            #[cfg(feature = "mcp")]
            mcp_forwarder_task,
            conv_cmd_tx: Some(conv_tx),
            greeting: greeting_field,
            greeting_audio,
            synth_tx: Some(synth_tx_for_core),
            filler_task,
            thinking_sound_task,
        }))
    }
}

/// Work item handed from the event consumer (or
/// `RunningEngine::start_conversation`) to the TTS worker.
///
/// Two variants:
/// * **`Synthesize`** — normal LLM-driven path. The synth task runs
///   the TTS backend on `text` and streams resampled frames to
///   playback.
/// * **`Prerendered`** — short-circuit for audio that was synthesized
///   ahead of time (the greeting, today). The synth task skips the
///   TTS backend entirely and pushes the pre-baked frames straight
///   to the playback channel — first audio reaches the sink with
///   zero synthesis latency. Mirrors voixful's "cache the greeting
///   at session init" pattern.
pub(crate) enum SynthRequest {
    Synthesize {
        text: String,
        turn_id: u64,
    },
    Prerendered {
        frames: std::sync::Arc<[AudioFrame]>,
        turn_id: u64,
        /// Display label for the broadcast event so the UI knows
        /// what was spoken (matches the `text` field shape of the
        /// `Synthesize` variant in TtsSynthesisStarted).
        label: String,
    },
}

impl SynthRequest {
    pub(crate) fn turn_id(&self) -> u64 {
        match self {
            Self::Synthesize { turn_id, .. } | Self::Prerendered { turn_id, .. } => *turn_id,
        }
    }
}

/// Synth → playback handoff. Carries the receiver end of a
/// per-sentence frame stream — the synth task pushes each
/// resampled (sink-rate) frame to its companion `frame_tx` as
/// it's produced, and playback drains via `frame_rx.recv()`.
/// When synth completes (or aborts), it drops `frame_tx` and
/// playback's recv returns None, signalling end-of-sentence.
pub(crate) struct PlaybackRequest {
    pub(crate) turn_id: u64,
    pub(crate) frame_rx: mpsc::Receiver<AudioFrame>,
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
/// Brain mode has no MCP integration today — Agent-mode brains handle
/// their own tools internally (future: in-process MCP server adapter,
/// documented in `2026-04-23 MCP Client Architecture.md`). Leave the
/// mcp fields `None` in Brain mode.
pub struct RunningEngineCore {
    pub source: Box<dyn AudioSource>,
    pub sink: Arc<dyn AudioSink>,
    pub keep_alive: Vec<Box<dyn Any>>,
    pub pipeline_task: JoinHandle<Result<()>>,
    pub event_task: JoinHandle<()>,
    /// Playback task — drains audio Vecs from the synth task to the
    /// sink. Aborting this also indirectly stops the synth task: the
    /// playback channel's receiver drops, so the synth task's
    /// `playback_tx.send(...)` errors and the synth task exits.
    /// Kept as `tts_task` for source-compat with the previous
    /// single-task design.
    pub tts_task: JoinHandle<()>,
    /// Synth task — produces audio Vecs from the LLM sentence stream
    /// into the playback channel. Spawned alongside `tts_task` since
    /// the v0.6 pipelined design (see
    /// `2026-04-24 TTS Performance and Acceleration.md` § Pipelining).
    /// `None` for Agent-mode builders that don't go through the
    /// pipelined path.
    pub tts_synth_task: Option<JoinHandle<()>>,
    pub barge: BargeInController,
    pub event_broadcast: broadcast::Sender<EngineEvent>,
    /// Sender for conversation start/end commands. `None` on Agent-mode
    /// builders that don't wire the control channel (only Direct mode
    /// has been plumbed for now). Clone before calling — every
    /// start_conversation / end_conversation hits this.
    pub conv_cmd_tx: Option<ConversationCommandSender>,
    /// Configured MCP registry (for shutdown / introspection). `None`
    /// when the engine was built without an MCP registry.
    #[cfg(feature = "mcp")]
    pub mcp_registry: Option<Arc<crate::mcp::McpServerRegistry>>,
    /// Task that forwards `McpEvent` onto the broadcast. Kept on the
    /// core so it can be aborted on shutdown. `None` when no registry
    /// was configured.
    #[cfg(feature = "mcp")]
    pub mcp_forwarder_task: Option<JoinHandle<()>>,
    /// Greeting config + sender to the TTS worker. Populated on any
    /// builder that wires TTS (Direct + Agent both do). On
    /// `start_conversation`, if the greeting resolves to text, the
    /// engine pushes a synthetic `SynthRequest` into `synth_tx`; the
    /// same TTS worker that handles assistant sentences plays it back.
    /// `None` when no greeting is configured.
    pub greeting: Option<crate::audio::GreetingConfig>,
    /// Greeting phrases pre-rendered at engine boot, keyed by the
    /// exact text resolved by `GreetingConfig::resolve()`. Lookups
    /// hit the cache for `Text` and `TextVariants` sources;
    /// `AudioFile` and `Custom` fall through to live synthesis.
    /// Empty when the greeting is disabled or its source isn't
    /// pre-renderable.
    pub(crate) greeting_audio: Vec<(String, std::sync::Arc<[AudioFrame]>)>,
    /// Sender to the TTS worker. Exposed here so
    /// `start_conversation` can enqueue the greeting. Private type
    /// (`SynthRequest`) so the field is opaque to callers outside
    /// this module.
    pub(crate) synth_tx: Option<mpsc::Sender<SynthRequest>>,
    /// Filler-audio orchestrator task. `None` when filler is disabled
    /// or the configured source is one the orchestrator doesn't yet
    /// support (AudioFile / Custom). Aborted on shutdown like the TTS
    /// worker — the task owns an `Arc<dyn AudioSink>` whose lifetime
    /// is tied to the engine anyway, so leaking the handle on a clean
    /// exit would be fine; we abort to keep the shutdown path
    /// symmetric with the other workers.
    pub filler_task: Option<JoinHandle<()>>,
    /// Thinking-sound orchestrator task. `None` when the thinking
    /// sound is disabled or the source isn't pre-renderable yet
    /// (AudioFile decode lands with the same audio-file work as the
    /// greeting / filler audio-file variants).
    pub thinking_sound_task: Option<JoinHandle<()>>,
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
    ///
    /// If a greeting is configured on the builder, it's played
    /// immediately after the Start command is accepted. Text
    /// greetings route through the TTS worker (same path as
    /// assistant sentences, so barge-in cancels them cleanly).
    /// Audio-file greetings aren't supported in M1 — a `with_greeting`
    /// config pointing at a file logs a warning and plays silently.
    /// Tracked as a follow-up alongside the filler-audio orchestrator.
    pub async fn start_conversation(&self) -> Result<()> {
        if let Some(tx) = self.core.conv_cmd_tx.as_ref() {
            tx.send(ConversationCommand::Start)
                .await
                .map_err(|_| anyhow!("pipeline is no longer running"))?;
        }
        self.play_greeting_if_configured().await;
        Ok(())
    }

    /// Best-effort greeting dispatch. Never errors — failing to play
    /// the greeting isn't a reason to block conversation start.
    /// Pushes onto the TTS worker using a fresh barge generation so
    /// the greeting audio is cancellable by user-speech like any other
    /// TTS — if the user barges mid-greeting, the sink flushes and
    /// the worker drops later chunks.
    async fn play_greeting_if_configured(&self) {
        let greeting = match self.core.greeting.as_ref() {
            Some(g) => g,
            None => return,
        };
        let resolved = match greeting.resolve() {
            Some(r) => r,
            None => return,
        };
        let synth_tx = match self.core.synth_tx.as_ref() {
            Some(tx) => tx,
            None => return,
        };
        match resolved {
            crate::audio::voice_ux::greeting::ResolvedGreeting::Text(text) => {
                // Snapshot the current generation so the TTS worker's
                // `synth_barge.generation() != turn_id` entry check
                // accepts the request. We deliberately do NOT call
                // `reset_for_new_generation()`: that clears the
                // `aborted` flag, and the next real user turn will
                // reset the generation itself (pipeline line 769). If
                // a subsequent barge lands before that first turn,
                // its generation bump cancels this greeting via the
                // TTS worker's per-frame generation check.
                let turn_id = self.core.barge.generation();
                // Cache hit (Text / TextVariants prerendered at boot)
                // → stream the cached frames straight to playback,
                // skipping TTS. Cache miss (AudioFile / Custom, or a
                // text the cache doesn't know) → fall back to live
                // synthesis on the same worker.
                let req = match self
                    .core
                    .greeting_audio
                    .iter()
                    .find(|(t, _)| t == &text)
                {
                    Some((_, frames)) => SynthRequest::Prerendered {
                        frames: frames.clone(),
                        turn_id,
                        label: text,
                    },
                    None => SynthRequest::Synthesize { text, turn_id },
                };
                if let Err(e) = synth_tx.send(req).await {
                    tracing::warn!(
                        "engine: greeting dispatch failed — synth worker closed: {e}"
                    );
                }
            }
            crate::audio::voice_ux::greeting::ResolvedGreeting::AudioFile(path) => {
                // M1 doesn't decode WAVs into AudioFrames. Document
                // the gap and skip — greeting is cosmetic, not worth
                // failing start_conversation over.
                tracing::warn!(
                    "engine: greeting audio-file source {:?} is not yet supported \
                     (M1 ships text-only greetings — audio-file decode lands with \
                     the filler-audio orchestrator); skipping playback",
                    path
                );
            }
        }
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
            .send(EngineEvent::EngineStopped { at: Instant::now().into() });
        self.core.event_task.abort();
        self.core.tts_task.abort();
        if let Some(t) = self.core.tts_synth_task {
            t.abort();
        }
        if let Some(t) = self.core.filler_task {
            t.abort();
        }
        if let Some(t) = self.core.thinking_sound_task {
            t.abort();
        }
        #[cfg(feature = "mcp")]
        {
            if let Some(t) = self.core.mcp_forwarder_task {
                t.abort();
            }
            if let Some(registry) = &self.core.mcp_registry {
                registry.shutdown_all().await;
            }
        }
        pipeline_result.map_err(anyhow::Error::from)?
    }

    /// Stop capture and abort background tasks. Returns immediately.
    pub fn shutdown(mut self) -> Result<()> {
        self.core.source.stop()?;
        let _ = self
            .core
            .event_broadcast
            .send(EngineEvent::EngineStopped { at: Instant::now().into() });
        self.core.pipeline_task.abort();
        self.core.event_task.abort();
        self.core.tts_task.abort();
        if let Some(t) = self.core.tts_synth_task.take() {
            t.abort();
        }
        if let Some(t) = self.core.filler_task.take() {
            t.abort();
        }
        if let Some(t) = self.core.thinking_sound_task.take() {
            t.abort();
        }
        #[cfg(feature = "mcp")]
        if let Some(t) = self.core.mcp_forwarder_task.take() {
            t.abort();
        }
        // Note: shutdown() is sync, so we can't await registry shutdown
        // here. MCP clients' `shutdown()` is best-effort anyway — they
        // get dropped with the Arc, and rmcp's Drop closes the child.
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

    // ---- System prompt composition --------------------------------

    #[test]
    fn compose_no_user_prompt_no_mcp_returns_none() {
        assert!(compose_system_prompt(None, false).is_none());
    }

    #[test]
    fn compose_user_prompt_only_passes_through() {
        let p = compose_system_prompt(Some("be terse"), false);
        assert_eq!(p.as_deref(), Some("be terse"));
    }

    #[test]
    fn compose_mcp_only_returns_guidance() {
        let p = compose_system_prompt(None, true).expect("guidance present");
        assert!(p.contains("Tool results arrive as"));
        assert!(p.contains("do NOT read JSON keys"));
    }

    #[test]
    fn compose_user_prompt_plus_mcp_concatenates() {
        let p = compose_system_prompt(Some("be terse"), true).expect("composed");
        assert!(p.starts_with("be terse"));
        assert!(p.contains("Tool results"));
        // User prompt + addendum should be separated by a blank line
        // so the model treats them as distinct directives.
        assert!(p.contains("\n\n"), "expected blank-line separator");
    }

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
