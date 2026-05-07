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
    CpalPlaybackSink, Flushable, PlaybackConfig, ResamplingAudioSource,
};
use crate::media::AudioFrame;
use crate::event::EngineEvent;
use crate::inference::traits::LlmProvider;
use crate::inference::traits::SttProvider;
use crate::inference::traits::TtsProvider;
use crate::engine::pipeline::direct::{
    ConversationCommand, ConversationCommandSender, Pipeline, PipelineEvent,
};
use crate::engine::event_router;
use crate::engine::synth_worker::{self, SynthRequest};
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

// AgentHandler + NoOpHandler moved to `engine::handler` (Phase-B
// follow-up). Re-exported at `engine::*` so external imports of
// `crate::engine::AgentHandler` keep resolving.
pub use crate::engine::handler::{AgentHandler, NoOpHandler};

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
    /// Whether reasoning-capable LLMs (Qwen3 family etc.) emit a
    /// `<think>...</think>` block before their answer. Default
    /// `false` — keeps turns low-latency by suppressing the
    /// model-side reasoning pass. When `true`, the runtime parses
    /// reasoning out of the stream so it surfaces to the UI but
    /// stays out of TTS. Toggle via [`Self::with_thinking`].
    enable_thinking: bool,
    /// Embedder hook that runs on each `LlmSentence` text before it
    /// reaches TTS, the handler, or the broadcast. `None` =
    /// pass-through. Set via [`Self::with_synth_text_processor`].
    /// See `crate::engine::text_processor` for the full contract.
    synth_text_processor: Option<std::sync::Arc<dyn crate::engine::SynthTextProcessor>>,
    /// Emit `EngineEvent::TtsAmplitude` at ~50 Hz during bot
    /// playback. Default `false` — the boundary events
    /// (`TtsPlaybackStarted` / `TtsPlaybackEnded`) always fire
    /// regardless. Toggle via [`Self::with_amplitude_stream`].
    stream_amplitude: bool,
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
            enable_thinking: false,
            synth_text_processor: None,
            stream_amplitude: false,
        }
    }

    /// Enable model-side reasoning blocks (`<think>...</think>`).
    /// Default `false`. See `EngineBuilder.enable_thinking`'s doc
    /// for the trade-off; runtime behaviour is documented on
    /// [`crate::inference::traits::GenerationRequest::enable_thinking`].
    pub fn with_thinking(mut self, enable: bool) -> Self {
        self.enable_thinking = enable;
        self
    }

    /// Install an embedder-supplied post-process hook. The hook runs
    /// on each `LlmSentence` text immediately before it reaches the
    /// TTS worker, the `AgentHandler`, and the broadcast — so all
    /// three see the same processed string. The hook can also fire
    /// arbitrary [`crate::event::EngineEvent`]s on the broadcast as
    /// a side effect (typical use: parse `(…)` cues out of the text
    /// and emit `EngineEvent::EmotionCue` for an avatar layer).
    ///
    /// Replaces any previously-installed processor. Default `None`
    /// = pass-through. See [`crate::engine::text_processor`] for
    /// the full contract; [`crate::engine::cue_parser::split_cues`]
    /// is exposed as a `pub` helper for hooks that want the
    /// previous bundled cue-parsing behaviour.
    ///
    /// Symmetric with [`crate::engine::agent::BrainEngineBuilder::with_synth_text_processor`].
    pub fn with_synth_text_processor<F>(mut self, processor: F) -> Self
    where
        F: crate::engine::SynthTextProcessor + 'static,
    {
        self.synth_text_processor = Some(std::sync::Arc::new(processor));
        self
    }

    /// Emit [`crate::event::EngineEvent::TtsAmplitude`] at ~50 Hz
    /// during bot playback (peak + RMS over a rolling 20 ms
    /// window). Useful for lip-sync / orb-pulse animations.
    /// Default `false` — embedders that don't drive avatars don't
    /// pay for the broadcast. The boundary events
    /// (`TtsPlaybackStarted` / `TtsPlaybackEnded`) always fire
    /// regardless of this flag.
    pub fn with_amplitude_stream(mut self, enable: bool) -> Self {
        self.stream_amplitude = enable;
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

    /// Convenience: wire in macOS Voice Processing I/O (hardware AEC
    /// + AGC + noise suppression) for both source and sink, sharing
    /// one AVAudioEngine. The engine's playback flows through the
    /// same graph as the input tap, so VPIO can subtract it from the
    /// mic — real barge-in without headphones.
    ///
    /// Available only when the `vpio` feature is on AND the build
    /// target is macOS. The `VpioAudioIo` is stashed on the builder's
    /// keep-alive list so the AVAudioEngine survives for the engine's
    /// lifetime.
    #[cfg(all(target_os = "macos", feature = "vpio"))]
    pub fn vpio_defaults(self) -> Result<Self> {
        self.vpio(AudioDriverConfig::default(), PlaybackConfig::default())
    }

    #[cfg(all(target_os = "macos", feature = "vpio"))]
    pub fn vpio(mut self, capture: AudioDriverConfig, playback: PlaybackConfig) -> Result<Self> {
        let io = crate::audio::io::vpio::VpioAudioIo::new(capture, playback)?;
        let source = io.source();
        let sink = io.sink();
        self.source = Some(Box::new(source));
        self.sink = Some(Arc::new(sink));
        // Keep VpioAudioIo alive — Drop on it disables VPIO + tears
        // down the AVAudioEngine. The source/sink hold Arc<EngineState>
        // so they share the engine but don't own its top-level handle.
        self.keep_alive.push(Box::new(io));
        Ok(self)
    }

    /// Pick the best audio I/O for the current platform + feature
    /// set. macOS with `vpio` feature on -> [`vpio_defaults`]
    /// (hardware AEC). Otherwise -> [`cpal_defaults`] (cross-platform
    /// default, no AEC).
    ///
    /// `disable_vpio = true` forces the cpal fallback even on macOS.
    /// Useful when VPIO misbehaves on a specific machine. Replaces
    /// the historical `VOXTINE_DISABLE_VPIO` env var; the caller
    /// (the Tauri app) reads its persisted setting and passes it in
    /// here so the runtime never reads process env directly.
    pub fn auto_audio_io(self, disable_vpio: bool) -> Result<Self> {
        #[cfg(all(target_os = "macos", feature = "vpio"))]
        {
            if disable_vpio {
                log::warn!("VPIO disabled via Settings.audio.disable_vpio; using cpal");
                return self.cpal_defaults();
            }
            return self.vpio_defaults();
        }
        #[cfg(not(all(target_os = "macos", feature = "vpio")))]
        {
            let _ = disable_vpio;
            self.cpal_defaults()
        }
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
        let prime_tools: Vec<crate::inference::traits::ToolDef> = mcp_dispatcher
            .as_ref()
            .map(|d| d.tool_defs().to_vec())
            .unwrap_or_default();
        #[cfg(not(feature = "mcp"))]
        let prime_tools: Vec<crate::inference::traits::ToolDef> = Vec::new();
        let should_prime = composed_prompt.is_some() || !prime_tools.is_empty();
        if should_prime {
            let prime_request = crate::inference::traits::GenerationRequest {
                messages: vec![crate::inference::traits::Message::user("hello")],
                system_prompt: composed_prompt.clone(),
                sampling: Default::default(),
                max_tokens: Some(1),
                stop: Vec::new(),
                tools: prime_tools,
                // Priming sends a single dummy token; thinking-mode
                // is irrelevant either way. Pass the engine-wide
                // value so the cache primes the same code path turns
                // will hit.
                enable_thinking: self.enable_thinking,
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
        pipeline = pipeline.with_thinking(self.enable_thinking);
        let barge = pipeline.barge_in();
        // AudioSink: Flushable, so the same Arc satisfies both contracts.
        barge.register_flushable(Arc::clone(&sink) as Arc<dyn Flushable>);

        // Lifecycle: announce the engine is up. We send before the
        // tasks start so a subscriber attached *after* run() returns
        // still observes the right state via the subsequent events.
        let _ = broadcast_tx.send(EngineEvent::EngineStarted { at: Instant::now().into() });

        // --- Voice-UX wiring ---------------------------------------
        // Filler pre-render + greeting pre-render BOTH need `&mut
        // self.tts`, so they MUST run before the synth worker spawn
        // below (which moves `self.tts`). Mutual-exclusivity check
        // runs first so a misconfigured pair fails before any TTS
        // synthesis cost is paid.
        //
        // All three helpers were lifted out of this file in Phases C
        // (greeting) and D (filler + thinking-sound) of the engine
        // unification refactor; Direct + Agent now share one wiring
        // path through `engine::voice_ux`.
        crate::engine::voice_ux::thinking_sound::ensure_not_dual_enabled(
            &self.filler,
            &self.thinking_sound,
        )?;
        let filler_task = crate::engine::voice_ux::filler::setup(
            &self.filler,
            &mut self.tts,
            &sink,
            &barge,
            &broadcast_tx,
        );
        let greeting_audio = crate::engine::voice_ux::greeting::prerender_if_enabled(
            &self.greeting,
            &mut self.tts,
            sink.sample_rate(),
        );

        // --- TTS pipeline (synth + playback) -------------------------
        //
        // Lifted into `engine::synth_worker` so Direct + Agent share a
        // single implementation. See that module for the full design
        // notes (frame streaming, per-sentence channels, barge-in
        // cancellation, resampler-on-demand).
        let synth_worker::SynthWorkerHandle {
            synth_tx,
            synth_task,
            playback_task,
        } = synth_worker::spawn(
            self.tts,
            Arc::clone(&sink),
            barge.clone(),
            broadcast_tx.clone(),
            self.stream_amplitude,
        );
        let synth_tx_for_core = synth_tx.clone();

        // --- Event consumer task ------------------------------------
        // Lifted into `engine::event_router` so Direct + Agent share a
        // single implementation. See that module for the full design
        // (try_send-based backpressure, handler dispatch, broadcast
        // fan-out). Direct mode dispatches MCP tool calls inside the
        // LLM event drain (`pipeline::direct::Pipeline::run`), not
        // here — `LlmToolCall` events that reach the router are
        // observability only, identical to Agent mode.
        let event_task = event_router::spawn(event_router::EventRouterConfig {
            event_rx,
            broadcast_tx: broadcast_tx.clone(),
            synth_tx,
            handler,
            synth_text_processor: self.synth_text_processor,
        });

        // --- Thinking-sound orchestrator ---------------------------
        // Sibling to filler: loops a soft ambient sound until the
        // first real TTS frame lands. The setup helper builds the
        // playback buffer (gain pre-applied) and spawns the
        // orchestrator. Lifted into `engine::voice_ux::thinking_sound`
        // in Phase D of the engine unification refactor so Direct +
        // Agent share one wiring path; the mutual-exclusivity check
        // with filler ran above before the TTS-spending prerenders.
        let thinking_sound_task = crate::engine::voice_ux::thinking_sound::setup(
            &self.thinking_sound,
            &sink,
            &barge,
            &broadcast_tx,
        )?;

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
            synth_task,
            playback_task,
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
    /// Synth task — produces resampled audio frames from the LLM
    /// sentence stream into the per-sentence frame channel. Spawned by
    /// `engine::synth_worker::spawn` and shared between Direct + Agent
    /// modes since the Phase A unification refactor.
    pub synth_task: JoinHandle<()>,
    /// Playback task — drains the per-sentence frame channels handed
    /// off by `synth_task` and pushes each frame to the sink. Aborting
    /// this also indirectly stops the synth task: the playback channel's
    /// receiver drops, so the synth task's `playback_tx.send(...)`
    /// errors and the synth task exits.
    pub playback_task: JoinHandle<()>,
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

    /// Push a synthetic user message into the conversation, bypassing
    /// VAD + STT. The pipeline runs LLM + TTS on `text` exactly as if
    /// it had been transcribed from the mic — same history append, same
    /// barge-in semantics, same event stream.
    ///
    /// Use cases: programmatic nudges from a UI ("the user touched
    /// your hat" from a click handler), scripted demos, deterministic
    /// tests. Silently dropped if `start_conversation()` hasn't been
    /// called yet (matches what would happen to a real STT result
    /// during the inactive state); the pipeline logs an info line.
    ///
    /// Direct-mode only. Engines built via [`BrainEngineBuilder`]
    /// silently no-op — agent mode wires `conv_cmd_tx = None` because
    /// the brain manages its own history and command channel; sending
    /// a synthetic user turn through the pipeline isn't meaningful
    /// there. Same convention as `start_conversation` /
    /// `end_conversation`.
    ///
    /// [`BrainEngineBuilder`]: crate::engine::agent::BrainEngineBuilder
    pub async fn inject_user_text(&self, text: String) -> Result<()> {
        if let Some(tx) = self.core.conv_cmd_tx.as_ref() {
            tx.send(ConversationCommand::InjectUserText(text))
                .await
                .map_err(|_| anyhow!("pipeline is no longer running"))?;
        }
        Ok(())
    }

    /// Synthesise `text` through the active TTS engine and play it
    /// through the audio sink — without involving VAD, STT, or the
    /// LLM. Use this for voice-preview UIs ("hello, this is how I
    /// sound") and quick A/B testing of voices and engines.
    ///
    /// Same barge-in semantics as a normal turn: speech in flight
    /// when this is called gets cancelled. The new utterance is
    /// itself cancellable (calling `barge_in().trigger()` or another
    /// `speak_text` while this one is mid-playback drops it). The
    /// engine emits the same `TtsSynthesisStarted` /
    /// `TtsPlaybackStarted` / `TtsAmplitude` / `TtsPlaybackEnded`
    /// events the LLM-driven path emits.
    ///
    /// Available on both Direct and Agent engines — the synth-worker
    /// is wired up the same way in both. Returns `Err` only if the
    /// synth task has terminated (you'd see that from a prior
    /// `shutdown()` or a crash); a queue-full case is never
    /// observable here because we use the bounded send.
    pub async fn speak_text(&self, text: String) -> Result<()> {
        let synth_tx = match self.core.synth_tx.as_ref() {
            Some(tx) => tx,
            None => return Ok(()),
        };
        // Bump generation so any in-flight TTS turn is dropped at the
        // synth worker's per-frame check, mirroring what a real LLM
        // turn does at `spawn_normal_llm_run`.
        let turn_id = self.core.barge.reset_for_new_generation();
        synth_tx
            .send(SynthRequest::Synthesize { text, turn_id })
            .await
            .map_err(|_| anyhow!("synth worker is no longer running"))?;
        Ok(())
    }

    /// Hot-swap the cloning reference voice on the running TTS
    /// engine — no rebuild, no LLM/STT touch. Cuts the voice-switch
    /// time from the engine-reinit path's ~10–20 s on Apple Silicon
    /// (LLM cache prime, model reload) to ~100–300 ms (re-encoding
    /// the speaker embedding for the new reference).
    ///
    /// Triggers barge-in first so any in-flight TTS playback is
    /// cancelled — otherwise the queued `SetVoice` would sit behind
    /// the current utterance and the swap would only take effect on
    /// the *next* call. Callers that want to keep the current
    /// utterance playing with the old voice and only switch on the
    /// next turn should call `synth_tx`-equivalent path directly;
    /// the public method makes the "I want to hear the new voice
    /// now" path the easy one.
    ///
    /// Errors propagate from the synth task (e.g. the TTS engine
    /// doesn't support cloning — that's a Kokoro/Piper/Sine + a
    /// VoiceReference combo — falls into the trait's default impl
    /// which always errors). Errors are logged on the synth side
    /// regardless; this method's `Err` indicates the request didn't
    /// reach the synth task.
    ///
    /// Gated on `voice-reference` because `VoiceReference` lives
    /// under that feature.
    #[cfg(feature = "voice-reference")]
    pub async fn set_active_voice(
        &self,
        voice: crate::inference::voice::VoiceReference,
    ) -> Result<()> {
        let synth_tx = match self.core.synth_tx.as_ref() {
            Some(tx) => tx,
            None => return Ok(()),
        };
        // Cancel current playback so the swap is felt immediately —
        // otherwise the queued SetVoice waits behind the in-flight
        // Synthesize, and the user hears the old voice finish before
        // anything changes.
        self.core.barge.trigger();
        synth_tx
            .send(SynthRequest::SetVoice { reference: voice })
            .await
            .map_err(|_| anyhow!("synth worker is no longer running"))?;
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
        self.core.synth_task.abort();
        self.core.playback_task.abort();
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
        self.core.synth_task.abort();
        self.core.playback_task.abort();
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
    use crate::engine::pipeline::direct::TurnMetrics;
    use crate::engine::ProcessorCtx;
    use crate::inference::traits::{LlmEvent, LlmProvider};
    use crate::inference::traits::{SttProvider, Transcript};
    use crate::inference::traits::{ChunkedSineTts, SineToneTts};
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
        fn capabilities(&self) -> crate::inference::traits::Capabilities {
            crate::inference::traits::Capabilities {
                backend: "canned-test",
                model_name: "CannedLlm".into(),
                context_length: 0,
                device: "test".into(),
                supports_tools: false,
            }
        }
        fn generate_stream(
            &mut self,
            _request: crate::inference::traits::GenerationRequest,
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
                    reason: crate::inference::traits::FinishReason::EndOfStream,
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
            fn capabilities(&self) -> crate::inference::traits::Capabilities {
                crate::inference::traits::Capabilities {
                    backend: "reset-tracking-test",
                    model_name: "ResetTrackingLlm".into(),
                    context_length: 0,
                    device: "test".into(),
                    supports_tools: false,
                }
            }
            fn generate_stream(
                &mut self,
                _request: crate::inference::traits::GenerationRequest,
                tx: mpsc::Sender<LlmEvent>,
                _abort: Arc<AtomicBool>,
            ) -> Result<()> {
                tokio::spawn(async move {
                    tx.send(LlmEvent::Token(TokenFrame::now("ok"))).await.ok();
                    tx.send(LlmEvent::Finished {
                        reason: crate::inference::traits::FinishReason::EndOfStream,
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

    /// `inject_user_text` while the conversation is inactive (engine
    /// built with `with_manual_start` and `start_conversation` never
    /// called) is a silent no-op — same convention as a real STT final
    /// arriving during the inactive window.
    #[tokio::test(flavor = "current_thread")]
    async fn inject_user_text_drops_silently_when_conversation_inactive() {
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
        .with_manual_start()
        .run(NoOpHandler)
        .expect("engine starts");

        let mut events = engine.subscribe();

        // Inactive — start_conversation never called.
        engine
            .inject_user_text("hello there".to_string())
            .await
            .expect("inject command accepted");

        let deadline = tokio::time::Instant::now() + Duration::from_millis(200);
        let mut saw_voice = false;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, events.recv()).await {
                Ok(Ok(EngineEvent::LlmToken { .. }))
                | Ok(Ok(EngineEvent::LlmSentence { .. }))
                | Ok(Ok(EngineEvent::TurnMetrics(_))) => {
                    saw_voice = true;
                    break;
                }
                Ok(Ok(_)) => {}
                _ => break,
            }
        }
        assert!(
            !saw_voice,
            "no LLM/turn events should surface for an inject made while inactive"
        );
        assert!(sink.frames().is_empty(), "no TTS audio should reach the sink");

        engine.shutdown().expect("clean shutdown");
    }

    /// `speak_text` synthesises through the TTS path without
    /// involving the LLM. No SentenceBoundary surfaces (we bypassed
    /// the LLM), but TTS audio reaches the sink and a
    /// `TtsSynthesisStarted` event fires with the literal text we
    /// asked for. Works regardless of whether `start_conversation`
    /// has been called — TTS preview is meant to be usable from a
    /// "test this voice" UI without committing to a conversation.
    #[tokio::test(flavor = "current_thread")]
    async fn speak_text_synthesises_without_llm() {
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
        .with_manual_start()
        .run(NoOpHandler)
        .expect("engine starts");

        let mut events = engine.subscribe();
        engine
            .speak_text("hello, this is how I sound".to_string())
            .await
            .expect("speak_text accepted");

        // Wait for the synth-started event with the matching text.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        let mut saw_synth_started = false;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, events.recv()).await {
                Ok(Ok(EngineEvent::TtsSynthesisStarted { sentence, .. })) => {
                    assert_eq!(sentence, "hello, this is how I sound");
                    saw_synth_started = true;
                    break;
                }
                Ok(Ok(_)) => {}
                _ => break,
            }
        }
        assert!(saw_synth_started, "TtsSynthesisStarted should fire");

        for _ in 0..40 {
            if !sink.frames().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(!sink.frames().is_empty(), "speak_text audio never reached the sink");

        engine.shutdown().expect("clean shutdown");
    }

    /// `inject_user_text` after `start_conversation` runs the same
    /// LLM → TTS path a real STT-final would: a sentence event surfaces
    /// and TTS audio reaches the sink.
    #[tokio::test(flavor = "current_thread")]
    async fn inject_user_text_runs_llm_and_emits_tts_when_active() {
        let (source, _feed) = ChannelSource::new(16_000);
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
        .with_manual_start()
        .run(SharedHandler(observed.clone()))
        .expect("engine starts");

        engine.start_conversation().await.expect("start");
        engine
            .inject_user_text("the user pats your head".to_string())
            .await
            .expect("inject command accepted");

        // Wait for the sentence-level handler callback (mirrors the
        // pattern in engine_runs_headlessly_with_custom_source_and_sink:
        // the CannedLlm always emits a single SentenceBoundary).
        for _ in 0..80 {
            if !observed.sentences.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            observed.sentences.lock().unwrap().as_slice(),
            &["Hello.".to_string()],
            "inject should produce the same sentence a real STT-final would"
        );
        // No SpeechStarted/Ended — the inject path bypasses VAD.
        assert_eq!(observed.speech_started.load(AtomicOrdering::Relaxed), 0);
        assert_eq!(observed.speech_ended.load(AtomicOrdering::Relaxed), 0);

        // And TTS audio should have reached the sink.
        for _ in 0..40 {
            if !sink.frames().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(!sink.frames().is_empty(), "TTS audio never reached the sink after inject");

        engine.shutdown().expect("clean shutdown");
    }

    // ---- SynthTextProcessor hook -----------------------------------

    /// With no processor installed the LlmSentence text reaches the
    /// handler unchanged — the engine's pipeline is pass-through by
    /// default.
    #[tokio::test(flavor = "current_thread")]
    async fn no_processor_passes_text_through_unchanged() {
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

        let f = AudioFrame::new_mono(vec![0.0; 512], 16_000);
        feed.push(f.clone()).await.unwrap();
        feed.push(f).await.unwrap();
        for _ in 0..80 {
            if !observed.sentences.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            observed.sentences.lock().unwrap().as_slice(),
            &["Hello.".to_string()],
            "default pipeline should pass LlmSentence text through unchanged",
        );
        engine.shutdown().expect("clean shutdown");
    }

    /// A rewrite processor (e.g. `<x>` → `[x]`) sees and transforms
    /// the LlmSentence text. Both the handler hook and the broadcast
    /// surface the SAME post-processed string — that's the whole
    /// point of running the hook in the router rather than only on
    /// the synth path.
    #[tokio::test(flavor = "current_thread")]
    async fn rewrite_processor_transforms_text_for_handler_and_broadcast() {
        // CannedLlm emits `Hello.` — rewrite the period to a `!` so
        // the difference is observable end-to-end without faking new
        // events. Equivalent in shape to a `<…>` → `[…]` rewrite or
        // a markdown-stripping pass.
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
        .with_synth_text_processor(|t: String, _ctx: ProcessorCtx<'_>| t.replace('.', "!"))
        .run(SharedHandler(observed.clone()))
        .expect("engine starts");

        let mut events = engine.subscribe();

        let f = AudioFrame::new_mono(vec![0.0; 512], 16_000);
        feed.push(f.clone()).await.unwrap();
        feed.push(f).await.unwrap();

        for _ in 0..80 {
            if !observed.sentences.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            observed.sentences.lock().unwrap().as_slice(),
            &["Hello!".to_string()],
            "handler must see the post-processed text",
        );

        // Broadcast LlmSentence sees the same transformed text.
        let deadline = tokio::time::Instant::now() + Duration::from_millis(500);
        let mut saw_broadcast = false;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, events.recv()).await {
                Ok(Ok(EngineEvent::LlmSentence { text, .. })) => {
                    assert_eq!(
                        text, "Hello!",
                        "broadcast LlmSentence must carry the processed text",
                    );
                    saw_broadcast = true;
                    break;
                }
                Ok(Ok(_)) => {}
                _ => break,
            }
        }
        assert!(saw_broadcast, "expected broadcast LlmSentence not seen");

        engine.shutdown().expect("clean shutdown");
    }

    /// A processor that wants to fire avatar events does so via
    /// `ctx.broadcast` — recreates the deleted "auto-fire EmotionCue"
    /// behaviour entirely from the embedder side, no core changes.
    #[tokio::test(flavor = "current_thread")]
    async fn processor_can_emit_emotion_cue_events() {
        use crate::engine::cue_parser::split_cues;

        // Force CannedLlm to emit a cue-bearing sentence by wrapping
        // it. We can't change the canned text without invasive
        // surgery; instead, the processor injects `(sigh)` into the
        // text BEFORE its own parse-and-strip pass — verifies the
        // (parse → emit → return-cleaned) flow voxmochi will use.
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
        .with_synth_text_processor(|text: String, ctx: ProcessorCtx<'_>| {
            let injected = format!("(sigh) {text}");
            let (cues, cleaned) = split_cues(&injected);
            for tag in cues {
                let _ = ctx.broadcast.send(EngineEvent::EmotionCue {
                    tag,
                    turn_id: ctx.turn_id,
                    at: Instant::now().into(),
                });
            }
            cleaned
        })
        .run(NoOpHandler)
        .expect("engine starts");

        let mut events = engine.subscribe();
        let f = AudioFrame::new_mono(vec![0.0; 512], 16_000);
        feed.push(f.clone()).await.unwrap();
        feed.push(f).await.unwrap();

        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        let mut saw_cue = false;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, events.recv()).await {
                Ok(Ok(EngineEvent::EmotionCue { tag, .. })) => {
                    assert_eq!(tag, "sigh");
                    saw_cue = true;
                    break;
                }
                Ok(Ok(_)) => {}
                _ => break,
            }
        }
        assert!(
            saw_cue,
            "processor should have emitted an EmotionCue via ctx.broadcast",
        );

        engine.shutdown().expect("clean shutdown");
    }
}
