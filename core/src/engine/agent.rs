//! Agent-mode `EngineBuilder`.
//!
//! Parallel to `engine::EngineBuilder` but wires a `Brain` into the
//! `BrainPipeline` instead of an `LlmProvider` into the main
//! `Pipeline`. Shares the audio I/O, event broadcast, TTS worker, and
//! `AgentHandler` dispatch machinery — the only divergence is what
//! drives response generation.

use crate::audio::vad::VadProvider;
use crate::audio::{
    AudioDriverConfig, AudioSink, AudioSource, CpalAudioSource, CpalPlaybackSink, Flushable,
    PlaybackConfig,
};
use crate::engine::direct::{AgentHandler, RunningEngine, RunningEngineCore};
use crate::engine::event_router;
use crate::engine::pipeline::agent::BrainPipeline;
use crate::engine::pipeline::direct::PipelineEvent;
use crate::engine::synth_worker;
use crate::event::EngineEvent;
use crate::inference::brain::Brain;
use crate::inference::traits::SttProvider;
use crate::inference::traits::TtsProvider;
use anyhow::{anyhow, Result};
use std::any::Any;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{broadcast, mpsc};
use tokio::task::JoinHandle;

const EVENT_BROADCAST_CAPACITY: usize = 256;

pub struct BrainEngineBuilder<V, S, B, T>
where
    V: VadProvider + Send + 'static,
    S: SttProvider + Send + 'static,
    B: Brain + Send + 'static,
    T: TtsProvider + Send + 'static,
{
    vad: V,
    stt: S,
    brain: B,
    tts: T,
    source: Option<Box<dyn AudioSource>>,
    sink: Option<Arc<dyn AudioSink>>,
    keep_alive: Vec<Box<dyn Any>>,
    /// Greeting to speak on every `start_conversation` call. Default
    /// disabled. See `crate::audio::voice_ux::greeting` for the config
    /// shape — symmetric with Direct mode (Phase C of the engine
    /// unification refactor).
    greeting: crate::audio::GreetingConfig,
}

impl<V, S, B, T> BrainEngineBuilder<V, S, B, T>
where
    V: VadProvider + Send + 'static,
    S: SttProvider + Send + 'static,
    B: Brain + Send + 'static,
    T: TtsProvider + Send + 'static,
{
    pub fn new(vad: V, stt: S, brain: B, tts: T) -> Self {
        Self {
            vad,
            stt,
            brain,
            tts,
            source: None,
            sink: None,
            keep_alive: Vec::new(),
            greeting: crate::audio::GreetingConfig::default(),
        }
    }

    pub fn with_source<A: AudioSource>(mut self, source: A) -> Self {
        self.source = Some(Box::new(source));
        self
    }

    pub fn with_sink(mut self, sink: Arc<dyn AudioSink>) -> Self {
        self.sink = Some(sink);
        self
    }

    pub fn keep_alive<K: 'static>(mut self, value: K) -> Self {
        self.keep_alive.push(Box::new(value));
        self
    }

    /// Set a greeting to play at every `start_conversation` call.
    /// Routes through the same TTS worker + sink as any other
    /// assistant audio, so barge-in cancels it cleanly. See
    /// [`crate::audio::GreetingConfig`] for the shape — text / text
    /// variants / pre-recorded audio file / programmatic custom.
    /// Default is [`crate::audio::GreetingSource::Disabled`] (silent
    /// startup). Symmetric with `EngineBuilder::with_greeting` in
    /// Direct mode.
    pub fn with_greeting(mut self, greeting: crate::audio::GreetingConfig) -> Self {
        self.greeting = greeting;
        self
    }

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

    pub fn run<H: AgentHandler>(mut self, handler: H) -> Result<RunningEngine> {
        let mut source = self.source.ok_or_else(|| {
            anyhow!(
                "BrainEngineBuilder requires an audio source — call cpal_defaults() or with_source()"
            )
        })?;
        let sink = self.sink.ok_or_else(|| {
            anyhow!(
                "BrainEngineBuilder requires an audio sink — call cpal_defaults() or with_sink()"
            )
        })?;

        log::info!(
            "brain engine: capture {} Hz | playback {} Hz × {} ch",
            source.sample_rate(),
            sink.sample_rate(),
            sink.channels()
        );

        let (event_tx, event_rx) = mpsc::channel::<PipelineEvent>(128);
        let (broadcast_tx, _) = broadcast::channel::<EngineEvent>(EVENT_BROADCAST_CAPACITY);

        let pipeline = BrainPipeline::new(self.vad, self.stt, self.brain, event_tx);
        let barge = pipeline.barge_in();
        barge.register_flushable(Arc::clone(&sink) as Arc<dyn Flushable>);

        let _ = broadcast_tx.send(EngineEvent::EngineStarted { at: Instant::now().into() });

        // --- Greeting prerender ----------------------------------
        // Lifted from Direct via `engine::voice_ux::greeting` so both
        // engines warm the greeting cache the same way (Phase C of
        // the engine unification refactor). MUST happen before
        // `self.tts` moves into the synth worker below.
        let greeting_audio = crate::engine::voice_ux::greeting::prerender_if_enabled(
            &self.greeting,
            &mut self.tts,
            sink.sample_rate(),
        );

        // TTS worker — shared with Direct mode via `engine::synth_worker`.
        // Both engines now use the same pipelined synth + playback split
        // (Phase A of the engine unification refactor); the worker
        // returns `synth_tx` for the event consumer to forward
        // `LlmSentence`s into.
        let synth_worker::SynthWorkerHandle {
            synth_tx,
            synth_task,
            playback_task,
        } = synth_worker::spawn(self.tts, Arc::clone(&sink), barge.clone(), broadcast_tx.clone());
        let synth_tx_for_core = synth_tx.clone();

        // Event consumer: broadcast + handler dispatch. Lifted into
        // `engine::event_router` so Direct + Agent share a single
        // implementation (Phase B of the engine unification refactor).
        // Brain mode has no AgentContext/tool-dispatch path; the
        // shared router treats `LlmToolCall` as observability-only,
        // which matches both engines' behaviour.
        //
        // NOTE: this also flips Agent's TTS forwarding from
        // `synth_tx.send().await` (the old inline implementation) to
        // the router's `try_send` — matching Direct's backpressure
        // semantics. A full TTS queue now drops the sentence with a
        // warn instead of wedging the event loop. See
        // `event_router::spawn` for the full rationale.
        let event_task = event_router::spawn(event_router::EventRouterConfig {
            event_rx,
            broadcast_tx: broadcast_tx.clone(),
            synth_tx,
            handler,
        });

        let (audio_tx, audio_rx) = mpsc::channel(64);
        source.start(audio_tx)?;

        let pipeline_task: JoinHandle<Result<()>> = tokio::spawn(pipeline.run_loop(audio_rx));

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
            // Agent mode doesn't wire the conversation control channel
            // yet — brains manage their own history externally and
            // don't go through `Pipeline::history`. Adding it is a
            // separate follow-up (the BrainPipeline would need its own
            // hook for "drop whatever the brain remembers"), tracked
            // with [[2026-04-23 Module Layout]].
            conv_cmd_tx: None,
            // Brain mode doesn't integrate MCP in M1 — brains own
            // their tools. The in-process MCP server adapter (deferred
            // future work) will make this symmetric with Direct mode.
            #[cfg(feature = "mcp")]
            mcp_registry: None,
            #[cfg(feature = "mcp")]
            mcp_forwarder_task: None,
            // Greeting wired in Phase C of the engine unification
            // refactor — both engines share the prerender helper in
            // `engine::voice_ux::greeting` and the runtime-side
            // playback in `RunningEngine::play_greeting_if_configured`
            // already lives on the shared `RunningEngineCore`.
            // `synth_tx` is plumbed so the greeting can route through
            // the same TTS worker that handles assistant sentences.
            //
            // Filler + thinking-sound for Agent mode are Phase D.
            greeting: if self.greeting.is_enabled() {
                Some(self.greeting)
            } else {
                None
            },
            greeting_audio,
            synth_tx: Some(synth_tx_for_core),
            filler_task: None,
            thinking_sound_task: None,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::test_support::{CapturingSink, ChannelSource};
    use crate::audio::vad::{VadDecision, VadProvider, VadState};
    use crate::engine::direct::NoOpHandler;
    use crate::inference::traits::{SttProvider, Transcript};
    use crate::inference::traits::SineToneTts;
    use crate::media::AudioFrame;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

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
            Ok(VadDecision::new(state, if self.flip { 1.0 } else { 0.0 }))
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

    /// Custom Agent-mode brain that yields a canned filler + a canned
    /// answer, ignoring the user text. Demonstrates the Agent-mode
    /// pattern end-to-end: multiple yields per turn, engine speaks
    /// whatever comes out.
    struct FillerThenAnswerBrain;
    impl Brain for FillerThenAnswerBrain {
        fn respond(
            &mut self,
            _user_text: String,
            tx: mpsc::Sender<String>,
            _abort: Arc<AtomicBool>,
        ) -> Result<()> {
            tokio::spawn(async move {
                let _ = tx.send("Let me think.".into()).await;
                let _ = tx.send(" It's 65 degrees.".into()).await;
            });
            Ok(())
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn brain_engine_runs_full_turn_headlessly() {
        let (source, feed) = ChannelSource::new(16_000);
        let sink = Arc::new(CapturingSink::new(16_000, 1));

        let engine = BrainEngineBuilder::new(
            ToggleVad { flip: false },
            CannedStt,
            FillerThenAnswerBrain,
            SineToneTts::new(16_000),
        )
        .with_source(source)
        .with_sink(sink.clone() as Arc<dyn AudioSink>)
        .run(NoOpHandler)
        .expect("engine starts");

        let mut events = engine.subscribe();
        let f = AudioFrame::new_mono(vec![0.0; 512], 16_000);
        feed.push(f.clone()).await.unwrap();
        feed.push(f).await.unwrap();

        let deadline = tokio::time::Instant::now() + Duration::from_millis(400);
        let mut saw_speech_started = false;
        let mut saw_final = false;
        let mut saw_token = false;
        let mut saw_sentence = false;
        let mut saw_metrics = false;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, events.recv()).await {
                Ok(Ok(EngineEvent::SpeechStarted { .. })) => saw_speech_started = true,
                Ok(Ok(EngineEvent::FinalTranscript { text, .. })) => {
                    assert_eq!(text, "hello");
                    saw_final = true;
                }
                Ok(Ok(EngineEvent::LlmToken { text, .. })) => {
                    if !text.is_empty() {
                        saw_token = true;
                    }
                }
                Ok(Ok(EngineEvent::LlmSentence { .. })) => saw_sentence = true,
                Ok(Ok(EngineEvent::TurnMetrics(_))) => {
                    saw_metrics = true;
                    break;
                }
                Ok(Ok(_)) => {}
                _ => break,
            }
        }
        assert!(saw_speech_started);
        assert!(saw_final);
        assert!(saw_token, "brain chunks should surface as LlmToken events");
        assert!(
            saw_sentence,
            "SentenceAccumulator should emit at least one LlmSentence"
        );
        assert!(saw_metrics);

        engine.shutdown().expect("clean shutdown");
    }
}
