//! Engine facade — declarative assembly of pipeline + I/O + TTS.
//!
//! The four inference stages (VAD / STT / LLM / TTS) are generic
//! parameters. Audio I/O — the capture source and playback sink — flows
//! through `Box<dyn AudioSource>` and `Arc<dyn AudioSink>`, so the same
//! engine drives a CPAL mic/speakers pair today, a Twilio ConversationRelay
//! pair tomorrow, and a pair of test harness stubs in CI. The convenience
//! `cpal_defaults()` wires up the CPAL pair and handles the keep-alive
//! dance for the playback stream.

use crate::audio::vad::VadProvider;
use crate::audio::{
    AudioDriverConfig, AudioSink, AudioSource, BargeInController, CpalAudioSource,
    CpalPlaybackSink, Flushable, PlaybackConfig,
};
use crate::event::EngineEvent;
use crate::inference::llm::{LlmProvider, ToolCall};
use crate::inference::stt::SttProvider;
use crate::inference::tts::TtsProvider;
use crate::pipeline::{Pipeline, PipelineEvent, TurnMetrics};
use anyhow::{anyhow, Result};
use std::any::Any;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{broadcast, mpsc};
use tokio::task::JoinHandle;

/// Capacity of the event broadcast channel. Subscribers that fall
/// further behind than this drop intermediate events with `Lagged` —
/// fine for high-rate signals (SpeechProbability) where only the
/// latest value matters; consumers that need every event should keep
/// up or use a dedicated mpsc bridge.
const EVENT_BROADCAST_CAPACITY: usize = 256;

/// Observational hooks fired as the pipeline processes a conversation.
pub trait AgentHandler: Send + 'static {
    fn on_speech_started(&mut self) {}
    fn on_speech_ended(&mut self) {}
    fn on_partial_transcript(&mut self, _text: &str) {}
    fn on_final_transcript(&mut self, _text: &str) {}
    fn on_token(&mut self, _text: &str) {}
    fn on_sentence(&mut self, _text: &str) {}
    /// LLM is requesting a tool be invoked. The engine doesn't yet
    /// dispatch tools (the planned `AgentContext` extension closes that
    /// loop); this hook lets handlers observe call requests today and
    /// gives the SDK a place to plug into.
    fn on_tool_call(&mut self, _call: &ToolCall) {}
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
        }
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

    pub fn cpal(
        mut self,
        capture: AudioDriverConfig,
        playback: PlaybackConfig,
    ) -> Result<Self> {
        let source = CpalAudioSource::new(capture)?;
        let sink = CpalPlaybackSink::new(playback)?;
        let handle = sink.handle();
        self.source = Some(Box::new(source));
        self.sink = Some(Arc::new(handle));
        self.keep_alive.push(Box::new(sink));
        Ok(self)
    }

    /// Build and start the engine.
    pub fn run<H: AgentHandler>(self, handler: H) -> Result<RunningEngine> {
        let mut source = self
            .source
            .ok_or_else(|| anyhow!("EngineBuilder requires an audio source — call cpal_defaults() or with_source()"))?;
        let sink = self
            .sink
            .ok_or_else(|| anyhow!("EngineBuilder requires an audio sink — call cpal_defaults() or with_sink()"))?;

        log::info!(
            "engine: capture {} Hz | playback {} Hz × {} ch",
            source.sample_rate(),
            sink.sample_rate(),
            sink.channels(),
        );

        let (event_tx, event_rx) = mpsc::channel::<PipelineEvent>(128);
        let (broadcast_tx, _) = broadcast::channel::<EngineEvent>(EVENT_BROADCAST_CAPACITY);
        let pipeline = Pipeline::new(self.vad, self.stt, self.llm, event_tx);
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
                let mut chunks_emitted = 0usize;
                let synth_result = tts.synthesize_stream(&req.text, &mut |frame| {
                    if barge_for_emit.generation() != turn_id {
                        return false;
                    }
                    if let Err(e) = sink_for_emit.push_frame(&frame) {
                        log::warn!("tts frame rejected by sink: {e}");
                        return false;
                    }
                    chunks_emitted += 1;
                    let _ = broadcast_for_emit.send(EngineEvent::TtsChunkReady {
                        turn_id,
                        samples: frame.samples.len(),
                        duration_ms: frame.duration().as_millis() as u32,
                        at: Instant::now(),
                    });
                    true
                });
                match synth_result {
                    Ok(()) if chunks_emitted > 0 => {
                        let _ = synth_broadcast.send(EngineEvent::TtsSentenceCompleted {
                            turn_id,
                            at: Instant::now(),
                        });
                    }
                    Ok(()) => {
                        // No chunks emitted — barge-in landed before
                        // the first chunk. Nothing to "complete".
                    }
                    Err(e) => log::warn!("tts synth failed: {e}"),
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
        let event_task = tokio::spawn(async move {
            let mut rx = event_rx;
            while let Some(ev) = rx.recv().await {
                // Mirror the LlmSentence text into a SynthRequest before
                // we move `text` into broadcast/handler dispatch below.
                if let PipelineEvent::LlmSentence { ref text, turn_id, .. } = ev {
                    if synth_tx
                        .send(SynthRequest { text: text.clone(), turn_id })
                        .await
                        .is_err()
                    {
                        break;
                    }
                }

                // Handler dispatch. Runs against the live PipelineEvent
                // before it's converted, so handler hooks see the same
                // shape they always did. Probability stream isn't
                // surfaced through AgentHandler — frontends that want
                // it should subscribe to the broadcast.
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
                    PipelineEvent::LlmToolCall { call, .. } => handler.on_tool_call(call),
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

        Ok(RunningEngine {
            source,
            _sink: sink,
            _keep_alive: self.keep_alive,
            pipeline_task,
            event_task,
            tts_task,
            barge,
            event_broadcast: broadcast_tx,
        })
    }
}

/// Work item handed from the event consumer to the TTS worker.
struct SynthRequest {
    text: String,
    turn_id: u64,
}

/// Handle to a live engine.
pub struct RunningEngine {
    source: Box<dyn AudioSource>,
    _sink: Arc<dyn AudioSink>,
    _keep_alive: Vec<Box<dyn Any>>,
    pipeline_task: JoinHandle<Result<()>>,
    event_task: JoinHandle<()>,
    tts_task: JoinHandle<()>,
    barge: BargeInController,
    event_broadcast: broadcast::Sender<EngineEvent>,
}

impl RunningEngine {
    /// Shared barge-in controller — register extra `Flushable`s or
    /// trigger a manual barge-in from code.
    pub fn barge_in(&self) -> BargeInController {
        self.barge.clone()
    }

    /// Subscribe to the engine's event stream. Multiple subscribers
    /// are supported (Tauri bridge, logger, metrics exporter, your own
    /// handler). A subscriber that lags behind by more than
    /// `EVENT_BROADCAST_CAPACITY` events will see `RecvError::Lagged`
    /// — appropriate for high-rate signals like `SpeechProbability`
    /// where only the latest value matters.
    pub fn subscribe(&self) -> broadcast::Receiver<EngineEvent> {
        self.event_broadcast.subscribe()
    }

    /// Await the pipeline task until the audio channel closes.
    pub async fn wait(self) -> Result<()> {
        let pipeline_result = self.pipeline_task.await;
        let _ = self.event_broadcast.send(EngineEvent::EngineStopped {
            at: Instant::now(),
        });
        self.event_task.abort();
        self.tts_task.abort();
        pipeline_result.map_err(anyhow::Error::from)?
    }

    /// Stop capture and abort background tasks. Returns immediately.
    pub fn shutdown(mut self) -> Result<()> {
        self.source.stop()?;
        let _ = self.event_broadcast.send(EngineEvent::EngineStopped {
            at: Instant::now(),
        });
        self.pipeline_task.abort();
        self.event_task.abort();
        self.tts_task.abort();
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
            let state = if self.flip { VadState::Speech } else { VadState::Silence };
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
                tx.send(LlmEvent::Token(TokenFrame::now("Hello"))).await.ok();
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
        assert_eq!(observed.finals.lock().unwrap().as_slice(), &["hi.".to_string()]);
        assert_eq!(observed.sentences.lock().unwrap().as_slice(), &["Hello.".to_string()]);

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

    /// Mock LLM that emits a single tool call followed by Finished.
    /// Used to validate the tool-call surface end-to-end.
    struct ToolCallingLlm;
    impl LlmProvider for ToolCallingLlm {
        fn capabilities(&self) -> crate::inference::llm::Capabilities {
            crate::inference::llm::Capabilities {
                backend: "tool-calling-mock",
                model_name: "ToolCallingLlm".into(),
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
            tokio::spawn(async move {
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
            });
            Ok(())
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tool_calls_reach_handler_and_broadcast_subscriber() {
        use std::sync::Mutex as StdMutex;

        #[derive(Default)]
        struct ToolHandler {
            calls: Arc<StdMutex<Vec<(String, String, String)>>>,
        }
        impl AgentHandler for ToolHandler {
            fn on_tool_call(&mut self, call: &crate::inference::llm::ToolCall) {
                self.calls.lock().unwrap().push((
                    call.call_id.clone(),
                    call.name.clone(),
                    call.arguments.clone(),
                ));
            }
        }

        let calls = Arc::new(StdMutex::new(Vec::new()));
        let handler = ToolHandler { calls: calls.clone() };

        let (source, feed) = ChannelSource::new(16_000);
        let sink = Arc::new(CapturingSink::new(16_000, 1));

        let engine = EngineBuilder::new(
            ToggleVad { flip: false },
            CannedStt,
            ToolCallingLlm,
            SineToneTts::new(16_000),
        )
        .with_source(source)
        .with_sink(sink.clone() as Arc<dyn AudioSink>)
        .run(handler)
        .expect("engine starts");

        let mut events = engine.subscribe();

        let f = AudioFrame::new_mono(vec![0.0; 512], 16_000);
        feed.push(f.clone()).await.unwrap();
        feed.push(f).await.unwrap();

        // Wait for the broadcast LlmToolCall.
        let deadline = tokio::time::Instant::now() + Duration::from_millis(400);
        let mut saw_tool_call = false;
        let mut saw_finished_with_toolcall_reason = false;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, events.recv()).await {
                Ok(Ok(EngineEvent::LlmToolCall { call, .. })) => {
                    assert_eq!(call.call_id, "call_42");
                    assert_eq!(call.name, "get_weather");
                    assert!(call.arguments.contains("Toronto"));
                    saw_tool_call = true;
                }
                Ok(Ok(EngineEvent::LlmFinished { reason, .. })) => {
                    if matches!(reason, crate::inference::llm::FinishReason::ToolCall) {
                        saw_finished_with_toolcall_reason = true;
                    }
                }
                Ok(Ok(_)) => {}
                _ => break,
            }
        }
        assert!(saw_tool_call, "broadcast missed LlmToolCall");
        assert!(saw_finished_with_toolcall_reason,
                "Finished should carry FinishReason::ToolCall");

        // Handler hook fires too.
        let observed = calls.lock().unwrap();
        assert_eq!(observed.len(), 1);
        assert_eq!(observed[0].0, "call_42");
        assert_eq!(observed[0].1, "get_weather");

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
        assert!(probabilities.len() >= 3,
                "expected ≥3 SpeechProbability events, got {}",
                probabilities.len());
        for p in &probabilities {
            assert!((0.0..=1.0).contains(p), "probability out of range: {}", p);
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
                Ok(Ok(EngineEvent::TtsChunkReady { samples, duration_ms, .. })) => {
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
        assert!(chunks >= 3, "expected ≥3 chunk events, got {}", chunks);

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
                ev = a.recv() => match ev {
                    Ok(_) => a_count += 1,
                    Err(_) => {}
                },
                ev = b.recv() => match ev {
                    Ok(_) => b_count += 1,
                    Err(_) => {}
                },
                _ = tokio::time::sleep(remaining) => break,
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
}
