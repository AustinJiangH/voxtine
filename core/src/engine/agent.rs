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
    PlaybackConfig, Resampler,
};
use crate::media::AudioFrame;
use crate::engine::direct::{AgentHandler, RunningEngine, RunningEngineCore};
use crate::engine::pipeline::agent::BrainPipeline;
use crate::engine::pipeline::direct::PipelineEvent;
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

    pub fn run<H: AgentHandler>(self, handler: H) -> Result<RunningEngine> {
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

        // TTS worker — identical to Direct mode.
        let (synth_tx, mut synth_rx) = mpsc::channel::<(String, u64)>(32);
        let synth_sink = Arc::clone(&sink);
        let synth_barge = barge.clone();
        let synth_broadcast = broadcast_tx.clone();
        let mut tts = self.tts;
        let tts_task = tokio::spawn(async move {
            while let Some((text, turn_id)) = synth_rx.recv().await {
                if synth_barge.generation() != turn_id {
                    continue;
                }
                let _ = synth_broadcast.send(EngineEvent::TtsSynthesisStarted {
                    turn_id,
                    sentence: text.clone(),
                    at: Instant::now().into(),
                });
                let barge_for_emit = synth_barge.clone();
                let sink_for_emit = Arc::clone(&synth_sink);
                let broadcast_for_emit = synth_broadcast.clone();
                let mut chunks = 0usize;
                // Stateful rate-adaptation between TTS native rate
                // (e.g. 22050 Hz for Piper) and the playback sink
                // (e.g. 48000 Hz for the cpal default). See
                // engine/direct.rs::TTS task for the rationale.
                let sink_rate = sink_for_emit.sample_rate();
                let mut resampler: Option<(u32, Resampler)> = None;
                let synth_result = tts.synthesize_stream(&text, &mut |frame| {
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
                        log::warn!("tts frame rejected: {e}");
                        return false;
                    }
                    chunks += 1;
                    let _ = broadcast_for_emit.send(EngineEvent::TtsChunkReady {
                        turn_id,
                        samples: pushed_samples,
                        duration_ms: pushed_duration_ms,
                        at: Instant::now().into(),
                    });
                    true
                });
                // Drain the filter delay line at EOS.
                if let Some((_, mut rs)) = resampler {
                    let tail = rs.flush();
                    if !tail.is_empty() && barge_for_emit.generation() == turn_id {
                        let tail_frame = AudioFrame::new_mono(tail, sink_rate);
                        let _ = sink_for_emit.push_frame(&tail_frame);
                    }
                }
                match synth_result {
                    Ok(()) if chunks > 0 => {
                        let _ = synth_broadcast.send(EngineEvent::TtsSentenceCompleted {
                            turn_id,
                            at: Instant::now().into(),
                        });
                    }
                    Ok(()) => {}
                    Err(e) => log::warn!("tts synth failed: {e}"),
                }
            }
        });

        // Event consumer: broadcast + handler dispatch. Brain mode has
        // no AgentContext/tool-dispatch path, so on_tool_call is
        // dispatched but without a context (handlers that need one
        // should be in Direct mode).
        let mut handler = handler;
        let event_broadcast = broadcast_tx.clone();
        let event_task = tokio::spawn(async move {
            let mut rx = event_rx;
            while let Some(ev) = rx.recv().await {
                if let PipelineEvent::LlmSentence {
                    ref text, turn_id, ..
                } = ev
                {
                    if synth_tx.send((text.clone(), turn_id)).await.is_err() {
                        break;
                    }
                }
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
                    PipelineEvent::LlmToolCall { .. } => {
                        // Brain mode: brains handle tools inline.
                        // Event still fires on the broadcast for
                        // observability.
                    }
                    PipelineEvent::LlmFinished { .. } => {}
                    PipelineEvent::TurnMetrics(m) => handler.on_turn_metrics(m),
                }
                let _ = event_broadcast.send(EngineEvent::from(ev));
            }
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
            tts_task,
            // Brain mode keeps the legacy single-task TTS path
            // (sync synthesis directly to sink). Pipelined
            // synth/playback split lives in Direct mode only for now.
            tts_synth_task: None,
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
            // Greeting isn't wired for Agent mode in M1. The brain
            // TTS channel has a different shape (`(String, u64)`)
            // than Direct mode's `SynthRequest`; unifying is a
            // small follow-up once the filler-audio orchestrator
            // lands in Agent mode too.
            greeting: None,
            greeting_audio: Vec::new(),
            synth_tx: None,
            // Filler ships Direct-mode-only in this pass; Agent-mode
            // parity lands alongside the greeting unification above.
            filler_task: None,
            // Same Direct-mode-only story as the filler / greeting.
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
