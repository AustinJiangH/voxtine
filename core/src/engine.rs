//! Engine facade — declarative assembly of pipeline + playback + TTS.
//!
//! The Python SDK and Tauri GUI both expect an `Engine(config).start(handler)`
//! surface. The `EngineBuilder` below is the Rust-side equivalent: it takes
//! provider instances declaratively, wires up the audio source, pipeline,
//! TTS synth, and playback sink, and returns a `RunningEngine` handle.
//!
//! The handler (`AgentHandler`) is observational for now. Tool calls,
//! "speak this instead" overrides, and filler-audio timeouts slot in
//! later — those need a shared `EngineContext` handle that isn't in
//! scope of this foundation PR.

use crate::audio::vad::VadProvider;
use crate::audio::{
    create_audio_source, AudioDriverConfig, AudioSource, BargeInController, CpalAudioSource,
    CpalPlaybackSink, Flushable, PlaybackConfig,
};
use crate::inference::llm::LlmProvider;
use crate::inference::stt::SttProvider;
use crate::inference::tts::TtsProvider;
use crate::pipeline::{Pipeline, PipelineEvent, TurnMetrics};
use anyhow::Result;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

/// Observational hooks fired as the pipeline processes a conversation.
///
/// Every method is optional (defaulted to a no-op), so implementors only
/// override what they care about. The Python SDK's `AgentProtocol` and
/// Tauri GUI bridge are both thin adapters over this trait.
pub trait AgentHandler: Send + 'static {
    fn on_speech_started(&mut self) {}
    fn on_speech_ended(&mut self) {}
    fn on_partial_transcript(&mut self, _text: &str) {}
    fn on_final_transcript(&mut self, _text: &str) {}
    fn on_token(&mut self, _text: &str) {}
    fn on_sentence(&mut self, _text: &str) {}
    fn on_turn_metrics(&mut self, _metrics: &TurnMetrics) {}
}

/// Default handler: does nothing. Useful for smoke tests.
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
    capture: AudioDriverConfig,
    playback: PlaybackConfig,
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
            capture: AudioDriverConfig::default(),
            playback: PlaybackConfig::default(),
        }
    }

    pub fn with_capture(mut self, cfg: AudioDriverConfig) -> Self {
        self.capture = cfg;
        self
    }

    pub fn with_playback(mut self, cfg: PlaybackConfig) -> Self {
        self.playback = cfg;
        self
    }

    /// Construct the audio source, playback sink, pipeline, and event
    /// consumer; start the capture stream; return a `RunningEngine` to
    /// the caller.
    ///
    /// The audio source and playback sink are held inside
    /// `RunningEngine`. They own `cpal::Stream`s that are `!Send` on
    /// Windows, so `RunningEngine` is `!Send`. Awaiting `wait()` from
    /// `#[tokio::main]`'s main future is fine (main runs on one thread
    /// via `block_on`); spawning it on a multi-thread worker would not
    /// compile, which is correct — the audio streams must stay on one
    /// thread.
    pub fn run<H: AgentHandler>(self, handler: H) -> Result<RunningEngine> {
        let (mut source, audio_rx) = create_audio_source(self.capture)?;
        let playback = CpalPlaybackSink::new(self.playback)?;
        let playback_handle = playback.handle();

        log::info!(
            "engine: capture {} Hz (device {} ch) → mono | playback {} Hz × {} ch",
            source.sample_rate(),
            source.device_channels(),
            playback.sample_rate(),
            playback.channels()
        );

        let (event_tx, event_rx) = mpsc::channel::<PipelineEvent>(128);
        let pipeline = Pipeline::new(self.vad, self.stt, self.llm, event_tx);
        let barge = pipeline.barge_in();
        barge.register_flushable(Arc::new(playback_handle.clone()) as Arc<dyn Flushable>);

        let tts_playback_handle = playback_handle.clone();
        let mut tts = self.tts;
        let mut handler = handler;
        let event_task = tokio::spawn(async move {
            let mut rx = event_rx;
            while let Some(ev) = rx.recv().await {
                match ev {
                    PipelineEvent::SpeechStarted { .. } => handler.on_speech_started(),
                    PipelineEvent::SpeechEnded { .. } => handler.on_speech_ended(),
                    PipelineEvent::PartialTranscript { text, .. } => {
                        handler.on_partial_transcript(&text);
                    }
                    PipelineEvent::FinalTranscript { text, .. } => {
                        handler.on_final_transcript(&text);
                    }
                    PipelineEvent::LlmToken { text, .. } => handler.on_token(&text),
                    PipelineEvent::LlmSentence { text, .. } => {
                        handler.on_sentence(&text);
                        match tts.synthesize(&text) {
                            Ok(frame) => {
                                if let Err(e) = tts_playback_handle.push_frame(&frame) {
                                    log::warn!(
                                        "tts frame at {} Hz didn't match playback sink; drop: {e}",
                                        frame.sample_rate
                                    );
                                }
                            }
                            Err(e) => log::warn!("tts synth failed: {e}"),
                        }
                    }
                    PipelineEvent::LlmFinished { .. } => {}
                    PipelineEvent::TurnMetrics(m) => handler.on_turn_metrics(&m),
                }
            }
        });

        source.start_capture()?;

        let pipeline_task: JoinHandle<Result<()>> = tokio::spawn(pipeline.run_loop(audio_rx));

        Ok(RunningEngine {
            _source: source,
            _playback: playback,
            pipeline_task,
            event_task,
            barge,
        })
    }
}

/// Handle to a live engine. Holds the audio streams, the pipeline task,
/// and the event-consumer task. Drop it (or call `shutdown`) to tear
/// everything down.
pub struct RunningEngine {
    // !Send — these own cpal::Stream which is !Send on Windows.
    _source: CpalAudioSource,
    _playback: CpalPlaybackSink,
    pipeline_task: JoinHandle<Result<()>>,
    event_task: JoinHandle<()>,
    barge: BargeInController,
}

impl RunningEngine {
    /// Shared barge-in controller. Register additional `Flushable`
    /// sinks on it, or call `trigger()` to force a barge-in from code.
    pub fn barge_in(&self) -> BargeInController {
        self.barge.clone()
    }

    /// Await the pipeline task; resolves when the audio channel closes.
    pub async fn wait(self) -> Result<()> {
        let pipeline_result = self.pipeline_task.await;
        self.event_task.abort();
        pipeline_result.map_err(anyhow::Error::from)?
    }

    /// Stop capture, abort background tasks. Call before drop for clean
    /// shutdown.
    pub fn shutdown(mut self) -> Result<()> {
        self._source.stop_capture()?;
        self.pipeline_task.abort();
        self.event_task.abort();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_op_handler_compiles_and_has_defaults() {
        // Type-level smoke test: NoOpHandler is a valid AgentHandler.
        fn accept<H: AgentHandler>(_: H) {}
        accept(NoOpHandler);
    }
}
