use crate::audio::barge_in::BargeInController;
use crate::audio::vad::{VadProvider, VadState};
use crate::inference::llm::{LlmEvent, LlmProvider};
use crate::inference::stt::SttProvider;
use crate::media::AudioFrame;
use anyhow::Result;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio::sync::Mutex;

/// Minimum interval between partial-transcript runs.
/// Matches the STT design doc (200 ms cadence).
const PARTIAL_INTERVAL: Duration = Duration::from_millis(200);

#[derive(Debug, Clone)]
pub enum PipelineEvent {
    SpeechStarted,
    PartialTranscript(String),
    FinalTranscript(String),
    SpeechEnded,
    LlmToken(String),
    LlmSentence(String),
    LlmFinished,
}

pub struct Pipeline<V, S, L>
where
    V: VadProvider + Send + 'static,
    S: SttProvider + Send + 'static,
    L: LlmProvider + Send + 'static,
{
    vad: Arc<Mutex<V>>,
    stt: Arc<Mutex<S>>,
    llm: Arc<Mutex<L>>,
    event_tx: mpsc::Sender<PipelineEvent>,
    is_user_speaking: bool,
    last_partial_at: Option<Instant>,
    barge_in: BargeInController,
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
            stt: Arc::new(Mutex::new(stt)),
            llm: Arc::new(Mutex::new(llm)),
            event_tx,
            is_user_speaking: false,
            last_partial_at: None,
            barge_in: BargeInController::new(),
        }
    }

    /// Hand out a clone of the barge-in controller — useful for registering
    /// playback sinks (`Flushable`) before the pipeline starts running.
    pub fn barge_in(&self) -> BargeInController {
        self.barge_in.clone()
    }

    /// Drive the pipeline from an audio stream. Returns when the audio
    /// channel is closed or the event channel is dropped.
    pub async fn run_loop(mut self, mut audio_rx: mpsc::Receiver<AudioFrame>) -> Result<()> {
        while let Some(frame) = audio_rx.recv().await {
            if self.process_audio(frame).await.is_err() {
                break;
            }
        }
        Ok(())
    }

    pub async fn process_audio(&mut self, frame: AudioFrame) -> Result<()> {
        let mut vad = self.vad.lock().await;
        let mut stt = self.stt.lock().await;

        stt.push_audio(&frame);
        let vad_state = vad.process(&frame)?;

        match (self.is_user_speaking, vad_state) {
            (false, VadState::Speech) => {
                self.is_user_speaking = true;
                self.last_partial_at = None;

                // Barge-in: cancel any in-flight LLM generation and flush playback.
                self.barge_in.trigger();

                stt.set_start_offset();
                self.event_tx.send(PipelineEvent::SpeechStarted).await?;
            }
            (true, VadState::Silence) => {
                self.is_user_speaking = false;
                self.last_partial_at = None;

                let transcript = stt.transcribe(true)?;
                let text = transcript.text.clone();

                self.event_tx
                    .send(PipelineEvent::FinalTranscript(text.clone()))
                    .await?;
                self.event_tx.send(PipelineEvent::SpeechEnded).await?;

                if !text.is_empty() {
                    let mut llm = self.llm.lock().await;

                    // Allocate a fresh generation id and attach it to the
                    // forwarder so any straggler events from a prior LLM
                    // task get dropped instead of interleaving.
                    let generation_id = self.barge_in.reset_for_new_generation();
                    let abort_signal = self.barge_in.abort_flag();
                    let controller = self.barge_in.clone();

                    let (llm_tx, mut llm_rx) = mpsc::channel(32);
                    llm.generate_stream(text, llm_tx, abort_signal)?;

                    let event_tx = self.event_tx.clone();
                    tokio::spawn(async move {
                        while let Some(event) = llm_rx.recv().await {
                            // Drop events from stale generations.
                            if controller.generation() != generation_id {
                                continue;
                            }
                            let pipe_event = match event {
                                LlmEvent::Token(t) => PipelineEvent::LlmToken(t.text),
                                LlmEvent::SentenceBoundary(s) => PipelineEvent::LlmSentence(s.text),
                                LlmEvent::Finished => PipelineEvent::LlmFinished,
                            };
                            if event_tx.send(pipe_event).await.is_err() {
                                break;
                            }
                        }
                    });
                }
            }
            (true, VadState::Speech) => {
                let now = Instant::now();
                let due = self
                    .last_partial_at
                    .map(|t| now.duration_since(t) >= PARTIAL_INTERVAL)
                    .unwrap_or(true);
                if due {
                    self.last_partial_at = Some(now);
                    let transcript = stt.transcribe(false)?;
                    if !transcript.text.is_empty() {
                        self.event_tx
                            .send(PipelineEvent::PartialTranscript(transcript.text))
                            .await?;
                    }
                }
            }
            _ => {}
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::llm::LlmEvent;
    use crate::inference::stt::Transcript;
    use crate::media::TokenFrame;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn frame(n: usize) -> AudioFrame {
        AudioFrame::new_mono(vec![0.0; n], 16_000)
    }

    struct ToggleMockVad {
        is_speech: bool,
    }

    impl VadProvider for ToggleMockVad {
        fn process(&mut self, _frame: &AudioFrame) -> Result<VadState> {
            Ok(if self.is_speech { VadState::Speech } else { VadState::Silence })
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

    struct MockLlm;
    impl LlmProvider for MockLlm {
        fn generate_stream(
            &mut self,
            _prompt: String,
            tx: mpsc::Sender<LlmEvent>,
            _abort: Arc<AtomicBool>,
        ) -> Result<()> {
            tokio::spawn(async move {
                tx.send(LlmEvent::Token(TokenFrame::now("Hi"))).await.ok();
                tx.send(LlmEvent::Finished).await.ok();
            });
            Ok(())
        }
    }

    #[tokio::test]
    async fn test_pipeline_full_cycle() {
        let (tx, mut rx) = mpsc::channel(10);
        let vad = ToggleMockVad { is_speech: false };
        let mut pipeline = Pipeline::new(vad, MockStt, MockLlm, tx);

        {
            let mut vad = pipeline.vad.lock().await;
            vad.is_speech = true;
        }
        pipeline.process_audio(frame(512)).await.unwrap();
        assert!(matches!(rx.recv().await.unwrap(), PipelineEvent::SpeechStarted));

        {
            let mut vad = pipeline.vad.lock().await;
            vad.is_speech = false;
        }
        pipeline.process_audio(frame(512)).await.unwrap();

        match rx.recv().await.unwrap() {
            PipelineEvent::FinalTranscript(text) => assert_eq!(text, "Hello machine"),
            other => panic!("Expected FinalTranscript, got {:?}", other),
        }
        assert!(matches!(rx.recv().await.unwrap(), PipelineEvent::SpeechEnded));

        match rx.recv().await.unwrap() {
            PipelineEvent::LlmToken(t) => assert_eq!(t, "Hi"),
            other => panic!("Expected LlmToken, got {:?}", other),
        }
        assert!(matches!(rx.recv().await.unwrap(), PipelineEvent::LlmFinished));
    }

    #[tokio::test]
    async fn barge_in_drops_stale_llm_events() {
        struct SlowLlm;
        impl LlmProvider for SlowLlm {
            fn generate_stream(
                &mut self,
                _prompt: String,
                tx: mpsc::Sender<LlmEvent>,
                abort: Arc<AtomicBool>,
            ) -> Result<()> {
                tokio::spawn(async move {
                    for _ in 0..50 {
                        if abort.load(Ordering::Relaxed) {
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(5)).await;
                        if tx.send(LlmEvent::Token(TokenFrame::now("x"))).await.is_err() {
                            return;
                        }
                    }
                    tx.send(LlmEvent::Finished).await.ok();
                });
                Ok(())
            }
        }

        let (tx, mut rx) = mpsc::channel(64);
        let vad = ToggleMockVad { is_speech: false };
        let mut pipeline = Pipeline::new(vad, MockStt, SlowLlm, tx);

        {
            let mut v = pipeline.vad.lock().await;
            v.is_speech = true;
        }
        pipeline.process_audio(frame(512)).await.unwrap();
        assert!(matches!(rx.recv().await.unwrap(), PipelineEvent::SpeechStarted));

        {
            let mut v = pipeline.vad.lock().await;
            v.is_speech = false;
        }
        pipeline.process_audio(frame(512)).await.unwrap();
        assert!(matches!(rx.recv().await.unwrap(), PipelineEvent::FinalTranscript(_)));
        assert!(matches!(rx.recv().await.unwrap(), PipelineEvent::SpeechEnded));

        let _ = tokio::time::timeout(Duration::from_millis(50), rx.recv()).await;

        {
            let mut v = pipeline.vad.lock().await;
            v.is_speech = true;
        }
        pipeline.process_audio(frame(512)).await.unwrap();

        let deadline = tokio::time::Instant::now() + Duration::from_millis(80);
        let mut saw_speech_started = false;
        let mut tokens_after_barge = 0;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, rx.recv()).await {
                Ok(Some(PipelineEvent::SpeechStarted)) => saw_speech_started = true,
                Ok(Some(PipelineEvent::LlmToken(_))) if saw_speech_started => {
                    tokens_after_barge += 1;
                }
                Ok(Some(_)) => {}
                _ => break,
            }
        }
        assert!(saw_speech_started, "expected SpeechStarted after barge-in");
        assert_eq!(tokens_after_barge, 0, "stale LLM tokens leaked past barge-in");
    }
}
