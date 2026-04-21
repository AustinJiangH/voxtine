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

/// Minimum interval between partial-transcript runs (design doc cadence).
const PARTIAL_INTERVAL: Duration = Duration::from_millis(200);

/// Timings for a single completed user/bot turn. Emitted as
/// `PipelineEvent::TurnMetrics` after `LlmFinished` for that turn.
/// Aborted turns (user barges in before the LLM finishes) do not emit
/// this event — their absence is the signal.
#[derive(Debug, Clone)]
pub struct TurnMetrics {
    /// Matches the barge-in controller's generation id at the time the
    /// LLM was launched. Stable way to correlate with other event streams.
    pub turn_id: u64,
    pub speech_started_at: Instant,
    pub speech_ended_at: Instant,
    /// Wall-clock time between `SpeechEnded` and the final transcript
    /// being available to the LLM. Tends to be near-zero today because
    /// STT runs synchronously; non-zero once STT is moved off the main
    /// thread.
    pub stt_final_latency: Duration,
    /// Time-to-first-token: `SpeechEnded` → first token from the LLM.
    /// Headline latency number for the Latency HUD.
    pub llm_ttft: Option<Duration>,
    /// Time to the first completed sentence (ready for TTS).
    pub llm_first_sentence: Option<Duration>,
    /// Total wall-clock time from `SpeechEnded` to `LlmFinished`.
    pub llm_total: Duration,
}

#[derive(Debug, Clone)]
pub enum PipelineEvent {
    SpeechStarted { at: Instant },
    PartialTranscript { text: String, at: Instant },
    FinalTranscript { text: String, at: Instant },
    SpeechEnded { at: Instant },
    LlmToken { text: String, at: Instant, turn_id: u64 },
    LlmSentence { text: String, at: Instant, turn_id: u64 },
    LlmFinished { at: Instant, turn_id: u64 },
    TurnMetrics(TurnMetrics),
}

struct TurnTimer {
    turn_id: u64,
    speech_started_at: Instant,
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
    current_turn: Option<TurnTimer>,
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
            current_turn: None,
        }
    }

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
                let now = Instant::now();
                self.is_user_speaking = true;
                self.last_partial_at = None;

                self.barge_in.trigger();

                stt.set_start_offset();
                // Tentatively open a new turn — turn_id gets assigned
                // when the LLM actually launches on SpeechEnded.
                self.current_turn = Some(TurnTimer {
                    turn_id: 0,
                    speech_started_at: now,
                });

                self.event_tx.send(PipelineEvent::SpeechStarted { at: now }).await?;
            }
            (true, VadState::Silence) => {
                let speech_ended_at = Instant::now();
                self.is_user_speaking = false;
                self.last_partial_at = None;

                let transcript = stt.transcribe(true)?;
                let text = transcript.text.clone();
                let final_at = transcript.emitted_at;

                self.event_tx
                    .send(PipelineEvent::FinalTranscript {
                        text: text.clone(),
                        at: final_at,
                    })
                    .await?;
                self.event_tx
                    .send(PipelineEvent::SpeechEnded { at: speech_ended_at })
                    .await?;

                if !text.is_empty() {
                    let mut llm = self.llm.lock().await;

                    let turn_id = self.barge_in.reset_for_new_generation();
                    let abort_signal = self.barge_in.abort_flag();
                    let controller = self.barge_in.clone();

                    if let Some(t) = self.current_turn.as_mut() {
                        t.turn_id = turn_id;
                    }
                    let speech_started_at = self
                        .current_turn
                        .as_ref()
                        .map(|t| t.speech_started_at)
                        .unwrap_or(speech_ended_at);
                    let stt_final_latency =
                        final_at.saturating_duration_since(speech_ended_at);

                    let (llm_tx, mut llm_rx) = mpsc::channel(32);
                    llm.generate_stream(text, llm_tx, abort_signal)?;

                    let event_tx = self.event_tx.clone();
                    tokio::spawn(async move {
                        let mut first_token_at: Option<Instant> = None;
                        let mut first_sentence_at: Option<Instant> = None;
                        while let Some(event) = llm_rx.recv().await {
                            if controller.generation() != turn_id {
                                continue;
                            }
                            let pipe_event = match event {
                                LlmEvent::Token(t) => {
                                    if first_token_at.is_none() {
                                        first_token_at = Some(t.emitted_at);
                                    }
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
                                LlmEvent::Finished => {
                                    let now = Instant::now();
                                    if event_tx
                                        .send(PipelineEvent::LlmFinished { at: now, turn_id })
                                        .await
                                        .is_err()
                                    {
                                        return;
                                    }
                                    let metrics = TurnMetrics {
                                        turn_id,
                                        speech_started_at,
                                        speech_ended_at,
                                        stt_final_latency,
                                        llm_ttft: first_token_at
                                            .map(|t| t.saturating_duration_since(speech_ended_at)),
                                        llm_first_sentence: first_sentence_at
                                            .map(|t| t.saturating_duration_since(speech_ended_at)),
                                        llm_total: now.saturating_duration_since(speech_ended_at),
                                    };
                                    let _ = event_tx
                                        .send(PipelineEvent::TurnMetrics(metrics))
                                        .await;
                                    return;
                                }
                            };
                            if event_tx.send(pipe_event).await.is_err() {
                                return;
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
                            .send(PipelineEvent::PartialTranscript {
                                text: transcript.text,
                                at: transcript.emitted_at,
                            })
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

    #[tokio::test]
    async fn test_pipeline_full_cycle() {
        let (tx, mut rx) = mpsc::channel(16);
        let vad = ToggleMockVad { is_speech: false };
        let mut pipeline = Pipeline::new(vad, MockStt, MockLlm, tx);

        {
            let mut vad = pipeline.vad.lock().await;
            vad.is_speech = true;
        }
        pipeline.process_audio(frame(512)).await.unwrap();
        assert!(matches!(rx.recv().await.unwrap(), PipelineEvent::SpeechStarted { .. }));

        {
            let mut vad = pipeline.vad.lock().await;
            vad.is_speech = false;
        }
        pipeline.process_audio(frame(512)).await.unwrap();

        match rx.recv().await.unwrap() {
            PipelineEvent::FinalTranscript { text, .. } => assert_eq!(text, "Hello machine"),
            other => panic!("Expected FinalTranscript, got {:?}", other),
        }
        assert!(matches!(rx.recv().await.unwrap(), PipelineEvent::SpeechEnded { .. }));

        let rest = drain(&mut rx, Duration::from_millis(100)).await;
        let has_token = rest.iter().any(|e| matches!(e, PipelineEvent::LlmToken { text, .. } if text == "Hi"));
        let has_finished = rest.iter().any(|e| matches!(e, PipelineEvent::LlmFinished { .. }));
        let has_metrics = rest.iter().any(|e| matches!(e, PipelineEvent::TurnMetrics(_)));
        assert!(has_token, "expected LlmToken with 'Hi'");
        assert!(has_finished, "expected LlmFinished");
        assert!(has_metrics, "expected TurnMetrics");
    }

    #[tokio::test]
    async fn turn_metrics_records_ttft_and_totals() {
        let (tx, mut rx) = mpsc::channel(16);
        let vad = ToggleMockVad { is_speech: false };
        let mut pipeline = Pipeline::new(vad, MockStt, MockLlm, tx);

        {
            let mut v = pipeline.vad.lock().await;
            v.is_speech = true;
        }
        pipeline.process_audio(frame(512)).await.unwrap();
        {
            let mut v = pipeline.vad.lock().await;
            v.is_speech = false;
        }
        pipeline.process_audio(frame(512)).await.unwrap();

        let events = drain(&mut rx, Duration::from_millis(200)).await;
        let metrics = events.into_iter().find_map(|e| match e {
            PipelineEvent::TurnMetrics(m) => Some(m),
            _ => None,
        }).expect("TurnMetrics should fire");

        assert!(metrics.llm_ttft.is_some(), "ttft should be recorded");
        assert!(metrics.llm_total >= metrics.llm_ttft.unwrap(),
                "total should be >= ttft");
        // SpeechStarted triggers the controller (gen 0 -> 1); SpeechEnded
        // calls reset_for_new_generation (gen 1 -> 2). First turn id is 2.
        assert_eq!(metrics.turn_id, 2);
    }

    #[tokio::test]
    async fn barge_in_drops_stale_llm_events_and_suppresses_metrics() {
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
        assert!(matches!(rx.recv().await.unwrap(), PipelineEvent::SpeechStarted { .. }));

        {
            let mut v = pipeline.vad.lock().await;
            v.is_speech = false;
        }
        pipeline.process_audio(frame(512)).await.unwrap();
        assert!(matches!(rx.recv().await.unwrap(), PipelineEvent::FinalTranscript { .. }));
        assert!(matches!(rx.recv().await.unwrap(), PipelineEvent::SpeechEnded { .. }));

        let _ = tokio::time::timeout(Duration::from_millis(50), rx.recv()).await;

        {
            let mut v = pipeline.vad.lock().await;
            v.is_speech = true;
        }
        pipeline.process_audio(frame(512)).await.unwrap();

        let deadline = tokio::time::Instant::now() + Duration::from_millis(80);
        let mut saw_speech_started = false;
        let mut tokens_after_barge = 0;
        let mut metrics_after_barge = 0;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, rx.recv()).await {
                Ok(Some(PipelineEvent::SpeechStarted { .. })) => saw_speech_started = true,
                Ok(Some(PipelineEvent::LlmToken { .. })) if saw_speech_started => {
                    tokens_after_barge += 1;
                }
                Ok(Some(PipelineEvent::TurnMetrics(_))) if saw_speech_started => {
                    metrics_after_barge += 1;
                }
                Ok(Some(_)) => {}
                _ => break,
            }
        }
        assert!(saw_speech_started, "expected SpeechStarted after barge-in");
        assert_eq!(tokens_after_barge, 0, "stale LLM tokens leaked past barge-in");
        assert_eq!(metrics_after_barge, 0, "metrics should not fire for aborted turns");
    }
}
