use anyhow::Result;
use crate::inference::stt::SttProvider;
use crate::audio::vad::{VadProvider, VadState};
use tokio::sync::mpsc;
use std::sync::Arc;
use tokio::sync::Mutex;

#[derive(Debug, Clone)]
pub enum PipelineEvent {
    SpeechStarted,
    PartialTranscript(String),
    FinalTranscript(String),
    SpeechEnded,
}

pub struct Pipeline<V, S> 
where 
    V: VadProvider + Send + 'static,
    S: SttProvider + Send + 'static,
{
    vad: Arc<Mutex<V>>,
    stt: Arc<Mutex<S>>,
    event_tx: mpsc::Sender<PipelineEvent>,
    is_user_speaking: bool,
}

impl<V, S> Pipeline<V, S>
where 
    V: VadProvider + Send + 'static,
    S: SttProvider + Send + 'static,
{
    pub fn new(vad: V, stt: S, event_tx: mpsc::Sender<PipelineEvent>) -> Self {
        Self {
            vad: Arc::new(Mutex::new(vad)),
            stt: Arc::new(Mutex::new(stt)),
            event_tx,
            is_user_speaking: false,
        }
    }

    pub async fn process_audio(&mut self, samples: Vec<f32>) -> Result<()> {
        let mut vad = self.vad.lock().await;
        let mut stt = self.stt.lock().await;

        // 1. Ingest audio into STT buffer regardless of VAD (for sliding window)
        stt.push_audio(&samples);

        // 2. Run VAD
        let vad_state = vad.process(&samples)?;

        match (self.is_user_speaking, vad_state) {
            (false, VadState::Speech) => {
                self.is_user_speaking = true;
                stt.set_start_offset();
                self.event_tx.send(PipelineEvent::SpeechStarted).await?;
            }
            (true, VadState::Silence) => {
                self.is_user_speaking = false;
                let transcript = stt.transcribe(true)?;
                self.event_tx.send(PipelineEvent::FinalTranscript(transcript.text)).await?;
                self.event_tx.send(PipelineEvent::SpeechEnded).await?;
            }
            (true, VadState::Speech) => {
                // Periodically run partial transcription
                // In a real implementation, this would be throttled or run in a separate task
                let transcript = stt.transcribe(false)?;
                if !transcript.text.is_empty() {
                    self.event_tx.send(PipelineEvent::PartialTranscript(transcript.text)).await?;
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
    use crate::inference::stt::Transcript;

    struct ToggleMockVad {
        is_speech: bool,
    }

    impl VadProvider for ToggleMockVad {
        fn process(&mut self, _samples: &[f32]) -> Result<VadState> {
            Ok(if self.is_speech { VadState::Speech } else { VadState::Silence })
        }
    }

    struct MockStt;
    impl SttProvider for MockStt {
        fn push_audio(&mut self, _samples: &[f32]) {}
        fn clear_buffer(&mut self) {}
        fn set_start_offset(&mut self) {}
        fn transcribe(&mut self, is_final: bool) -> Result<Transcript> {
            Ok(Transcript {
                text: "Mock transcript".to_string(),
                is_final,
                start_timestamp: 0,
                end_timestamp: 0,
            })
        }
    }

    #[tokio::test]
    async fn test_pipeline_smoke() {
        let (tx, mut rx) = mpsc::channel(10);
        let vad = ToggleMockVad { is_speech: false };
        let stt = MockStt;
        let mut pipeline = Pipeline::new(vad, stt, tx);

        // 1. Initial Silence
        pipeline.process_audio(vec![0.0; 512]).await.unwrap();
        assert!(rx.try_recv().is_err(), "Should not emit events during initial silence");

        // 2. Speech Starts
        {
            let mut vad = pipeline.vad.lock().await;
            vad.is_speech = true;
        }
        pipeline.process_audio(vec![0.0; 512]).await.unwrap();
        
        let event = rx.recv().await.unwrap();
        assert!(matches!(event, PipelineEvent::SpeechStarted));

        // 3. Partial Transcription (during speech)
        pipeline.process_audio(vec![0.0; 512]).await.unwrap();
        let event = rx.recv().await.unwrap();
        if let PipelineEvent::PartialTranscript(text) = event {
            assert_eq!(text, "Mock transcript");
        } else {
            panic!("Expected PartialTranscript, got {:?}", event);
        }

        // 4. Speech Ends
        {
            let mut vad = pipeline.vad.lock().await;
            vad.is_speech = false;
        }
        pipeline.process_audio(vec![0.0; 512]).await.unwrap();

        let event = rx.recv().await.unwrap();
        if let PipelineEvent::FinalTranscript(text) = event {
            assert_eq!(text, "Mock transcript");
        } else {
            panic!("Expected FinalTranscript, got {:?}", event);
        }

        let event = rx.recv().await.unwrap();
        assert!(matches!(event, PipelineEvent::SpeechEnded));
    }
}
