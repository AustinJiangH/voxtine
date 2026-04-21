//! End-to-end mic demo.
//!
//! Wires the default microphone through the full pipeline (energy VAD →
//! stub STT → mock LLM → sine-tone TTS) and plays the synthesised audio
//! through the default output device. The playback sink is registered on
//! the barge-in controller, so if you start speaking while the tone is
//! playing the queued audio is flushed immediately.
//!
//! Run with:
//!   cargo run --example mic_demo -p voixtin-core
//!
//! Tip: wear headphones. The mic will otherwise pick up the sine tone
//! from your speakers and retrigger the VAD in a tight loop.
//!
//! The audio source and sink both adapt to the device's default
//! configuration (WASAPI shared mode rejects anything else). VAD and TTS
//! are configured with the actual sample rates exposed after
//! construction.

use anyhow::Result;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use voixtin_core::audio::{
    create_audio_source, AudioDriverConfig, AudioSource, BargeInController, CpalPlaybackSink,
    EnergyVad, Flushable, PlaybackConfig, PlaybackHandle,
};
use voixtin_core::inference::llm::{LlmConfig, MistralEngine};
use voixtin_core::inference::stt::{SttProvider, Transcript};
use voixtin_core::inference::tts::{SineToneTts, TtsProvider};
use voixtin_core::media::AudioFrame;
use voixtin_core::pipeline::{Pipeline, PipelineEvent};

/// Stub STT that returns a canned transcript on every finalisation — lets
/// the demo run without a Whisper model.
struct CannedStt {
    text: String,
}

impl SttProvider for CannedStt {
    fn push_audio(&mut self, _: &AudioFrame) {}
    fn clear_buffer(&mut self) {}
    fn set_start_offset(&mut self) {}
    fn transcribe(&mut self, is_final: bool) -> Result<Transcript> {
        Ok(Transcript::now(self.text.clone(), is_final))
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    // Build source and sink. The configs are hints; both negotiate to the
    // device's actual default config under the hood.
    let (mut source, audio_rx) = create_audio_source(AudioDriverConfig::default())?;
    let playback = CpalPlaybackSink::new(PlaybackConfig::default())?;

    let capture_rate = source.sample_rate();
    let playback_rate = playback.sample_rate();
    let playback_handle: PlaybackHandle = playback.handle();

    eprintln!(
        "[demo] capture: {} Hz mono ({} ch device, downmixed) | playback: {} Hz {} ch",
        capture_rate,
        source.device_channels(),
        playback_rate,
        playback.channels(),
    );

    let vad = EnergyVad::new(capture_rate).with_threshold(0.02);
    let stt = CannedStt {
        text: "hello voixtin".into(),
    };
    let llm = MistralEngine::new(LlmConfig {
        model_path: String::new(),
        n_ctx: 0,
        use_gpu: false,
    })?;

    let (event_tx, mut event_rx) = mpsc::channel::<PipelineEvent>(128);
    let pipeline = Pipeline::new(vad, stt, llm, event_tx);
    let barge: BargeInController = pipeline.barge_in();
    barge.register_flushable(Arc::new(playback_handle.clone()) as Arc<dyn Flushable>);

    let tts_sink = playback_handle.clone();
    tokio::spawn(async move {
        let mut tts = SineToneTts::new(playback_rate);
        while let Some(ev) = event_rx.recv().await {
            match ev {
                PipelineEvent::SpeechStarted { .. } => eprintln!("[pipeline] speech started"),
                PipelineEvent::SpeechEnded { .. } => eprintln!("[pipeline] speech ended"),
                PipelineEvent::PartialTranscript { text, .. } => {
                    eprintln!("[pipeline] partial: {text}")
                }
                PipelineEvent::FinalTranscript { text, .. } => {
                    eprintln!("[pipeline] final:   {text}")
                }
                PipelineEvent::LlmToken { text, .. } => eprint!("{text}"),
                PipelineEvent::LlmSentence { text, .. } => {
                    eprintln!("\n[pipeline] sentence: {text}");
                    match tts.synthesize(&text) {
                        Ok(frame) => {
                            if let Err(e) = tts_sink.push_frame(&frame) {
                                eprintln!("[tts] push error: {e}");
                            }
                        }
                        Err(e) => eprintln!("[tts] synth error: {e}"),
                    }
                }
                PipelineEvent::LlmFinished { turn_id, .. } => {
                    eprintln!("\n[pipeline] llm finished (turn {turn_id})");
                }
                PipelineEvent::TurnMetrics(m) => {
                    let ttft = m
                        .llm_ttft
                        .map(|d| format!("{} ms", d.as_millis()))
                        .unwrap_or_else(|| "—".into());
                    let first_sent = m
                        .llm_first_sentence
                        .map(|d| format!("{} ms", d.as_millis()))
                        .unwrap_or_else(|| "—".into());
                    eprintln!(
                        "[metrics] turn {} | ttft {} | first sentence {} | llm total {} ms",
                        m.turn_id,
                        ttft,
                        first_sent,
                        m.llm_total.as_millis()
                    );
                }
            }
        }
    });

    source.start_capture()?;
    eprintln!("Voixtin demo running. Speak to trigger a response. Ctrl-C to exit.");
    eprintln!("(Using EnergyVad + CannedStt + MistralEngine mock + SineToneTts.)");

    // Keep the playback sink + audio source alive on this thread. Both
    // own cpal::Stream objects that are !Send on Windows.
    let _keep_playback = playback;
    let _keep_source = source;

    let heartbeat = tokio::spawn(async {
        loop {
            tokio::time::sleep(Duration::from_secs(30)).await;
            eprintln!("[demo] still listening…");
        }
    });

    let result = pipeline.run_loop(audio_rx).await;
    heartbeat.abort();
    result
}
