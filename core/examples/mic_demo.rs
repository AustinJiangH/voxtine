//! End-to-end mic demo, wired through `EngineBuilder`.
//!
//! Run with:
//!   cargo run --example mic_demo -p voixtin-core
//!
//! Tip: wear headphones. The mic will otherwise pick up the sine tone
//! from your speakers and retrigger the VAD in a tight loop.

use anyhow::Result;
use std::time::Instant;
use voixtin_core::audio::{AudioDriverConfig, EnergyVad, PlaybackConfig};
use voixtin_core::engine::{AgentHandler, EngineBuilder};
use voixtin_core::inference::llm::{LlmConfig, MistralEngine};
use voixtin_core::inference::stt::{SttProvider, Transcript};
use voixtin_core::inference::tts::SineToneTts;
use voixtin_core::media::AudioFrame;
use voixtin_core::pipeline::TurnMetrics;

/// Stub STT: returns a fixed response on every finalisation. Lets the
/// demo run without a Whisper model.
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

/// Prints pipeline activity and per-turn latency metrics as the engine
/// runs.
struct DemoHandler {
    started_at: Option<Instant>,
}

impl AgentHandler for DemoHandler {
    fn on_speech_started(&mut self) {
        self.started_at = Some(Instant::now());
        eprintln!("[pipeline] speech started");
    }

    fn on_speech_ended(&mut self) {
        eprintln!("[pipeline] speech ended");
    }

    fn on_partial_transcript(&mut self, text: &str) {
        eprintln!("[pipeline] partial: {text}");
    }

    fn on_final_transcript(&mut self, text: &str) {
        eprintln!("[pipeline] final:   {text}");
    }

    fn on_token(&mut self, text: &str) {
        eprint!("{text}");
    }

    fn on_sentence(&mut self, text: &str) {
        eprintln!("\n[pipeline] sentence: {text}");
    }

    fn on_turn_metrics(&mut self, m: &TurnMetrics) {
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

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    // Playback rate is negotiated at construction; assume the common
    // case (48 kHz on modern Windows devices) and let push_frame log if
    // the sink ended up on a different rate. Real Piper/Kokoro backends
    // should expose configurable rates; SineToneTts takes it at new().
    let engine = EngineBuilder::new(
        EnergyVad::new(16_000).with_threshold(0.02),
        CannedStt { text: "hello voixtin".into() },
        MistralEngine::new(LlmConfig {
            model_path: String::new(),
            n_ctx: 0,
            use_gpu: false,
        })?,
        SineToneTts::new(48_000),
    )
    .with_capture(AudioDriverConfig::default())
    .with_playback(PlaybackConfig::default())
    .run(DemoHandler { started_at: None })?;

    eprintln!("Voixtin demo running. Speak to trigger a response. Ctrl-C to exit.");
    eprintln!("(EnergyVad + CannedStt + MistralEngine mock + SineToneTts, wired via EngineBuilder.)");

    engine.wait().await
}
