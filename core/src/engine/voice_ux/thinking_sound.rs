//! Engine-side thinking-sound orchestrator setup.
//!
//! Lifted out of `engine/direct.rs` so Direct + Agent share a single
//! thinking-sound wiring path (Phase D of the engine unification
//! refactor). Audio-side types — `ThinkingSoundConfig`,
//! `ThinkingSoundBuffer`, `ThinkingSoundOrchestrator`,
//! `ThinkingSoundBuildOutcome` — stay in `crate::audio::voice_ux`;
//! this module owns the engine-builder-time job:
//!
//! 1. Build the playback buffer from the config (gain pre-applied).
//! 2. Spawn the orchestrator task, returning the `JoinHandle` for
//!    `RunningEngineCore::thinking_sound_task`.
//!
//! Plus a helper, [`ensure_not_dual_enabled`], that bails at builder
//! time when the caller asks for both filler AND thinking-sound at
//! once — both push to the same sink (which doesn't mix), so dual-
//! enable would interleave their frames audibly. Better to fail loud
//! at boot than ship audibly broken audio.

use crate::audio::voice_ux::{
    ThinkingSoundBuildOutcome, ThinkingSoundBuffer, ThinkingSoundConfig,
    ThinkingSoundOrchestrator,
};
use crate::audio::{AudioSink, BargeInController};
use crate::event::EngineEvent;
use anyhow::Result;
use std::sync::Arc;
use tokio::sync::broadcast;
use tokio::task::JoinHandle;

/// Build the thinking-sound buffer (when enabled) and spawn the
/// orchestrator. Returns `Ok(None)` for benign outcomes (config
/// disabled, AudioFile source not yet supported); returns `Err` for
/// integration mistakes (sample-rate mismatch, empty Frames source)
/// so the builder surfaces them rather than silently dropping a
/// configured surface.
pub(crate) fn setup(
    config: &ThinkingSoundConfig,
    sink: &Arc<dyn AudioSink>,
    barge: &BargeInController,
    broadcast_tx: &broadcast::Sender<EngineEvent>,
) -> Result<Option<JoinHandle<()>>> {
    if !config.is_enabled() {
        return Ok(None);
    }
    let sink_rate = sink.sample_rate();
    match ThinkingSoundBuffer::build(config, sink_rate) {
        ThinkingSoundBuildOutcome::Buffer(buffer) => {
            log::info!(
                "engine: thinking sound enabled ({} frame(s) at {} Hz, gain={:.2})",
                buffer.frames.len(),
                sink_rate,
                config.gain.clamp(0.0, 1.0),
            );
            let orch = ThinkingSoundOrchestrator {
                buffer,
                sink: Arc::clone(sink),
                barge: barge.clone(),
                events: broadcast_tx.subscribe(),
                grace_window: config.grace_window,
            };
            Ok(Some(tokio::spawn(orch.run())))
        }
        ThinkingSoundBuildOutcome::Disabled
        | ThinkingSoundBuildOutcome::Unsupported => Ok(None),
        ThinkingSoundBuildOutcome::Error(e) => {
            Err(e.context("thinking-sound build failed"))
        }
    }
}

/// Mutual-exclusivity check — both orchestrators push to the same
/// sink and would interleave audibly if both were enabled. Bail at
/// builder time so this fails loud, not in the wild.
pub(crate) fn ensure_not_dual_enabled(
    filler: &crate::audio::FillerConfig,
    thinking_sound: &ThinkingSoundConfig,
) -> Result<()> {
    if thinking_sound.is_enabled() && filler.is_enabled() {
        anyhow::bail!(
            "engine: filler and thinking-sound are mutually exclusive — \
             both push to the same sink, which would interleave their \
             frames audibly. Pick one and disable the other."
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::test_support::CapturingSink;
    use crate::audio::voice_ux::ThinkingSoundSource;
    use crate::audio::FillerConfig;
    use crate::media::AudioFrame;
    use std::sync::Arc as StdArc;

    fn make_sink(rate: u32) -> StdArc<dyn AudioSink> {
        StdArc::new(CapturingSink::new(rate, 1)) as StdArc<dyn AudioSink>
    }

    fn make_broadcast() -> broadcast::Sender<EngineEvent> {
        let (tx, _rx) = broadcast::channel::<EngineEvent>(8);
        tx
    }

    fn frame(n: usize, rate: u32) -> AudioFrame {
        AudioFrame::new_mono(vec![0.5; n], rate)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn disabled_config_returns_none() {
        let cfg = ThinkingSoundConfig::default();
        let sink = make_sink(24_000);
        let barge = BargeInController::new();
        let bcast = make_broadcast();
        let handle = setup(&cfg, &sink, &barge, &bcast).expect("disabled is benign Ok");
        assert!(handle.is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn buffer_outcome_returns_some_join_handle() {
        let cfg = ThinkingSoundConfig::frames(vec![frame(2400, 24_000)]);
        let sink = make_sink(24_000);
        let barge = BargeInController::new();
        let bcast = make_broadcast();
        let handle = setup(&cfg, &sink, &barge, &bcast).expect("Buffer outcome is Ok");
        let h = handle.expect("Buffer outcome should produce a JoinHandle");
        h.abort();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn unsupported_audio_file_returns_none() {
        // AudioFile is not yet decoded; build returns Unsupported and
        // setup must turn that into Ok(None).
        let cfg = ThinkingSoundConfig {
            source: ThinkingSoundSource::AudioFile(std::path::PathBuf::from("./nope.wav")),
            ..Default::default()
        };
        let sink = make_sink(24_000);
        let barge = BargeInController::new();
        let bcast = make_broadcast();
        let handle = setup(&cfg, &sink, &barge, &bcast).expect("Unsupported is benign Ok");
        assert!(handle.is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn error_outcome_propagates_as_err() {
        // Sample-rate mismatch produces a build Error; setup must
        // bubble it up as Err so the builder fails loud.
        let cfg = ThinkingSoundConfig::frames(vec![frame(2400, 16_000)]);
        let sink = make_sink(24_000); // mismatch with 16 kHz frame
        let barge = BargeInController::new();
        let bcast = make_broadcast();
        let result = setup(&cfg, &sink, &barge, &bcast);
        assert!(result.is_err(), "rate mismatch must surface as Err");
    }

    #[test]
    fn ensure_not_dual_enabled_rejects_both_on() {
        let filler = FillerConfig::tts_phrases(["hmm"]);
        let thinking = ThinkingSoundConfig::frames(vec![frame(2400, 24_000)]);
        assert!(filler.is_enabled() && thinking.is_enabled());
        assert!(ensure_not_dual_enabled(&filler, &thinking).is_err());
    }

    #[test]
    fn ensure_not_dual_enabled_allows_only_filler() {
        let filler = FillerConfig::tts_phrases(["hmm"]);
        let thinking = ThinkingSoundConfig::default();
        assert!(filler.is_enabled() && !thinking.is_enabled());
        assert!(ensure_not_dual_enabled(&filler, &thinking).is_ok());
    }

    #[test]
    fn ensure_not_dual_enabled_allows_only_thinking_sound() {
        let filler = FillerConfig::default();
        let thinking = ThinkingSoundConfig::frames(vec![frame(2400, 24_000)]);
        assert!(!filler.is_enabled() && thinking.is_enabled());
        assert!(ensure_not_dual_enabled(&filler, &thinking).is_ok());
    }

    #[test]
    fn ensure_not_dual_enabled_allows_neither() {
        let filler = FillerConfig::default();
        let thinking = ThinkingSoundConfig::default();
        assert!(!filler.is_enabled() && !thinking.is_enabled());
        assert!(ensure_not_dual_enabled(&filler, &thinking).is_ok());
    }
}
