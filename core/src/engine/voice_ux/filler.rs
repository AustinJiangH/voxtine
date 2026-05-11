//! Engine-side filler-orchestrator setup.
//!
//! Lifted out of `engine/direct.rs` so Direct + Agent share a single
//! filler wiring path (Phase D of the engine unification refactor).
//! Audio-side types — `FillerConfig`, `FillerOrchestrator`, the
//! `prerender_phrases` helper — stay in `crate::audio::voice_ux`; this
//! module owns the engine-builder-time job:
//!
//! 1. If filler is enabled with a phrase pool, prerender every phrase
//!    through the supplied TTS provider into sink-rate frames. Blocks
//!    the caller for synthesis time (a couple of seconds for a handful
//!    of short phrases on a warm provider). Must run BEFORE the synth
//!    worker spawns because both this and the worker need `&mut tts`.
//! 2. Spawn the orchestrator task, returning the `JoinHandle` for
//!    `RunningEngineCore::filler_task`.
//!
//! Audio-file / Custom / Adaptive-without-phrases sources are left to
//! future work (the orchestrator doesn't yet consume them); today
//! they log a warn and disable the orchestrator for the session.

use crate::audio::voice_ux::FillerOrchestrator;
use crate::audio::{AudioSink, BargeInController, FillerConfig};
use crate::event::EngineEvent;
use crate::inference::traits::TtsProvider;
use std::sync::Arc;
use tokio::sync::broadcast;
use tokio::task::JoinHandle;

/// Prerender phrases (when applicable) and spawn the filler
/// orchestrator. Returns `None` when filler is disabled, when the
/// configured source isn't yet supported by the orchestrator
/// (`AudioFile` / `Custom`), or when the prerender produced no audio.
pub(crate) fn setup<T: TtsProvider>(
    config: &FillerConfig,
    tts: &mut T,
    sink: &Arc<dyn AudioSink>,
    barge: &BargeInController,
    broadcast_tx: &broadcast::Sender<EngineEvent>,
) -> Option<JoinHandle<()>> {
    if !config.is_enabled() {
        return None;
    }
    let phrases = match config.phrase_pool() {
        Some(p) => p,
        None => {
            log::warn!(
                "engine: filler source {:?} is not yet supported by the \
                 orchestrator (AudioFile / Custom decode lands in a \
                 follow-up); filler disabled for this session",
                config.source
            );
            return None;
        }
    };
    let sink_rate = sink.sample_rate();
    log::info!(
        "engine: pre-rendering {} filler phrase(s) at {} Hz",
        phrases.len(),
        sink_rate
    );
    let started = std::time::Instant::now();
    let bank = crate::audio::voice_ux::prerender_phrases(tts, &phrases, sink_rate);
    log::info!(
        "engine: filler prerender done in {:.1}s ({} phrase(s))",
        started.elapsed().as_secs_f32(),
        bank.phrases.len(),
    );
    if bank.is_empty() {
        log::warn!(
            "engine: filler enabled but prerender produced no audio — \
             orchestrator will not fire"
        );
        return None;
    }
    let orch = FillerOrchestrator {
        bank,
        sink: Arc::clone(sink),
        barge: barge.clone(),
        events: broadcast_tx.subscribe(),
        grace_window: config.grace_window,
        max_play_duration: config.max_play_duration,
    };
    Some(tokio::spawn(orch.run()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::test_support::CapturingSink;
    use crate::audio::FillerSource;
    use crate::media::AudioFrame;
    use anyhow::Result;
    use std::path::PathBuf;
    use std::sync::Arc as StdArc;

    /// Minimal mock TTS that emits one short silent frame per call.
    /// Mirrors the greeting tests' SilentTts so we don't need to pull
    /// real models into the unit-test path.
    struct SilentTts {
        sample_rate: u32,
    }

    impl TtsProvider for SilentTts {
        fn sample_rate(&self) -> u32 {
            self.sample_rate
        }

        fn synthesize(&mut self, _text: &str) -> Result<AudioFrame> {
            Ok(AudioFrame::new_mono(vec![0.0; 16], self.sample_rate))
        }
    }

    /// TTS that produces no audio at all — every synth call returns an
    /// empty frame. Used to exercise the "prerender produced no audio"
    /// warn path.
    struct EmptyTts {
        sample_rate: u32,
    }

    impl TtsProvider for EmptyTts {
        fn sample_rate(&self) -> u32 {
            self.sample_rate
        }

        fn synthesize(&mut self, _text: &str) -> Result<AudioFrame> {
            Ok(AudioFrame::new_mono(Vec::new(), self.sample_rate))
        }
    }

    fn make_sink() -> StdArc<dyn AudioSink> {
        StdArc::new(CapturingSink::new(16_000, 1)) as StdArc<dyn AudioSink>
    }

    fn make_broadcast() -> broadcast::Sender<EngineEvent> {
        let (tx, _rx) = broadcast::channel::<EngineEvent>(8);
        tx
    }

    #[tokio::test(flavor = "current_thread")]
    async fn disabled_config_returns_none() {
        let cfg = FillerConfig::default();
        let mut tts = SilentTts {
            sample_rate: 16_000,
        };
        let sink = make_sink();
        let barge = BargeInController::new();
        let bcast = make_broadcast();
        let handle = setup(&cfg, &mut tts, &sink, &barge, &bcast);
        assert!(handle.is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn phrase_pool_source_returns_some_join_handle() {
        let cfg = FillerConfig::tts_phrases(["hmm", "one moment"]);
        let mut tts = SilentTts {
            sample_rate: 16_000,
        };
        let sink = make_sink();
        let barge = BargeInController::new();
        let bcast = make_broadcast();
        let handle = setup(&cfg, &mut tts, &sink, &barge, &bcast);
        let h = handle.expect("phrase pool should produce a JoinHandle");
        h.abort();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn empty_phrase_prerender_returns_none() {
        // EmptyTts produces zero-sample frames; prerender_phrases
        // skips them, so the bank ends up empty and setup must return
        // None with a warn.
        let cfg = FillerConfig::tts_phrases(["nope"]);
        let mut tts = EmptyTts {
            sample_rate: 16_000,
        };
        let sink = make_sink();
        let barge = BargeInController::new();
        let bcast = make_broadcast();
        let handle = setup(&cfg, &mut tts, &sink, &barge, &bcast);
        assert!(
            handle.is_none(),
            "empty bank from prerender must skip orchestrator spawn"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn audio_file_source_returns_none_with_warn() {
        // AudioFile isn't yet supported by the orchestrator — should
        // log a warn and return None.
        let cfg = FillerConfig {
            source: FillerSource::AudioFile(PathBuf::from("./does_not_matter.wav")),
            ..Default::default()
        };
        let mut tts = SilentTts {
            sample_rate: 16_000,
        };
        let sink = make_sink();
        let barge = BargeInController::new();
        let bcast = make_broadcast();
        let handle = setup(&cfg, &mut tts, &sink, &barge, &bcast);
        assert!(handle.is_none());
    }
}
