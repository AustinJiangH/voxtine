//! Filler-audio orchestrator.
//!
//! Plays a short "thinking" sound in the gap between user speech ending
//! and the bot's real response starting. Makes the agent feel alive
//! during multi-second LLM cold starts or slow MCP tool calls.
//!
//! ## State machine
//!
//! ```text
//! Idle ──SpeechEnded──▶ Armed ──grace expires──▶ Playing ──done / cancelled──▶ Idle
//!                         │                          │
//!                         ├── TtsChunkReady ─────────┤   (real audio arrived,
//!                         │                          │    abort filler)
//!                         ├── SpeechStarted ─────────┤   (user talks again)
//!                         └── max_play elapsed ──────┘   (runaway-safety)
//! ```
//!
//! * The orchestrator only ever pushes one frame at a time, then sleeps
//!   that frame's real-time duration before the next — so cancellation
//!   latency is bounded by frame size (typically ~50 ms), not by the
//!   total length of the queued filler.
//! * Phrases are **pre-rendered at engine boot** into sink-rate
//!   `AudioFrame`s. Zero per-turn synthesis cost; TTS backend touched
//!   once, at startup, in sequence with the LLM prime.
//! * A fresh generation id is taken from the `BargeInController` when
//!   filler starts playing, so a user-initiated barge during filler
//!   flushes the sink like any other TTS output.

use crate::audio::{AudioSink, BargeInController};
use crate::event::EngineEvent;
use crate::media::AudioFrame;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::broadcast;

/// Pre-rendered filler phrases, resampled to the playback sink's rate.
/// Built once at engine boot; cheap `Arc<[AudioFrame]>` per phrase so
/// the orchestrator can reuse frames across many fires without copying.
#[derive(Clone)]
pub struct FillerBank {
    /// One entry per phrase. Each entry is a list of frames that, when
    /// played back-to-back, produce the full spoken phrase at
    /// `sink_rate` Hz.
    pub phrases: Vec<Arc<[AudioFrame]>>,
}

impl FillerBank {
    pub fn is_empty(&self) -> bool {
        self.phrases.is_empty() || self.phrases.iter().all(|p| p.is_empty())
    }

    /// Pick a phrase for this fire. Stateless "pick one" — same clock-
    /// nanosecond scheme as the greeting variants. Deterministic
    /// cycling would require mutable state; the random-ish choice is
    /// fine for a cosmetic signal users hear once every few turns.
    pub fn pick(&self) -> Option<Arc<[AudioFrame]>> {
        if self.is_empty() {
            return None;
        }
        let idx = pseudo_random_index(self.phrases.len());
        // Defensively skip empty phrase entries if pre-render produced
        // any (shouldn't happen — pre-render refuses empty text — but
        // don't crash if someone hand-builds a bank for tests).
        for offset in 0..self.phrases.len() {
            let p = &self.phrases[(idx + offset) % self.phrases.len()];
            if !p.is_empty() {
                return Some(Arc::clone(p));
            }
        }
        None
    }
}

fn pseudo_random_index(len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as usize)
        .unwrap_or(0);
    nanos % len
}

/// Orchestrator task: subscribes to `EngineEvent`, fires filler when
/// appropriate. Spawned once at engine boot when filler is enabled;
/// lives until the engine shuts down (the broadcast channel closes).
pub struct FillerOrchestrator {
    pub bank: FillerBank,
    pub sink: Arc<dyn AudioSink>,
    pub barge: BargeInController,
    pub events: broadcast::Receiver<EngineEvent>,
    pub grace_window: Duration,
    pub max_play_duration: Duration,
}

impl FillerOrchestrator {
    /// Run the orchestrator loop. Returns when the event broadcast
    /// closes (engine shutdown). Does not return on transient `Lagged`
    /// — filler is cosmetic, missing a few events between fires is
    /// fine, we resync on the next event we do see.
    pub async fn run(mut self) {
        loop {
            // Wait for the signal to arm.
            match self.events.recv().await {
                Ok(EngineEvent::SpeechEnded { .. }) => {
                    self.armed_cycle().await;
                }
                Ok(_) => {} // ignore; not the arming trigger
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return,
            }
        }
    }

    /// Single armed cycle: wait out the grace window, then (if nothing
    /// cancelled it) play one filler phrase. Returns to idle when done.
    async fn armed_cycle(&mut self) {
        let grace = tokio::time::sleep(self.grace_window);
        tokio::pin!(grace);

        // Wait for grace timer, cancelled by any of:
        //   * TtsChunkReady (real audio arrived — no filler needed)
        //   * SpeechStarted (user spoke again)
        //   * event channel closed
        loop {
            tokio::select! {
                biased;
                _ = &mut grace => break, // timer expired → play
                ev = self.events.recv() => match ev {
                    Ok(EngineEvent::TtsChunkReady { .. }) => return,
                    Ok(EngineEvent::SpeechStarted { .. }) => return,
                    Ok(_) => continue,
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => return,
                }
            }
        }

        self.play_phrase().await;
    }

    /// Push one phrase to the sink, one frame at a time, honouring
    /// cancellation after every frame.
    async fn play_phrase(&mut self) {
        let frames = match self.bank.pick() {
            Some(f) => f,
            None => return,
        };
        // Take a fresh generation so a barge during filler flushes the
        // sink and our cancellation check picks it up. Mirrors the
        // greeting path — each filler "utterance" is its own turn as
        // far as barge semantics go.
        let turn_id = self.barge.reset_for_new_generation();

        let start = std::time::Instant::now();
        for frame in frames.iter() {
            if start.elapsed() >= self.max_play_duration {
                tracing::debug!(
                    "filler: max play duration reached after {:?}; stopping",
                    self.max_play_duration
                );
                break;
            }
            // Drain any events that accumulated while we slept; bail on
            // cancellation signals before pushing the next frame.
            loop {
                match self.events.try_recv() {
                    Ok(EngineEvent::TtsChunkReady { .. })
                    | Ok(EngineEvent::SpeechStarted { .. }) => return,
                    Ok(_) => continue,
                    Err(broadcast::error::TryRecvError::Empty) => break,
                    Err(broadcast::error::TryRecvError::Lagged(_)) => continue,
                    Err(broadcast::error::TryRecvError::Closed) => return,
                }
            }
            if self.barge.generation() != turn_id {
                // Some other producer bumped the generation (real TTS
                // started, or a barge landed). Stop pushing.
                return;
            }
            if let Err(e) = self.sink.push_frame(frame) {
                tracing::warn!("filler: sink rejected frame: {e}");
                return;
            }
            // Sleep roughly one frame's duration so cancellation latency
            // is bounded by frame size, not phrase length.
            tokio::time::sleep(frame.duration()).await;
        }
    }
}

/// Pre-render a phrase list through a `TtsProvider` into sink-rate
/// frames. Blocks the calling thread — run once at engine boot before
/// the TTS provider moves into the worker task. Phrases that synthesise
/// to zero samples are skipped (don't bother the orchestrator with
/// silent "phrases").
pub fn prerender_phrases<T: crate::inference::tts::TtsProvider>(
    tts: &mut T,
    phrases: &[String],
    sink_rate: u32,
) -> FillerBank {
    use crate::audio::Resampler;

    let mut bank = FillerBank {
        phrases: Vec::with_capacity(phrases.len()),
    };

    for phrase in phrases.iter().filter(|p| !p.trim().is_empty()) {
        let mut out: Vec<AudioFrame> = Vec::new();
        let mut resampler: Option<(u32, Resampler)> = None;
        let synth_res = tts.synthesize_stream(phrase, &mut |frame| {
            let adapted = if frame.sample_rate == sink_rate {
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
                            tracing::warn!(
                                "filler prerender: resampler init failed \
                                 ({src_rate}→{sink_rate}): {e}"
                            );
                            return false;
                        }
                    }
                }
                let (_, rs) = resampler.as_mut().unwrap();
                let samples = rs.process(&frame.samples);
                if samples.is_empty() {
                    return true; // keep accumulating filter state
                }
                AudioFrame::new_mono(samples, sink_rate)
            };
            if !adapted.samples.is_empty() {
                out.push(adapted);
            }
            true
        });
        if let Some((_, mut rs)) = resampler {
            let tail = rs.flush();
            if !tail.is_empty() {
                out.push(AudioFrame::new_mono(tail, sink_rate));
            }
        }
        match synth_res {
            Ok(()) if !out.is_empty() => {
                bank.phrases.push(Arc::<[AudioFrame]>::from(out));
            }
            Ok(()) => {
                tracing::warn!(
                    "filler prerender: phrase {phrase:?} produced no audio; skipping"
                );
            }
            Err(e) => {
                tracing::warn!("filler prerender: synth for {phrase:?} failed: {e}");
            }
        }
    }

    bank
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::test_support::CapturingSink;

    fn make_frame(n_samples: usize, rate: u32) -> AudioFrame {
        AudioFrame::new_mono(vec![0.1; n_samples], rate)
    }

    fn mk_bank(phrases: Vec<Vec<AudioFrame>>) -> FillerBank {
        FillerBank {
            phrases: phrases
                .into_iter()
                .map(|v| Arc::<[AudioFrame]>::from(v))
                .collect(),
        }
    }

    #[test]
    fn empty_bank_pick_returns_none() {
        let bank = FillerBank { phrases: vec![] };
        assert!(bank.is_empty());
        assert!(bank.pick().is_none());
    }

    #[test]
    fn pick_returns_only_non_empty_phrase_when_others_are_empty() {
        let bank = mk_bank(vec![vec![], vec![make_frame(8, 16_000)], vec![]]);
        for _ in 0..20 {
            let got = bank.pick().expect("one live phrase");
            assert_eq!(got.len(), 1);
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn fires_after_grace_when_no_tts_arrives() {
        let (tx, rx) = broadcast::channel::<EngineEvent>(32);
        let sink = Arc::new(CapturingSink::new(16_000, 1));
        let orch = FillerOrchestrator {
            bank: mk_bank(vec![vec![make_frame(160, 16_000), make_frame(160, 16_000)]]),
            sink: sink.clone() as Arc<dyn AudioSink>,
            barge: BargeInController::new(),
            events: rx,
            grace_window: Duration::from_millis(100),
            max_play_duration: Duration::from_secs(30),
        };
        let handle = tokio::spawn(orch.run());

        tx.send(EngineEvent::SpeechEnded {
            at: std::time::Instant::now(),
        })
        .unwrap();

        // Advance past grace + enough to cover two ~10-ms frames.
        tokio::time::sleep(Duration::from_millis(140)).await;

        let frames = sink.frames();
        assert!(
            !frames.is_empty(),
            "expected filler frames on sink after grace window; got {}",
            frames.len()
        );
        handle.abort();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cancelled_by_tts_chunk_ready_before_grace_expires() {
        let (tx, rx) = broadcast::channel::<EngineEvent>(32);
        let sink = Arc::new(CapturingSink::new(16_000, 1));
        let orch = FillerOrchestrator {
            bank: mk_bank(vec![vec![make_frame(160, 16_000)]]),
            sink: sink.clone() as Arc<dyn AudioSink>,
            barge: BargeInController::new(),
            events: rx,
            grace_window: Duration::from_millis(500),
            max_play_duration: Duration::from_secs(30),
        };
        let handle = tokio::spawn(orch.run());

        tx.send(EngineEvent::SpeechEnded {
            at: std::time::Instant::now(),
        })
        .unwrap();
        // Before grace expires, real TTS arrives.
        tokio::time::sleep(Duration::from_millis(50)).await;
        tx.send(EngineEvent::TtsChunkReady {
            turn_id: 1,
            samples: 100,
            duration_ms: 10,
            at: std::time::Instant::now(),
        })
        .unwrap();

        // Let time pass well beyond grace.
        tokio::time::sleep(Duration::from_millis(600)).await;
        assert!(
            sink.frames().is_empty(),
            "filler should be cancelled by TtsChunkReady; got {} frames",
            sink.frames().len()
        );
        handle.abort();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cancelled_by_speech_started_during_arm() {
        let (tx, rx) = broadcast::channel::<EngineEvent>(32);
        let sink = Arc::new(CapturingSink::new(16_000, 1));
        let orch = FillerOrchestrator {
            bank: mk_bank(vec![vec![make_frame(160, 16_000)]]),
            sink: sink.clone() as Arc<dyn AudioSink>,
            barge: BargeInController::new(),
            events: rx,
            grace_window: Duration::from_millis(500),
            max_play_duration: Duration::from_secs(30),
        };
        let handle = tokio::spawn(orch.run());

        tx.send(EngineEvent::SpeechEnded {
            at: std::time::Instant::now(),
        })
        .unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        tx.send(EngineEvent::SpeechStarted {
            at: std::time::Instant::now(),
        })
        .unwrap();

        tokio::time::sleep(Duration::from_millis(600)).await;
        assert!(
            sink.frames().is_empty(),
            "filler should be cancelled by SpeechStarted"
        );
        handle.abort();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn consecutive_speech_ended_fires_twice() {
        // Ensures we loop back to idle after playing, not get stuck in
        // a one-shot state.
        let (tx, rx) = broadcast::channel::<EngineEvent>(32);
        let sink = Arc::new(CapturingSink::new(16_000, 1));
        let orch = FillerOrchestrator {
            bank: mk_bank(vec![vec![make_frame(80, 16_000)]]), // ~5ms frame
            sink: sink.clone() as Arc<dyn AudioSink>,
            barge: BargeInController::new(),
            events: rx,
            grace_window: Duration::from_millis(20),
            max_play_duration: Duration::from_secs(30),
        };
        let handle = tokio::spawn(orch.run());

        tx.send(EngineEvent::SpeechEnded {
            at: std::time::Instant::now(),
        })
        .unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;
        let first = sink.frames().len();
        assert!(first >= 1, "first fire produced no frames");

        tx.send(EngineEvent::SpeechEnded {
            at: std::time::Instant::now(),
        })
        .unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;
        let second = sink.frames().len();
        assert!(
            second > first,
            "second SpeechEnded should trigger another fire; first={first} second={second}"
        );
        handle.abort();
    }

    #[test]
    fn prerender_produces_one_bank_entry_per_nonempty_phrase() {
        use crate::inference::tts::SineToneTts;
        let mut tts = SineToneTts::new(16_000);
        let phrases = vec![
            "hmm".to_string(),
            "".to_string(), // should be skipped
            "  ".to_string(), // whitespace-only skipped
            "one moment".to_string(),
        ];
        let bank = prerender_phrases(&mut tts, &phrases, 16_000);
        assert_eq!(
            bank.phrases.len(),
            2,
            "expected 2 live phrases, got {}",
            bank.phrases.len()
        );
        for p in &bank.phrases {
            assert!(!p.is_empty());
        }
    }

    #[test]
    fn prerender_resamples_when_sink_rate_differs() {
        use crate::inference::tts::SineToneTts;
        let mut tts = SineToneTts::new(16_000);
        let bank = prerender_phrases(&mut tts, &["hi there".to_string()], 48_000);
        assert_eq!(bank.phrases.len(), 1);
        for frame in bank.phrases[0].iter() {
            assert_eq!(
                frame.sample_rate, 48_000,
                "every prerendered frame must be at sink rate"
            );
        }
    }
}
