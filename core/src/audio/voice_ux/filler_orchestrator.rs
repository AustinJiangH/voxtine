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

    /// Events that mean "stop filler immediately". Used by both the
    /// Armed and Playing states.
    ///
    /// * `TtsSynthesisStarted` — the TTS worker accepted the first
    ///   real-response sentence. Synthesis can take 300-500 ms before
    ///   the first chunk surfaces; without this trigger, filler would
    ///   keep playing into the start of the reply.
    /// * `TtsChunkReady` — real audio is actually hitting the sink.
    ///   Redundant when `TtsSynthesisStarted` already fired but
    ///   cheap to check and harmless.
    /// * `SpeechStarted` — user started talking again. Filler is
    ///   about to be flushed by the normal barge path; bail first.
    /// * `EngineStopped` — engine shutdown. Hand back control fast.
    fn event_cancels(ev: &EngineEvent) -> bool {
        matches!(
            ev,
            EngineEvent::TtsSynthesisStarted { .. }
                | EngineEvent::TtsChunkReady { .. }
                | EngineEvent::SpeechStarted { .. }
                | EngineEvent::EngineStopped { .. }
        )
    }

    /// Single armed cycle: wait out the grace window, then (if nothing
    /// cancelled it) play one filler phrase. Returns to idle when done.
    async fn armed_cycle(&mut self) {
        let grace = tokio::time::sleep(self.grace_window);
        tokio::pin!(grace);

        // In addition to events, poll `barge.is_aborted()` at a steady
        // cadence. The pipeline calls `barge.trigger()` on
        // `end_conversation` (and on a user barge-in that pre-dates
        // `SpeechStarted`); trigger doesn't emit an event, so without
        // a poll we'd happily wait out the grace timer and start
        // playing filler into a finished conversation.
        let mut poll = tokio::time::interval(std::time::Duration::from_millis(50));
        poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        // Skip the immediate tick so the first poll fires after 50 ms,
        // not at t=0.
        poll.tick().await;

        loop {
            tokio::select! {
                biased;
                _ = &mut grace => break, // timer expired → play
                _ = poll.tick() => {
                    if self.barge.is_aborted() {
                        return;
                    }
                }
                ev = self.events.recv() => match ev {
                    Ok(ref e) if Self::event_cancels(e) => return,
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
        // Snapshot the current generation so any subsequent bump —
        // from the pipeline starting a new turn, or a barge — cancels
        // our push loop. We deliberately do NOT call
        // `reset_for_new_generation()` here: that would clear the
        // `aborted` flag that in-flight LLM / TTS producers poll,
        // letting them run past a user barge.
        let turn_id = self.barge.generation();

        let start = std::time::Instant::now();
        for frame in frames.iter() {
            if start.elapsed() >= self.max_play_duration {
                tracing::debug!(
                    "filler: max play duration reached after {:?}; stopping",
                    self.max_play_duration
                );
                break;
            }
            // Drain any events that accumulated while we slept; bail
            // on cancellation signals before pushing the next frame.
            loop {
                match self.events.try_recv() {
                    Ok(ref e) if Self::event_cancels(e) => return,
                    Ok(_) => continue,
                    Err(broadcast::error::TryRecvError::Empty) => break,
                    Err(broadcast::error::TryRecvError::Lagged(_)) => continue,
                    Err(broadcast::error::TryRecvError::Closed) => return,
                }
            }
            // Two generation-related checks:
            //   * Generation bumped out from under us (real TTS
            //     turn started, or a barge landed).
            //   * Abort flag set but generation happened to stay the
            //     same (shouldn't happen with current primitives, but
            //     belt-and-braces — costs nothing).
            if self.barge.generation() != turn_id || self.barge.is_aborted() {
                return;
            }
            if let Err(e) = self.sink.push_frame(frame) {
                tracing::warn!("filler: sink rejected frame: {e}");
                return;
            }
            // Sleep roughly one frame's duration so cancellation
            // latency is bounded by frame size, not phrase length.
            tokio::time::sleep(frame.duration()).await;
        }
    }
}

/// Pre-render a phrase list through a `TtsProvider` into sink-rate
/// frames. Blocks the calling thread — run once at engine boot before
/// the TTS provider moves into the worker task. Phrases that synthesise
/// to zero samples are skipped (don't bother the orchestrator with
/// silent "phrases").
pub fn prerender_phrases<T: crate::inference::traits::TtsProvider>(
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

    /// Spawn an orchestrator with the given bank + shared state.
    /// Returns the event sender, the sink, the barge (for tests that
    /// trigger a barge manually), and a join handle.
    fn spawn_orch(
        bank: FillerBank,
        grace: Duration,
    ) -> (
        broadcast::Sender<EngineEvent>,
        Arc<CapturingSink>,
        BargeInController,
        tokio::task::JoinHandle<()>,
    ) {
        let (tx, rx) = broadcast::channel::<EngineEvent>(32);
        let sink = Arc::new(CapturingSink::new(16_000, 1));
        let barge = BargeInController::new();
        let orch = FillerOrchestrator {
            bank,
            sink: sink.clone() as Arc<dyn AudioSink>,
            barge: barge.clone(),
            events: rx,
            grace_window: grace,
            max_play_duration: Duration::from_secs(30),
        };
        let handle = tokio::spawn(orch.run());
        (tx, sink, barge, handle)
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn fires_after_grace_when_no_tts_arrives() {
        let (tx, sink, _barge, handle) = spawn_orch(
            mk_bank(vec![vec![make_frame(160, 16_000), make_frame(160, 16_000)]]),
            Duration::from_millis(100),
        );

        tx.send(EngineEvent::SpeechEnded {
            at: std::time::Instant::now().into(),
        })
        .unwrap();

        tokio::time::sleep(Duration::from_millis(140)).await;
        assert!(
            !sink.frames().is_empty(),
            "expected filler frames on sink after grace window"
        );
        handle.abort();
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn cancelled_by_tts_chunk_ready_before_grace_expires() {
        let (tx, sink, _barge, handle) = spawn_orch(
            mk_bank(vec![vec![make_frame(160, 16_000)]]),
            Duration::from_millis(500),
        );

        tx.send(EngineEvent::SpeechEnded {
            at: std::time::Instant::now().into(),
        })
        .unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        tx.send(EngineEvent::TtsChunkReady {
            turn_id: 1,
            samples: 100,
            duration_ms: 10,
            at: std::time::Instant::now().into(),
        })
        .unwrap();

        tokio::time::sleep(Duration::from_millis(600)).await;
        assert!(
            sink.frames().is_empty(),
            "filler should be cancelled by TtsChunkReady"
        );
        handle.abort();
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn cancelled_by_tts_synthesis_started_before_grace_expires() {
        // Regression: TtsSynthesisStarted fires BEFORE TtsChunkReady
        // (the backend may take 300-500ms to produce the first chunk).
        // Without this trigger, filler plays into the start of the
        // reply.
        let (tx, sink, _barge, handle) = spawn_orch(
            mk_bank(vec![vec![make_frame(160, 16_000)]]),
            Duration::from_millis(500),
        );

        tx.send(EngineEvent::SpeechEnded {
            at: std::time::Instant::now().into(),
        })
        .unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        tx.send(EngineEvent::TtsSynthesisStarted {
            turn_id: 1,
            sentence: "hello".into(),
            at: std::time::Instant::now().into(),
        })
        .unwrap();

        tokio::time::sleep(Duration::from_millis(600)).await;
        assert!(
            sink.frames().is_empty(),
            "filler should be cancelled by TtsSynthesisStarted"
        );
        handle.abort();
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn cancelled_by_speech_started_during_arm() {
        let (tx, sink, _barge, handle) = spawn_orch(
            mk_bank(vec![vec![make_frame(160, 16_000)]]),
            Duration::from_millis(500),
        );
        tx.send(EngineEvent::SpeechEnded {
            at: std::time::Instant::now().into(),
        })
        .unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        tx.send(EngineEvent::SpeechStarted {
            at: std::time::Instant::now().into(),
        })
        .unwrap();

        tokio::time::sleep(Duration::from_millis(600)).await;
        assert!(
            sink.frames().is_empty(),
            "filler should be cancelled by SpeechStarted"
        );
        handle.abort();
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn cancelled_by_barge_trigger_during_arm() {
        // Regression: the pipeline's `handle_end_conversation` calls
        // `barge.trigger()` but does NOT emit an event. The Armed
        // state needs a periodic poll of `is_aborted()` to catch this.
        let (tx, sink, barge, handle) = spawn_orch(
            mk_bank(vec![vec![make_frame(160, 16_000)]]),
            Duration::from_millis(500),
        );

        tx.send(EngineEvent::SpeechEnded {
            at: std::time::Instant::now().into(),
        })
        .unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;
        barge.trigger();

        tokio::time::sleep(Duration::from_millis(600)).await;
        assert!(
            sink.frames().is_empty(),
            "filler should be cancelled by barge.trigger() during Armed (end_conversation path)"
        );
        handle.abort();
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn cancelled_by_tts_chunk_ready_during_play() {
        // Regression: Playing state must respond to cancellation. Use
        // a bank with many frames so the player is mid-push when the
        // cancel arrives.
        let frames: Vec<AudioFrame> = (0..20).map(|_| make_frame(160, 16_000)).collect();
        let (tx, sink, _barge, handle) =
            spawn_orch(mk_bank(vec![frames]), Duration::from_millis(20));

        tx.send(EngineEvent::SpeechEnded {
            at: std::time::Instant::now().into(),
        })
        .unwrap();
        // Let it start playing (grace expires + at least one frame).
        tokio::time::sleep(Duration::from_millis(40)).await;
        let before = sink.frames().len();
        assert!(before >= 1, "expected Playing state to push ≥1 frame");

        tx.send(EngineEvent::TtsChunkReady {
            turn_id: 1,
            samples: 100,
            duration_ms: 10,
            at: std::time::Instant::now().into(),
        })
        .unwrap();

        // Give the orchestrator time to see the event and bail.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let after = sink.frames().len();

        // Full phrase would be 20 frames; we should see far fewer.
        assert!(
            after < 20,
            "filler should have stopped mid-play after TtsChunkReady; got {after}/20 frames"
        );
        handle.abort();
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn cancelled_by_speech_started_during_play() {
        let frames: Vec<AudioFrame> = (0..20).map(|_| make_frame(160, 16_000)).collect();
        let (tx, sink, _barge, handle) =
            spawn_orch(mk_bank(vec![frames]), Duration::from_millis(20));

        tx.send(EngineEvent::SpeechEnded {
            at: std::time::Instant::now().into(),
        })
        .unwrap();
        tokio::time::sleep(Duration::from_millis(40)).await;
        tx.send(EngineEvent::SpeechStarted {
            at: std::time::Instant::now().into(),
        })
        .unwrap();

        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            sink.frames().len() < 20,
            "filler should have stopped mid-play after SpeechStarted"
        );
        handle.abort();
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn cancelled_by_barge_trigger_during_play() {
        let frames: Vec<AudioFrame> = (0..20).map(|_| make_frame(160, 16_000)).collect();
        let (tx, sink, barge, handle) =
            spawn_orch(mk_bank(vec![frames]), Duration::from_millis(20));

        tx.send(EngineEvent::SpeechEnded {
            at: std::time::Instant::now().into(),
        })
        .unwrap();
        tokio::time::sleep(Duration::from_millis(40)).await;
        barge.trigger();

        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            sink.frames().len() < 20,
            "filler should have stopped mid-play after barge.trigger()"
        );
        handle.abort();
    }

    /// Regression test for the barge-flag correctness hole surfaced
    /// in review: filler must NOT clear the `aborted` flag that LLM /
    /// TTS producers poll. If it did, a user barge would be silently
    /// un-aborted whenever filler ran next.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn play_phrase_preserves_aborted_flag() {
        let frames: Vec<AudioFrame> = (0..5).map(|_| make_frame(160, 16_000)).collect();
        let (tx, _sink, barge, handle) =
            spawn_orch(mk_bank(vec![frames]), Duration::from_millis(20));

        // Simulate a user barge that set aborted + bumped generation.
        barge.trigger();
        assert!(barge.is_aborted());
        let gen_after_trigger = barge.generation();

        // Now arm filler. It should NOT play (aborted is set; the
        // Armed poll catches it), and — critically — must not call
        // reset_for_new_generation which would clear `aborted`.
        tx.send(EngineEvent::SpeechEnded {
            at: std::time::Instant::now().into(),
        })
        .unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;

        assert!(
            barge.is_aborted(),
            "filler must not clear the aborted flag"
        );
        assert_eq!(
            barge.generation(),
            gen_after_trigger,
            "filler must not bump generation in the armed-then-aborted path"
        );
        handle.abort();
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn consecutive_speech_ended_fires_twice() {
        // Ensures we loop back to idle after playing, not get stuck in
        // a one-shot state.
        let (tx, sink, _barge, handle) = spawn_orch(
            mk_bank(vec![vec![make_frame(80, 16_000)]]), // ~5ms frame
            Duration::from_millis(20),
        );

        tx.send(EngineEvent::SpeechEnded {
            at: std::time::Instant::now().into(),
        })
        .unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;
        let first = sink.frames().len();
        assert!(first >= 1, "first fire produced no frames");

        tx.send(EngineEvent::SpeechEnded {
            at: std::time::Instant::now().into(),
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
        use crate::inference::traits::SineToneTts;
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
        use crate::inference::traits::SineToneTts;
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
