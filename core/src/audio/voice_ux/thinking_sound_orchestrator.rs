//! Thinking-sound orchestrator.
//!
//! Loops a soft ambient sound through the audio sink while we wait
//! for the first real TTS frame to land. Distinct from the filler
//! orchestrator (which plays one short phrase and stops); this one
//! masks arbitrarily long synthesis waits by looping continuously.
//! Mirrors voixful's `_await_first_audio` helper at
//! `voixful/src/voixful/turn_pipeline.py:189-222`.
//!
//! ## State machine
//!
//! ```text
//! Idle ──SpeechEnded──▶ Armed ──grace expires──▶ Looping ──cancel──▶ Idle
//!                         │                          │
//!                         ├── TtsChunkReady ─────────┤   (real audio out → stop)
//!                         ├── SpeechStarted ─────────┤   (user spoke → stop)
//!                         └── EngineStopped ─────────┘   (shutdown)
//! ```
//!
//! ## Why `TtsChunkReady`, not `TtsSynthesisStarted`
//!
//! `TtsSynthesisStarted` fires when the synth task accepts the
//! request — *before* any audio reaches the sink. If we cancelled
//! on that, we'd cut the loop and play silence for the (potentially
//! multi-second) gap between synth-start and first-frame. The whole
//! point of the loop is to fill *that* gap, so we wait for the
//! first real chunk to actually appear.

use crate::audio::voice_ux::thinking_sound::ThinkingSoundBuffer;
use crate::audio::{AudioSink, BargeInController};
use crate::event::EngineEvent;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::broadcast;

pub struct ThinkingSoundOrchestrator {
    pub buffer: ThinkingSoundBuffer,
    pub sink: Arc<dyn AudioSink>,
    pub barge: BargeInController,
    pub events: broadcast::Receiver<EngineEvent>,
    pub grace_window: Duration,
}

impl ThinkingSoundOrchestrator {
    pub async fn run(mut self) {
        loop {
            match self.events.recv().await {
                Ok(EngineEvent::SpeechEnded { .. }) => self.armed_cycle().await,
                Ok(_) => {}
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return,
            }
        }
    }

    /// Events that mean "stop looping and return to idle". Same set
    /// as the filler orchestrator EXCEPT we don't cancel on
    /// `TtsSynthesisStarted` — see the module-level comment for why.
    fn event_cancels(ev: &EngineEvent) -> bool {
        matches!(
            ev,
            EngineEvent::TtsChunkReady { .. }
                | EngineEvent::SpeechStarted { .. }
                | EngineEvent::EngineStopped { .. }
        )
    }

    async fn armed_cycle(&mut self) {
        // Grace window: don't bother starting the loop for fast turns
        // (anything faster than `grace_window` doesn't need masking
        // and would just flicker).
        let grace = tokio::time::sleep(self.grace_window);
        tokio::pin!(grace);

        let mut poll = tokio::time::interval(Duration::from_millis(50));
        poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        poll.tick().await;

        loop {
            tokio::select! {
                biased;
                _ = &mut grace => break,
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

        self.loop_buffer().await;
    }

    /// Push frames in a loop until something cancels us. Frame
    /// granularity bounds cancel latency to one frame's duration
    /// (typically ~50 ms — short enough that a TTS chunk landing
    /// while the loop is mid-frame doesn't audibly overlap).
    async fn loop_buffer(&mut self) {
        // Snapshot the current generation. A bump (real TTS turn
        // started, or a barge) cancels our push loop. We deliberately
        // do NOT call `reset_for_new_generation()` — same reasoning
        // as the filler: clearing `aborted` would let in-flight
        // producers run past a user barge.
        let turn_id = self.barge.generation();
        let mut idx = 0usize;
        let frames = &self.buffer.frames;

        loop {
            // Drain queued events; bail on cancel before the next push.
            loop {
                match self.events.try_recv() {
                    Ok(ref e) if Self::event_cancels(e) => return,
                    Ok(_) => continue,
                    Err(broadcast::error::TryRecvError::Empty) => break,
                    Err(broadcast::error::TryRecvError::Lagged(_)) => continue,
                    Err(broadcast::error::TryRecvError::Closed) => return,
                }
            }
            if self.barge.generation() != turn_id || self.barge.is_aborted() {
                return;
            }

            let frame = &frames[idx % frames.len()];
            if let Err(e) = self.sink.push_frame(frame) {
                tracing::warn!("thinking-sound: sink rejected frame: {e}");
                return;
            }
            idx = idx.wrapping_add(1);
            tokio::time::sleep(frame.duration()).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::test_support::CapturingSink;
    use crate::audio::voice_ux::thinking_sound::ThinkingSoundConfig;
    use crate::media::AudioFrame;

    fn frame(n: usize, rate: u32) -> AudioFrame {
        AudioFrame::new_mono(vec![0.1; n], rate)
    }

    fn build_buffer(rate: u32) -> ThinkingSoundBuffer {
        use crate::audio::voice_ux::thinking_sound::ThinkingSoundBuildOutcome;
        let cfg = ThinkingSoundConfig::frames(vec![frame(2400, rate), frame(2400, rate)]);
        match ThinkingSoundBuffer::build(&cfg, rate) {
            ThinkingSoundBuildOutcome::Buffer(b) => b,
            _ => panic!("expected Buffer outcome"),
        }
    }

    fn make_orchestrator(
        rate: u32,
        grace_ms: u64,
    ) -> (
        ThinkingSoundOrchestrator,
        Arc<CapturingSink>,
        broadcast::Sender<EngineEvent>,
        BargeInController,
    ) {
        let sink = Arc::new(CapturingSink::new(rate, 1));
        let (tx, rx) = broadcast::channel(64);
        let barge = BargeInController::new();
        let orch = ThinkingSoundOrchestrator {
            buffer: build_buffer(rate),
            sink: sink.clone() as Arc<dyn AudioSink>,
            barge: barge.clone(),
            events: rx,
            grace_window: Duration::from_millis(grace_ms),
        };
        (orch, sink, tx, barge)
    }

    fn chunk_ready_event() -> EngineEvent {
        EngineEvent::TtsChunkReady {
            turn_id: 0,
            samples: 0,
            duration_ms: 0,
            at: std::time::Instant::now().into(),
        }
    }

    fn speech_ended_event() -> EngineEvent {
        EngineEvent::SpeechEnded {
            at: std::time::Instant::now().into(),
        }
    }

    #[tokio::test]
    async fn loops_until_tts_chunk_ready() {
        let (orch, sink, tx, _barge) = make_orchestrator(24_000, 50);
        let handle = tokio::spawn(orch.run());

        let _ = tx.send(speech_ended_event());
        // Wait past grace + a couple of frames.
        tokio::time::sleep(Duration::from_millis(250)).await;
        let _ = tx.send(chunk_ready_event());
        tokio::time::sleep(Duration::from_millis(150)).await;
        handle.abort();

        assert!(
            !sink.frames().is_empty(),
            "loop should have pushed at least one frame before cancellation"
        );
    }

    #[tokio::test]
    async fn does_not_play_when_cancelled_during_grace() {
        let (orch, sink, tx, _barge) = make_orchestrator(24_000, 500);
        let handle = tokio::spawn(orch.run());

        let _ = tx.send(speech_ended_event());
        // Cancel before grace expires.
        tokio::time::sleep(Duration::from_millis(50)).await;
        let _ = tx.send(chunk_ready_event());
        tokio::time::sleep(Duration::from_millis(550)).await;
        handle.abort();

        assert!(
            sink.frames().is_empty(),
            "cancellation during grace should suppress playback entirely"
        );
    }

    #[tokio::test]
    async fn barge_aborts_loop() {
        let (orch, sink, tx, barge) = make_orchestrator(24_000, 50);
        let handle = tokio::spawn(orch.run());

        let _ = tx.send(speech_ended_event());
        tokio::time::sleep(Duration::from_millis(200)).await;
        let pre = sink.frames().len();
        barge.trigger();
        tokio::time::sleep(Duration::from_millis(200)).await;
        let post = sink.frames().len();
        handle.abort();

        // The barge calls flush() on registered sinks (CapturingSink's
        // Flushable impl clears its buffer) AND triggers the
        // generation bump that makes our loop bail. Either way we
        // should observe the buffer not growing past pre+1.
        assert!(
            post <= pre + 1,
            "expected loop to stop within ~1 frame of barge; pre={pre} post={post}"
        );
    }
}
