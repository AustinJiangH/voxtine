//! Shared TTS subsystem — synth task + playback task.
//!
//! Lifted out of `engine::direct` so both `EngineBuilder` (Direct) and
//! `BrainEngineBuilder` (Agent) can spawn the same pipelined TTS plumbing
//! instead of carrying drift-prone parallel implementations. The two
//! engines used to ship completely separate TTS pipelines that did
//! nearly the same job: Direct ran a pipelined synth+playback split with
//! `spawn_blocking` (correct — TTS is CPU-heavy), Agent ran a single
//! combined task with a naked `.await` (which blocked the runtime under
//! load and had no `Prerendered` variant). Phase A of the engine
//! unification refactor consolidates both onto this module.
//!
//! ## Pipeline shape
//!
//! Two cooperating tasks. Synth produces frames; playback drains them
//! to the sink.
//!
//! **Frames stream end-to-end**, not batched. Backends like Kokoro and
//! Piper emit multiple frames per LLM sentence (Kokoro splits the input
//! on sentence terminators, Piper chunks within phoneme batches) —
//! buffering them into a `Vec<AudioFrame>` and waiting for synthesis to
//! FINISH before pushing any to the sink delays first-audio by the
//! entire synthesis time of the first sentence. With Kokoro taking
//! ~3-4s for a multi-clause greeting, the user sees multi-second silence
//! after clicking start.
//!
//! The fix: a per-sentence frame channel. Synth's callback pushes each
//! resampled frame to `frame_tx` immediately; playback's
//! `frame_rx.recv()` returns each frame as it arrives. First audio
//! reaches the sink as soon as the first chunk is produced — typically
//! <1s after synth begins.
//!
//! Inter-sentence pipelining still works: synth task awaits
//! spawn_blocking which only completes when the synth callback returns,
//! but playback runs concurrently draining frames. Synth can hand off
//! the frame_rx for sentence N+1 (capacity 2) before playback has
//! finished sentence N.
//!
//! ## Cancellation
//!
//! * synth callback checks `barge.generation()` per frame; returns
//!   false to stop synthesis cleanly.
//! * `blocking_send` returns Err when the playback task drops its
//!   receiver (also a stop signal).
//! * playback's frame loop checks generation per frame and exits early
//!   if the sentence's turn is stale.

use crate::audio::{AudioSink, BargeInController, Resampler};
use crate::event::EngineEvent;
use crate::inference::traits::TtsProvider;
use crate::media::AudioFrame;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{broadcast, mpsc};
use tokio::task::JoinHandle;

/// Work item handed from the event consumer (or
/// `RunningEngine::start_conversation`) to the TTS worker.
///
/// Two variants:
/// * **`Synthesize`** — normal LLM-driven path. The synth task runs
///   the TTS backend on `text` and streams resampled frames to
///   playback.
/// * **`Prerendered`** — short-circuit for audio that was synthesized
///   ahead of time (the greeting, today). The synth task skips the
///   TTS backend entirely and pushes the pre-baked frames straight
///   to the playback channel — first audio reaches the sink with
///   zero synthesis latency. Mirrors voixful's "cache the greeting
///   at session init" pattern.
/// * **`SetVoice`** — control plane: hot-swap the cloning reference
///   without rebuilding the engine. No turn_id (this isn't a
///   speaking turn) and no playback handoff. The synth task
///   processes it inline (between Synthesize requests) so the
///   queued ordering is "current turn finishes with old voice, next
///   turn uses new voice." Callers that want the swap to take
///   effect mid-utterance must barge first.
pub(crate) enum SynthRequest {
    Synthesize {
        text: String,
        turn_id: u64,
    },
    Prerendered {
        frames: Arc<[AudioFrame]>,
        turn_id: u64,
        /// Display label for the broadcast event so the UI knows
        /// what was spoken (matches the `text` field shape of the
        /// `Synthesize` variant in TtsSynthesisStarted).
        label: String,
    },
    /// Hot-swap the cloning voice on the running TTS provider.
    /// Gated on `voice-reference` because the parameter type lives
    /// there. Engines built without that feature don't support any
    /// cloning architecture and have nothing to swap.
    #[cfg(feature = "voice-reference")]
    SetVoice {
        reference: crate::inference::voice::VoiceReference,
    },
}

impl SynthRequest {
    /// Turn id for requests that drive a playback turn. `None` for
    /// control-plane requests like `SetVoice` that don't produce
    /// audio.
    pub(crate) fn turn_id(&self) -> Option<u64> {
        match self {
            Self::Synthesize { turn_id, .. } | Self::Prerendered { turn_id, .. } => Some(*turn_id),
            #[cfg(feature = "voice-reference")]
            Self::SetVoice { .. } => None,
        }
    }
}

/// Synth → playback handoff. Carries the receiver end of a
/// per-sentence frame stream — the synth task pushes each
/// resampled (sink-rate) frame to its companion `frame_tx` as
/// it's produced, and playback drains via `frame_rx.recv()`.
/// When synth completes (or aborts), it drops `frame_tx` and
/// playback's recv returns None, signalling end-of-sentence.
pub(crate) struct PlaybackRequest {
    pub(crate) turn_id: u64,
    pub(crate) frame_rx: mpsc::Receiver<AudioFrame>,
}

/// Handles + sender returned by `spawn`. The engine stores the join
/// handles so it can abort them on shutdown, and clones `synth_tx`
/// into wherever sentences are produced (event consumer, greeting
/// dispatch, future filler/thinking-sound code).
pub(crate) struct SynthWorkerHandle {
    pub(crate) synth_tx: mpsc::Sender<SynthRequest>,
    pub(crate) synth_task: JoinHandle<()>,
    pub(crate) playback_task: JoinHandle<()>,
}

/// Spawn the synth + playback tasks and return handles.
///
/// Internally creates the `SynthRequest` mpsc (capacity 32 — sized
/// for typical sentence backlogs) and the `PlaybackRequest` mpsc
/// (capacity 2 = currently-playing + one queued). Both tasks share
/// the same `BargeInController` so per-frame `generation()` checks
/// abort a turn the moment the user barges in.
///
/// A third "speech-watchdog" task fans the per-frame ping stream
/// from the playback task into `TtsPlaybackStarted` / `TtsPlaybackEnded`
/// boundary events. The watchdog debounces inter-sentence gaps
/// (~200 ms) so a multi-sentence response surfaces as one speaking
/// period — consumers driving avatar / orb state don't have to
/// stitch sentence-level events themselves. The watchdog auto-
/// exits when the playback task drops its sender on shutdown.
///
/// `stream_amplitude` (off by default) gates the high-volume
/// `TtsAmplitude` stream — ~50 events/s during speech, useful for
/// lip-sync / orb-pulse but unnecessary for the voxtine app
/// itself. Boundary events are always on regardless.
pub(crate) fn spawn<T: TtsProvider + Send + 'static>(
    tts: T,
    sink: Arc<dyn AudioSink>,
    barge: BargeInController,
    broadcast_tx: broadcast::Sender<EngineEvent>,
    stream_amplitude: bool,
) -> SynthWorkerHandle {
    let (synth_tx, mut synth_rx) = mpsc::channel::<SynthRequest>(32);
    let synth_tx_for_handle = synth_tx.clone();

    // Hand-off channel from synth → playback. Each request
    // carries the receiver end of the per-sentence frame
    // stream. Capacity 2 = currently-playing + one queued.
    let (playback_tx, mut playback_rx) = mpsc::channel::<PlaybackRequest>(2);

    // ---- Synth task: produces frames per sentence ------------
    let synth_barge = barge.clone();
    let synth_broadcast = broadcast_tx.clone();
    let synth_sink_rate = sink.sample_rate();
    let mut tts = tts;
    let synth_task = tokio::spawn(async move {
        log::info!(
            "tts: synth task online (sink rate {synth_sink_rate} Hz)"
        );
        while let Some(req) = synth_rx.recv().await {
            // Control-plane requests (no turn_id) take a separate
            // path — they don't produce audio and shouldn't go
            // through the playback handoff. Handle them inline and
            // continue.
            #[cfg(feature = "voice-reference")]
            if let SynthRequest::SetVoice { reference } = req {
                log::info!(
                    "tts/synth: hot-swapping voice ({} samples @ {} Hz)",
                    reference.samples.len(),
                    reference.sample_rate,
                );
                let join = tokio::task::spawn_blocking(move || {
                    let result = tts.set_voice(&reference);
                    (tts, result)
                })
                .await;
                match join {
                    Ok((returned_tts, set_result)) => {
                        tts = returned_tts;
                        match set_result {
                            Ok(()) => log::info!("tts/synth: voice swap complete"),
                            // `{e:#}` walks the full anyhow chain so we
                            // see ORT / IO causes, not just the outer
                            // context label. Same convention as the
                            // Synthesize error path below.
                            Err(e) => log::warn!("tts/synth: voice swap failed: {e:#}"),
                        }
                    }
                    Err(join_err) => {
                        log::error!(
                            "tts/synth: set_voice spawn_blocking failed: {join_err}"
                        );
                        break;
                    }
                }
                continue;
            }

            // Audio-producing requests carry a turn_id. The match
            // above + cfg arm leaves only Synthesize / Prerendered
            // here; expect always succeeds by construction.
            let turn_id = req.turn_id().expect(
                "audio-producing SynthRequest must carry a turn_id",
            );
            // Drop work queued before a barge-in.
            if synth_barge.generation() != turn_id {
                log::debug!(
                    "tts/synth: dropping stale request turn_id={} (current gen={})",
                    turn_id,
                    synth_barge.generation()
                );
                continue;
            }

            // Per-sentence frame channel. Capacity sized to
            // hold a typical sentence's worth of chunks
            // without back-pressuring synth (Kokoro: ~3
            // chunks/sentence; Piper: ~10). 64 covers both
            // without runaway memory.
            let (frame_tx, frame_rx) = mpsc::channel::<AudioFrame>(64);

            // Hand the receiver to playback BEFORE producing
            // any frames so playback is already awaiting.
            if let Err(e) = playback_tx
                .send(PlaybackRequest {
                    turn_id,
                    frame_rx,
                })
                .await
            {
                log::info!(
                    "playback channel closed; synth task exiting: {e}"
                );
                break;
            }

            match req {
                SynthRequest::Prerendered { frames, label, .. } => {
                    // Short-circuit: audio was synthesized at
                    // engine boot (e.g. greeting). Skip the TTS
                    // backend entirely and stream the cached
                    // frames straight through. First audio
                    // reaches the sink with zero synthesis
                    // latency.
                    log::info!(
                        "tts/synth: prerendered turn_id={} ({} frame(s)) {:?}",
                        turn_id,
                        frames.len(),
                        label
                    );
                    let _ = synth_broadcast.send(EngineEvent::TtsSynthesisStarted {
                        turn_id,
                        sentence: label,
                        at: Instant::now().into(),
                    });
                    for frame in frames.iter() {
                        if synth_barge.generation() != turn_id {
                            break;
                        }
                        if frame_tx.send(frame.clone()).await.is_err() {
                            break;
                        }
                    }
                    // tx drops here → playback recv returns None.
                }
                SynthRequest::Synthesize { text, .. } => {
                    log::info!(
                        "tts/synth: starting turn_id={} (streaming, {} chars) {:?}",
                        turn_id,
                        text.len(),
                        text
                    );
                    let _ = synth_broadcast.send(EngineEvent::TtsSynthesisStarted {
                        turn_id,
                        sentence: text.clone(),
                        at: Instant::now().into(),
                    });

                    let barge_for_synth = synth_barge.clone();

                    let join = tokio::task::spawn_blocking(move || {
                        let mut resampler: Option<(u32, Resampler)> = None;
                        let synth_result = tts.synthesize_stream(&text, &mut |frame| {
                            if barge_for_synth.generation() != turn_id {
                                return false;
                            }
                            let out_frame = if frame.sample_rate == synth_sink_rate {
                                frame
                            } else {
                                let src_rate = frame.sample_rate;
                                let need_rebuild = resampler
                                    .as_ref()
                                    .map_or(true, |(r, _)| *r != src_rate);
                                if need_rebuild {
                                    match Resampler::new(src_rate, synth_sink_rate) {
                                        Ok(r) => resampler = Some((src_rate, r)),
                                        Err(e) => {
                                            log::warn!(
                                                "tts resampler init failed ({src_rate}→{synth_sink_rate}): {e}"
                                            );
                                            return false;
                                        }
                                    }
                                }
                                let (_, rs) = resampler.as_mut().unwrap();
                                let samples = rs.process(&frame.samples);
                                if samples.is_empty() {
                                    return true;
                                }
                                AudioFrame::new_mono(samples, synth_sink_rate)
                            };
                            if out_frame.samples.is_empty() {
                                return true;
                            }
                            if frame_tx.blocking_send(out_frame).is_err() {
                                return false;
                            }
                            true
                        });

                        if let Some((_, mut rs)) = resampler {
                            let tail = rs.flush();
                            if !tail.is_empty() {
                                let _ = frame_tx.blocking_send(
                                    AudioFrame::new_mono(tail, synth_sink_rate),
                                );
                            }
                        }

                        drop(frame_tx);
                        (tts, synth_result)
                    })
                    .await;

                    match join {
                        Ok((returned_tts, synth_result)) => {
                            tts = returned_tts;
                            if let Err(e) = synth_result {
                                // `{e:#}` walks the full anyhow error
                                // chain — without it we'd see only the
                                // outermost `with_context` label
                                // ("ChatterboxTts: build past_key_values.0.key")
                                // and miss the actual ORT / IO message
                                // that explains *why* the build failed.
                                log::warn!("tts synth failed: {e:#}");
                            }
                        }
                        Err(join_err) => {
                            log::error!("tts spawn_blocking failed: {join_err}");
                            break;
                        }
                    }
                }
                // SetVoice was already drained by the cfg-gated
                // early-return above; reaching this arm would mean a
                // newly-added variant slipped past it. unreachable!()
                // makes the failure mode "fast crash with a clear
                // message" rather than "silent stall on stale
                // request."
                #[cfg(feature = "voice-reference")]
                SynthRequest::SetVoice { .. } => unreachable!(
                    "SetVoice handled in early-return above; reaching the \
                     inner match means a new variant was added without \
                     updating the early-return"
                ),
            }
        }
    });

    // ---- Speech-watchdog task: boundary events ---------------
    // Fans per-frame pings from the playback task into the
    // public `TtsPlaybackStarted` / `TtsPlaybackEnded` events.
    // Debouncing here (rather than in the playback hot path)
    // keeps the playback loop simple and lets us span sentence
    // gaps cleanly: 200 ms after the last frame, the watchdog
    // emits `TtsPlaybackEnded`. Each frame ping carries the
    // turn_id, so a turn switch (which shouldn't happen during
    // a single conversation but could on barge-in re-prompt)
    // emits Ended-old → Started-new automatically.
    //
    // 64-deep channel: per-frame ping rate is the playback frame
    // rate (~tens/s on Kokoro, hundreds/s on Piper). Watchdog
    // drains fast enough that backlog is never the issue, but
    // 64 absorbs a burst without `try_send` drops.
    let (speech_pulse_tx, mut speech_pulse_rx) = mpsc::channel::<u64>(64);
    let watchdog_broadcast = broadcast_tx.clone();
    tokio::spawn(async move {
        use std::time::Duration;
        const DEBOUNCE: Duration = Duration::from_millis(200);
        let mut speaking_turn: Option<u64> = None;
        loop {
            // While speaking: race the next ping against the
            // debounce timeout. While idle: just wait for the
            // next ping (no timeout — sleeping forever costs
            // nothing).
            let recv = if speaking_turn.is_some() {
                tokio::time::timeout(DEBOUNCE, speech_pulse_rx.recv()).await
            } else {
                Ok(speech_pulse_rx.recv().await)
            };
            match recv {
                Ok(Some(turn_id)) => {
                    if speaking_turn != Some(turn_id) {
                        if let Some(prev) = speaking_turn.take() {
                            let _ = watchdog_broadcast.send(EngineEvent::TtsPlaybackEnded {
                                turn_id: prev,
                                at: Instant::now().into(),
                            });
                            log::info!(
                                "tts/playback: speech ended turn_id={prev} \
                                 (turn switch — new turn started before debounce)"
                            );
                        }
                        let _ = watchdog_broadcast.send(EngineEvent::TtsPlaybackStarted {
                            turn_id,
                            at: Instant::now().into(),
                        });
                        log::info!("tts/playback: speech started turn_id={turn_id}");
                        speaking_turn = Some(turn_id);
                    }
                    // Same turn — ping just renews the debounce.
                }
                Ok(None) => {
                    // Playback task dropped its sender → engine
                    // shutting down. Flush the pending end event
                    // if we were speaking, then exit.
                    if let Some(turn) = speaking_turn.take() {
                        let _ = watchdog_broadcast.send(EngineEvent::TtsPlaybackEnded {
                            turn_id: turn,
                            at: Instant::now().into(),
                        });
                        log::info!(
                            "tts/playback: speech ended turn_id={turn} (engine shutdown)"
                        );
                    }
                    break;
                }
                Err(_timeout) => {
                    if let Some(turn) = speaking_turn.take() {
                        let _ = watchdog_broadcast.send(EngineEvent::TtsPlaybackEnded {
                            turn_id: turn,
                            at: Instant::now().into(),
                        });
                        log::info!(
                            "tts/playback: speech ended turn_id={turn} \
                             (debounced — 200ms of silence at sink)"
                        );
                    }
                }
            }
        }
    });

    // ---- Playback task: drains streamed frames to the sink ----
    let playback_sink = Arc::clone(&sink);
    let playback_barge = barge.clone();
    let playback_broadcast = broadcast_tx.clone();
    let playback_task = tokio::spawn(async move {
        let sink_rate = playback_sink.sample_rate();
        log::info!(
            "tts: playback task online (sink {} Hz, {} ch)",
            sink_rate,
            playback_sink.channels()
        );
        // Amplitude-window state. Held across requests so
        // a partial window from one sentence finishes filling
        // on the next one — the perceived gap is small enough
        // that "spillover" is the right behaviour for animation
        // continuity. Reset on a fresh `TtsPlaybackStarted`
        // boundary (different turn_id) below.
        let amplitude_window_samples = (sink_rate / 50).max(1) as usize; // ~20 ms
        let mut amp_buf: Vec<f32> = Vec::with_capacity(amplitude_window_samples * 2);
        let mut amp_turn: Option<u64> = None;
        // Counts amplitude windows per turn so we can mirror one
        // sample per second to the system log without flooding it
        // (50 windows/s × N subscribers is fine on the broadcast,
        // but 50 log lines/s is unreadable).
        let mut amp_log_count: u32 = 0;
        // Pacing state for the amplitude stream. The synth queue
        // fills faster than realtime on cached/Apple-Silicon TTS
        // (Chatterbox produces a 3-s utterance in <200 ms), and
        // `playback_sink.push_frame` is a non-blocking enqueue, so
        // without pacing the entire amplitude broadcast drains
        // before audio actually starts coming out of the speaker —
        // and the inner loop never `.await`s, starving the
        // speech-watchdog task so `TtsPlaybackStarted` arrives
        // AFTER all the amplitude events. The wall-clock pace
        // below sleeps the loop to ~50 Hz so amplitude lines up
        // with what the user is hearing AND yields the runtime
        // every window so the watchdog can fire its boundary
        // events on time.
        //
        // The yield is gated on a window filling. Implicit
        // assumption: a TTS backend produces enough audio per
        // frame that at least one ~20 ms window fills before the
        // synth queue runs dry. Every backend in tree today
        // (Kokoro / Piper / Chatterbox / Chatterbox-MTL /
        // Qwen3-TTS) emits frames in the tens-to-hundreds-of-ms
        // range, so this holds. If a future backend ever produces
        // sub-20 ms frames, the inner loop loses its yield path
        // and `TtsPlaybackStarted` ordering can slip again — at
        // that point either move the yield to the per-frame
        // branch unconditionally (cheap `tokio::task::yield_now`)
        // or shrink the window.
        let mut amp_pace_start: Option<Instant> = None;
        let mut amp_windows_emitted: u32 = 0;

        while let Some(mut req) = playback_rx.recv().await {
            // Barge could have landed while this request was
            // queued. Drop in that case — frame_rx drops too,
            // signalling synth to stop producing.
            if playback_barge.generation() != req.turn_id {
                log::debug!(
                    "tts/playback: dropping stale request turn_id={} \
                     (current gen={})",
                    req.turn_id,
                    playback_barge.generation()
                );
                continue;
            }
            // New turn → discard any spillover samples from the
            // previous turn so the first amplitude window of the
            // new turn doesn't carry stale audio.
            if amp_turn != Some(req.turn_id) {
                amp_buf.clear();
                amp_turn = Some(req.turn_id);
                amp_log_count = 0;
                amp_pace_start = None;
                amp_windows_emitted = 0;
            }
            let playback_started_at = Instant::now();
            log::info!("tts/playback: starting turn_id={}", req.turn_id);
            let mut chunks_emitted = 0usize;
            while let Some(frame) = req.frame_rx.recv().await {
                if playback_barge.generation() != req.turn_id {
                    break;
                }
                let pushed_samples = frame.samples.len();
                let pushed_duration_ms = frame.duration().as_millis() as u32;
                if let Err(e) = playback_sink.push_frame(&frame) {
                    log::warn!("tts frame rejected by sink: {e}");
                    break;
                }
                if chunks_emitted == 0 {
                    // First-frame breadcrumb. Lets log analysis pin
                    // down user-perceived TTFA (the "did the bot
                    // hear me" budget) without inferring it from
                    // gaps between sequential synth starts.
                    log::info!(
                        "tts/playback: first frame turn_id={} hand-off={}ms samples={} dur={}ms",
                        req.turn_id,
                        playback_started_at.elapsed().as_millis(),
                        pushed_samples,
                        pushed_duration_ms,
                    );
                }
                chunks_emitted += 1;
                // Ping the watchdog so it knows we're still
                // speaking. `try_send` so we don't block
                // playback on a busy watchdog (with a 64-deep
                // channel and a watchdog that drains every
                // ping, this never blocks in practice).
                let _ = speech_pulse_tx.try_send(req.turn_id);
                let _ = playback_broadcast.send(EngineEvent::TtsChunkReady {
                    turn_id: req.turn_id,
                    samples: pushed_samples,
                    duration_ms: pushed_duration_ms,
                    at: Instant::now().into(),
                });
                // Amplitude windowing — fill the buffer with the
                // frame's mono samples, then drain in
                // ~20 ms-aligned chunks. This emits at a fixed
                // ~50 Hz cadence regardless of the TTS backend's
                // chunk size: a backend that emits one big frame
                // per sentence still produces 50 amplitude
                // events / s while that frame plays.
                if stream_amplitude {
                    amp_buf.extend_from_slice(&frame.samples);
                    while amp_buf.len() >= amplitude_window_samples {
                        let drained: Vec<f32> = amp_buf
                            .drain(..amplitude_window_samples)
                            .collect();
                        let (peak, rms) = window_peak_rms(&drained);
                        let _ = playback_broadcast.send(EngineEvent::TtsAmplitude {
                            turn_id: req.turn_id,
                            peak,
                            rms,
                            at: Instant::now().into(),
                        });
                        // 50 windows/s → log every 50th = ~1 Hz.
                        // Logs the very first window of a turn too
                        // so a short utterance always leaves a
                        // breadcrumb.
                        if amp_log_count % 50 == 0 {
                            log::info!(
                                "tts/playback: amplitude turn={} peak={:.3} rms={:.3}",
                                req.turn_id, peak, rms
                            );
                        }
                        amp_log_count = amp_log_count.wrapping_add(1);
                        // Pace to wall-clock playback. After the
                        // Nth window we should be ~N×20 ms past the
                        // start; if we're ahead (synth queue full
                        // of buffered audio), sleep the remainder.
                        // This both aligns the broadcast with what
                        // the user is hearing AND yields the
                        // runtime so the speech-watchdog task gets
                        // scheduled — without the yield, the inner
                        // loop drains the synth queue without ever
                        // returning to the executor, and
                        // `TtsPlaybackStarted` arrives strictly
                        // after the entire amplitude burst.
                        amp_windows_emitted += 1;
                        let pace_start = *amp_pace_start.get_or_insert_with(Instant::now);
                        let target = std::time::Duration::from_millis(
                            20 * amp_windows_emitted as u64,
                        );
                        let elapsed = pace_start.elapsed();
                        if elapsed < target {
                            tokio::time::sleep(target - elapsed).await;
                        }
                    }
                }
            }
            if chunks_emitted > 0
                && playback_barge.generation() == req.turn_id
            {
                let _ = playback_broadcast.send(EngineEvent::TtsSentenceCompleted {
                    turn_id: req.turn_id,
                    at: Instant::now().into(),
                });
            }
        }
    });

    SynthWorkerHandle {
        synth_tx: synth_tx_for_handle,
        synth_task,
        playback_task,
    }
}

/// Compute peak and RMS over a window of mono float samples.
/// Both clamped to `[0.0, 1.0]` — a misbehaving backend that
/// returns out-of-range floats won't make the consumer's
/// animation logic explode.
fn window_peak_rms(samples: &[f32]) -> (f32, f32) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let mut peak = 0.0f32;
    let mut sum_sq = 0.0f64;
    for &s in samples {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sum_sq += (s as f64) * (s as f64);
    }
    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    (peak.clamp(0.0, 1.0), rms.clamp(0.0, 1.0))
}

#[cfg(test)]
mod amplitude_tests {
    use super::*;

    #[test]
    fn empty_window_returns_zeros() {
        assert_eq!(window_peak_rms(&[]), (0.0, 0.0));
    }

    #[test]
    fn silence_is_zero() {
        let (p, r) = window_peak_rms(&[0.0; 480]);
        assert_eq!(p, 0.0);
        assert_eq!(r, 0.0);
    }

    #[test]
    fn full_scale_sine_has_peak_one_and_rms_around_071() {
        // 1 kHz sine at 24 kHz, full-scale amplitude. RMS of a
        // sine is amplitude / sqrt(2) ≈ 0.707.
        let n = 480;
        let mut samples = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / 24_000.0;
            samples.push((2.0 * std::f32::consts::PI * 1000.0 * t).sin());
        }
        let (peak, rms) = window_peak_rms(&samples);
        assert!((peak - 1.0).abs() < 1e-3, "peak = {peak}");
        assert!((rms - 0.7071).abs() < 1e-2, "rms = {rms}");
    }

    #[test]
    fn out_of_range_samples_are_clamped() {
        // Misbehaving backend hands us 2.0. We clamp at 1.0
        // rather than poisoning the consumer's animation with
        // nonsense.
        let (peak, rms) = window_peak_rms(&[2.0, -2.0, 2.0, -2.0]);
        assert_eq!(peak, 1.0);
        assert_eq!(rms, 1.0);
    }
}
