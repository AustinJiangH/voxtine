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
}

impl SynthRequest {
    pub(crate) fn turn_id(&self) -> u64 {
        match self {
            Self::Synthesize { turn_id, .. } | Self::Prerendered { turn_id, .. } => *turn_id,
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
pub(crate) fn spawn<T: TtsProvider + Send + 'static>(
    tts: T,
    sink: Arc<dyn AudioSink>,
    barge: BargeInController,
    broadcast_tx: broadcast::Sender<EngineEvent>,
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
            let turn_id = req.turn_id();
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
            }
        }
    });

    // ---- Playback task: drains streamed frames to the sink ----
    let playback_sink = Arc::clone(&sink);
    let playback_barge = barge.clone();
    let playback_broadcast = broadcast_tx.clone();
    let playback_task = tokio::spawn(async move {
        log::info!(
            "tts: playback task online (sink {} Hz, {} ch)",
            playback_sink.sample_rate(),
            playback_sink.channels()
        );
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
                let _ = playback_broadcast.send(EngineEvent::TtsChunkReady {
                    turn_id: req.turn_id,
                    samples: pushed_samples,
                    duration_ms: pushed_duration_ms,
                    at: Instant::now().into(),
                });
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
