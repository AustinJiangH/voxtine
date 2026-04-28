//! Async STT worker — the moving part that decouples Whisper inference
//! from the pipeline's audio-receive task.
//!
//! ## Why this exists
//!
//! Pre-refactor, `Pipeline::process_audio` called `stt.transcribe(...)`
//! synchronously inside the audio loop. With real Whisper-tiny.en that
//! takes 200–800 ms per call. While `transcribe` ran, `audio_rx.recv()`
//! didn't fire, frames piled up in the cpal→pipeline channel, VAD saw
//! stale audio, and `SpeechEnded` never fired — talking_demo couldn't
//! close the loop.
//!
//! ## Architecture
//!
//! `SttWorker::run` owns the `SttProvider` exclusively (no shared
//! mutex) and services commands over an mpsc channel. The pipeline's
//! audio-receive task only ever:
//!
//! * runs VAD (~5 ms),
//! * sends `PushAudio` / `SetStartOffset` / `Transcribe` commands,
//! * `select!`s on the result channel for `Transcribe` outputs.
//!
//! `transcribe` itself runs on `tokio::task::spawn_blocking` so a
//! 700 ms inference doesn't even block other tokio tasks (engine
//! subscribers, broadcast bus, TTS worker).
//!
//! ## Behavioural notes
//!
//! * One transcribe at a time. The worker processes commands serially;
//!   the pipeline enforces "one partial in flight" via its own
//!   `partial_in_flight` flag and never enqueues a partial while one
//!   is outstanding (late partials get dropped, not delayed).
//! * Finals are never dropped. The pipeline always sends
//!   `Transcribe { is_final: true }` on `SpeechEnded`; if a partial
//!   happens to be in flight when this lands, the final queues behind
//!   and runs after.
//! * Panic surface: `worker_main` is wrapped in `catch_unwind` (mirrors
//!   `LlamaCppEngine::worker_main`). On panic the worker emits an
//!   `SttResult` with the failure marked in `text` and shuts down so
//!   the pipeline observes the closed result channel and stops cleanly
//!   instead of hanging.

use crate::inference::traits::SttProvider;
use crate::media::AudioFrame;
use std::time::Instant;
use tokio::sync::mpsc;

/// Commands sent from the pipeline to the STT worker.
#[derive(Debug)]
pub enum SttCommand {
    /// Append samples to the worker's STT buffer. Cheap (no inference).
    PushAudio(AudioFrame),
    /// Mark the current write head as the start of a fresh utterance.
    /// Sent on `SpeechStarted`.
    SetStartOffset,
    /// Drop everything in the buffer. Currently unused by the pipeline
    /// but plumbed through for symmetry with the `SttProvider` trait.
    ClearBuffer,
    /// Run an inference pass. `is_final = true` flushes the utterance
    /// and the result drives `FinalTranscript` + LLM launch. `false`
    /// produces a `PartialTranscript` event mid-utterance.
    Transcribe {
        is_final: bool,
        /// Monotonic id assigned by the pipeline. Echoed in the
        /// matching `SttResult` so the pipeline can correlate
        /// late-arriving results with the request that triggered them.
        request_id: u64,
        /// Wall-clock instant the pipeline issued the request. Useful
        /// for diagnostics ("how long did the worker take to start
        /// processing this command?") but not load-bearing.
        requested_at: Instant,
    },
    /// Stop the worker. Sent at `Pipeline::run_loop` teardown.
    Shutdown,
}

/// Output emitted by the worker on the result channel.
#[derive(Debug, Clone)]
pub struct SttResult {
    pub request_id: u64,
    pub is_final: bool,
    pub text: String,
    /// Wall-clock instant the underlying `SttProvider::transcribe` call
    /// returned. The pipeline forwards this verbatim into the
    /// corresponding `PartialTranscript` / `FinalTranscript` event.
    pub emitted_at: Instant,
    /// `true` when the worker hit an error (panic in `transcribe` or
    /// `Err` from the provider). The pipeline treats this the same as
    /// an empty transcript — emit nothing, do not launch the LLM.
    pub failed: bool,
}

/// Spawn the worker. Returns the command sender; the result receiver
/// is yielded directly to the caller because it lives in the pipeline's
/// `select!` loop.
///
/// The worker takes the `SttProvider` by value — there is no shared
/// state with the rest of the pipeline. The pipeline talks to it via
/// channels exclusively.
pub fn spawn<S: SttProvider + Send + 'static>(
    stt: S,
    cmd_capacity: usize,
    result_capacity: usize,
) -> (mpsc::Sender<SttCommand>, mpsc::Receiver<SttResult>) {
    let (cmd_tx, cmd_rx) = mpsc::channel::<SttCommand>(cmd_capacity);
    let (result_tx, result_rx) = mpsc::channel::<SttResult>(result_capacity);
    tokio::spawn(run(stt, cmd_rx, result_tx));
    (cmd_tx, result_rx)
}

/// Worker task entry point. Processes commands serially.
///
/// `transcribe` is dispatched to `spawn_blocking` so the cost of
/// Whisper inference is paid on the blocking thread pool rather than
/// on the worker's tokio task. The worker `await`s the join handle, so
/// commands stay ordered (no Transcribe overlap), but other tokio tasks
/// (engine subscribers, broadcast bus, TTS worker) keep making progress
/// while inference runs.
pub async fn run<S: SttProvider + Send + 'static>(
    mut stt: S,
    mut cmd_rx: mpsc::Receiver<SttCommand>,
    result_tx: mpsc::Sender<SttResult>,
) {
    while let Some(cmd) = cmd_rx.recv().await {
        match cmd {
            SttCommand::PushAudio(frame) => {
                stt.push_audio(&frame);
            }
            SttCommand::SetStartOffset => {
                stt.set_start_offset();
            }
            SttCommand::ClearBuffer => {
                stt.clear_buffer();
            }
            SttCommand::Transcribe {
                is_final,
                request_id,
                requested_at: _,
            } => {
                // `spawn_blocking` so a long Whisper call doesn't sit
                // on the tokio worker thread. We move the provider into
                // the blocking task and recover it from the join — this
                // keeps the worker single-owner of the provider state
                // (no Mutex needed) while still letting the runtime
                // schedule other tasks during inference.
                //
                // `catch_unwind` mirrors the LlamaCpp pattern: a panic
                // in `transcribe` is captured, surfaced via the result
                // channel as a `failed` SttResult, and the worker
                // continues. Without this a panic in Whisper would
                // silently kill the worker and the pipeline would block
                // forever on the next select branch.
                // Time the call only when we'll log it. Final
                // transcribes go to INFO (operator-facing — these
                // are the ~1.7 s waits the user perceives as
                // latency); partials to DEBUG (they fire ~5×/sec
                // during speech and would drown the log).
                let infer_start = if is_final || log::log_enabled!(log::Level::Debug) {
                    Some(Instant::now())
                } else {
                    None
                };
                if is_final {
                    log::info!(
                        "stt: transcribe start (is_final=true, req={request_id})"
                    );
                }
                let join = tokio::task::spawn_blocking(move || {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        stt.transcribe(is_final)
                    }));
                    (stt, result)
                })
                .await;
                if let Some(start) = infer_start {
                    if is_final {
                        log::info!(
                            "stt: transcribe done  (is_final=true, req={request_id}) ms={}",
                            start.elapsed().as_millis(),
                        );
                    } else {
                        log::debug!(
                            "stt: transcribe done  (is_final=false, req={request_id}) ms={}",
                            start.elapsed().as_millis(),
                        );
                    }
                }

                match join {
                    Ok((returned_stt, panic_or_result)) => {
                        stt = returned_stt;
                        let outgoing = match panic_or_result {
                            Ok(Ok(transcript)) => SttResult {
                                request_id,
                                is_final,
                                text: transcript.text,
                                emitted_at: transcript.emitted_at,
                                failed: false,
                            },
                            Ok(Err(e)) => {
                                // `{e:#}` prints the full anyhow error
                                // chain (top context + root cause),
                                // otherwise only the outermost context
                                // shows and diagnosing the actual ORT
                                // / model-shape error is impossible.
                                log::warn!(
                                    "stt_worker: transcribe(is_final={is_final}) returned error: {e:#}"
                                );
                                SttResult {
                                    request_id,
                                    is_final,
                                    text: String::new(),
                                    emitted_at: Instant::now(),
                                    failed: true,
                                }
                            }
                            Err(panic) => {
                                let msg = panic
                                    .downcast_ref::<&'static str>()
                                    .map(|s| (*s).to_string())
                                    .or_else(|| panic.downcast_ref::<String>().cloned())
                                    .unwrap_or_else(|| "(non-string panic payload)".into());
                                log::error!(
                                    "stt_worker: transcribe(is_final={is_final}) panicked: {msg}"
                                );
                                SttResult {
                                    request_id,
                                    is_final,
                                    text: String::new(),
                                    emitted_at: Instant::now(),
                                    failed: true,
                                }
                            }
                        };
                        if result_tx.send(outgoing).await.is_err() {
                            // Pipeline dropped the receiver — shutting down.
                            return;
                        }
                    }
                    Err(join_err) => {
                        // The blocking task itself was cancelled or its
                        // worker thread crashed. We've lost the
                        // provider — there's nothing left to do but
                        // emit a failure and exit.
                        log::error!("stt_worker: spawn_blocking join failed: {join_err}");
                        let _ = result_tx
                            .send(SttResult {
                                request_id,
                                is_final,
                                text: String::new(),
                                emitted_at: Instant::now(),
                                failed: true,
                            })
                            .await;
                        return;
                    }
                }
            }
            SttCommand::Shutdown => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::traits::Transcript;
    use anyhow::Result;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    struct CountingStt {
        push_count: Arc<AtomicUsize>,
        set_start_count: Arc<AtomicUsize>,
        clear_count: Arc<AtomicUsize>,
        transcribe_count: Arc<AtomicUsize>,
        text: String,
    }
    impl SttProvider for CountingStt {
        fn push_audio(&mut self, _frame: &AudioFrame) {
            self.push_count.fetch_add(1, Ordering::Relaxed);
        }
        fn clear_buffer(&mut self) {
            self.clear_count.fetch_add(1, Ordering::Relaxed);
        }
        fn set_start_offset(&mut self) {
            self.set_start_count.fetch_add(1, Ordering::Relaxed);
        }
        fn transcribe(&mut self, is_final: bool) -> Result<Transcript> {
            self.transcribe_count.fetch_add(1, Ordering::Relaxed);
            Ok(Transcript::now(self.text.clone(), is_final))
        }
    }

    fn frame() -> AudioFrame {
        AudioFrame::new_mono(vec![0.0; 256], 16_000)
    }

    #[tokio::test]
    async fn push_audio_dispatches_to_provider() {
        let push = Arc::new(AtomicUsize::new(0));
        let stt = CountingStt {
            push_count: push.clone(),
            set_start_count: Arc::new(AtomicUsize::new(0)),
            clear_count: Arc::new(AtomicUsize::new(0)),
            transcribe_count: Arc::new(AtomicUsize::new(0)),
            text: "x".into(),
        };
        let (tx, _rx) = spawn(stt, 16, 8);
        tx.send(SttCommand::PushAudio(frame())).await.unwrap();
        tx.send(SttCommand::PushAudio(frame())).await.unwrap();
        tx.send(SttCommand::Shutdown).await.unwrap();
        // Give the worker a moment to drain.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(push.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn set_start_offset_and_clear_dispatch() {
        let set = Arc::new(AtomicUsize::new(0));
        let clear = Arc::new(AtomicUsize::new(0));
        let stt = CountingStt {
            push_count: Arc::new(AtomicUsize::new(0)),
            set_start_count: set.clone(),
            clear_count: clear.clone(),
            transcribe_count: Arc::new(AtomicUsize::new(0)),
            text: "x".into(),
        };
        let (tx, _rx) = spawn(stt, 8, 8);
        tx.send(SttCommand::SetStartOffset).await.unwrap();
        tx.send(SttCommand::ClearBuffer).await.unwrap();
        tx.send(SttCommand::Shutdown).await.unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(set.load(Ordering::Relaxed), 1);
        assert_eq!(clear.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn transcribe_produces_result_on_channel() {
        let stt = CountingStt {
            push_count: Arc::new(AtomicUsize::new(0)),
            set_start_count: Arc::new(AtomicUsize::new(0)),
            clear_count: Arc::new(AtomicUsize::new(0)),
            transcribe_count: Arc::new(AtomicUsize::new(0)),
            text: "the quick brown fox".into(),
        };
        let (tx, mut rx) = spawn(stt, 8, 8);
        let request_id = 42;
        tx.send(SttCommand::Transcribe {
            is_final: false,
            request_id,
            requested_at: Instant::now(),
        })
        .await
        .unwrap();
        let result = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .expect("worker should produce a result")
            .expect("result channel must yield");
        assert_eq!(result.request_id, request_id);
        assert!(!result.is_final);
        assert!(!result.failed);
        assert_eq!(result.text, "the quick brown fox");
    }

    #[tokio::test]
    async fn final_after_partial_arrives_in_order() {
        let stt = CountingStt {
            push_count: Arc::new(AtomicUsize::new(0)),
            set_start_count: Arc::new(AtomicUsize::new(0)),
            clear_count: Arc::new(AtomicUsize::new(0)),
            transcribe_count: Arc::new(AtomicUsize::new(0)),
            text: "hello".into(),
        };
        let (tx, mut rx) = spawn(stt, 16, 8);
        tx.send(SttCommand::Transcribe {
            is_final: false,
            request_id: 1,
            requested_at: Instant::now(),
        })
        .await
        .unwrap();
        tx.send(SttCommand::Transcribe {
            is_final: true,
            request_id: 2,
            requested_at: Instant::now(),
        })
        .await
        .unwrap();
        let r1 = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        let r2 = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(r1.request_id, 1);
        assert!(!r1.is_final);
        assert_eq!(r2.request_id, 2);
        assert!(r2.is_final);
    }

    #[tokio::test]
    async fn shutdown_stops_the_loop() {
        let stt = CountingStt {
            push_count: Arc::new(AtomicUsize::new(0)),
            set_start_count: Arc::new(AtomicUsize::new(0)),
            clear_count: Arc::new(AtomicUsize::new(0)),
            transcribe_count: Arc::new(AtomicUsize::new(0)),
            text: "x".into(),
        };
        let (tx, mut rx) = spawn(stt, 8, 8);
        tx.send(SttCommand::Shutdown).await.unwrap();
        // After shutdown the result channel must close (the worker
        // returned, dropping its result_tx clone).
        let r = tokio::time::timeout(Duration::from_millis(200), rx.recv()).await;
        assert!(matches!(r, Ok(None)));
    }

    /// `transcribe` panic must surface as `failed=true` on the result
    /// channel, not silently kill the worker.
    #[tokio::test]
    async fn transcribe_panic_surfaces_as_failed_result() {
        struct PanickyStt;
        impl SttProvider for PanickyStt {
            fn push_audio(&mut self, _: &AudioFrame) {}
            fn clear_buffer(&mut self) {}
            fn set_start_offset(&mut self) {}
            fn transcribe(&mut self, _is_final: bool) -> Result<Transcript> {
                panic!("simulated whisper crash");
            }
        }
        let (tx, mut rx) = spawn(PanickyStt, 8, 8);
        tx.send(SttCommand::Transcribe {
            is_final: true,
            request_id: 7,
            requested_at: Instant::now(),
        })
        .await
        .unwrap();
        let r = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(r.request_id, 7);
        assert!(r.failed);
        assert!(r.text.is_empty());
    }
}
