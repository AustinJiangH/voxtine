//! Voice Processing I/O — macOS hardware AEC backend implementation.
//!
//! Compiled only on `cfg(all(target_os = "macos", feature = "vpio"))`;
//! the parent `vpio/mod.rs` keeps a no-op surface on every other target
//! so consumers don't see different APIs per platform.
//!
//! ## Architecture
//!
//! * [`VpioAudioIo`] is the *owner*. It builds one `AVAudioEngine`,
//!   enables Voice Processing I/O on the input node, attaches one
//!   `AVAudioPlayerNode` to the main mixer, and stores the shared
//!   state. Exposes `source()` and `sink()` accessors that hand out
//!   the public-facing halves.
//! * [`VpioAudioSource`] implements [`AudioSource`]. On `start(tx)` it
//!   installs an input-node tap, starts the engine on the main thread,
//!   and starts the player. Tap callbacks downmix to mono `f32` and
//!   `try_send` an [`AudioFrame`] on `tx`.
//! * [`VpioPlaybackHandle`] implements [`AudioSink`] + [`Flushable`].
//!   Each `push_frame` allocates an `AVAudioPCMBuffer` matching the
//!   player's connect format, copies the samples in, and schedules
//!   it on the player. Flush clears the queue (`stop` + `play`).
//!
//! Both halves share the same `AVAudioEngine` instance via
//! `Arc<EngineState>`. That's load-bearing: VPIO uses the engine's
//! own playback as the far-end reference for echo cancellation, so
//! playback MUST flow through the same engine the input tap is on.
//! Wiring playback through a separate cpal stream defeats VPIO
//! entirely.
//!
//! ## Format strategy — single canonical voiceIOFormat
//!
//! VPIO's combined I/O Audio Unit validates that every PCM scope
//! that touches it speaks the same format. Mismatches surface as
//! `-10875` (`kAudioUnitErr_FailedInitialization`) at engine start.
//!
//! Following Apple's `AVEchoTouch/AudioEngine.swift` sample, we pick
//! ONE canonical `voiceIOFormat` — mono Float32 at the output node's
//! native sample rate — and use it on every edge:
//!
//! * `player → mainMixer` connect format
//! * `mainMixer → outputNode` connect format (this is the edge most
//!   bare-bones AVAudioEngine examples skip — the lazy auto-connect
//!   uses the device's native multi-channel format, which mismatches
//!   the rest of the graph)
//! * `installTapOnBus(0, format: voiceIOFormat)` — the explicit
//!   format forces VPIO to deliver mono frames regardless of the
//!   device's physical input channel count
//!
//! This buys us correct VPIO operation on Apple Silicon Macs whose
//! built-in mic array exposes multi-channel input (3-mic
//! beamforming etc.): VPIO downmixes to the canonical mono internally
//! instead of leaking the raw multi-channel layout into the tap.
//! [`VpioPlaybackHandle::sample_rate`] surfaces the canonical rate
//! so the pipeline's existing resampler chain (the same one the cpal
//! sink uses) matches caller TTS output.
//!
//! Earlier iterations of this backend connected the player at the
//! configured playback rate (16 kHz mono) and left the
//! `mainMixer → outputNode` edge to the engine's lazy auto-connect.
//! Under VPIO that's three different formats meeting at the unit and
//! `Initialize()` rejects it.
//!
//! ## Threading
//!
//! `Retained<T>` for AVFoundation classes is not `Send`/`Sync` by
//! default in `objc2`. For our usage:
//!
//! * `AVAudioPlayerNode`'s scheduling / transport methods are thread-
//!   safe per Apple docs (internally synchronized with the render
//!   thread).
//! * `AVAudioFormat` is immutable after init.
//! * `AVAudioEngine` and `AVAudioInputNode`: graph mutations and
//!   start/stop happen from the audio source's owning thread. The
//!   tap callback runs on a CoreAudio RT thread but only reads the
//!   buffer it's handed (no node touch).
//!
//! Each retained pointer is wrapped in [`SendNode`] with `unsafe impl
//! Send + Sync` reflecting those guarantees.
//!
//! ## Why `engine.startAndReturnError` runs on the main thread
//!
//! Calling that API from a Tokio worker thread hangs forever on
//! macOS — CoreAudio internally dispatches sub-tasks to the main
//! queue and blocks until they complete, deadlocking when the caller
//! is itself a non-main thread that hasn't drained the main queue.
//! [`main_thread_start`] uses `dispatch_sync_f` against
//! `_dispatch_main_q` to jump the call to the main queue, blocks the
//! caller until the dispatched closure completes, and returns the
//! `NSError` (if any) by raw pointer back-channel.

use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, Result};
use block2::RcBlock;
use objc2::rc::Retained;
use objc2::AllocAnyThread;
use objc2_avf_audio::{
    AVAudioEngine, AVAudioFormat, AVAudioInputNode, AVAudioNodeCompletionHandler,
    AVAudioPCMBuffer, AVAudioPlayerNode, AVAudioTime,
};
use objc2_foundation::NSError;
use tokio::sync::mpsc;

use crate::audio::core::barge_in::Flushable;
use crate::audio::io::{AudioDriverConfig, AudioSink, AudioSource, PlaybackConfig};
use crate::media::AudioFrame;

/// Send + Sync wrapper for a `Retained<T>` that the Apple framework
/// promises is safe to use across threads, but `objc2` doesn't know
/// about. Each construction site documents the specific Apple
/// guarantee it relies on.
struct SendNode<T>(Retained<T>);

// SAFETY: each field this wraps is documented to be thread-safe at the
// Apple API level (see module docs). The wrapper exists solely to
// bridge that to Rust's type system.
unsafe impl<T> Send for SendNode<T> {}
unsafe impl<T> Sync for SendNode<T> {}

impl<T> std::ops::Deref for SendNode<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

/// Send + Sync wrapper for the `AVAudioNodeCompletionHandler` raw
/// pointer we hand to `scheduleBuffer:completionHandler:` on every
/// push.
///
/// **Load-bearing invariant:** the underlying ObjC block MUST stay
/// captureless (`|| {}`). The block is `RcBlock::into_raw`-leaked
/// for the engine's lifetime and CAN be invoked by the audio render
/// thread *after* `EngineState` has been dropped (CoreAudio holds
/// scheduled-buffer references past our drop). With no captures
/// that's a thread-safe no-op. Adding any capture (e.g. an
/// `mpsc::Sender` to signal buffer-played) would create a
/// use-after-free path: the captured value's destructor runs on
/// `EngineState` drop, but the leaked block still references it.
/// Don't add captures here without re-architecting block ownership.
struct SendCompletionBlock(AVAudioNodeCompletionHandler);
// SAFETY: underlying ObjC block is `|| {}` with no captures —
// invoking it from any thread, at any time, is a no-op. See the
// invariant above.
unsafe impl Send for SendCompletionBlock {}
unsafe impl Sync for SendCompletionBlock {}

/// Shared state between the source and sink halves. Drop tears down
/// VPIO and stops the engine.
struct EngineState {
    engine: SendNode<AVAudioEngine>,
    input_node: SendNode<AVAudioInputNode>,
    player: SendNode<AVAudioPlayerNode>,
    /// Format the player is connected to the main mixer at — also the
    /// format every scheduled `AVAudioPCMBuffer` must use.
    player_format: SendNode<AVAudioFormat>,
    /// One-off no-op completion handler reused across every
    /// `scheduleBuffer:completionHandler:` call. Constructed via
    /// `RcBlock::into_raw` so it leaks (~few hundred bytes) for the
    /// life of the engine — a one-time cost that avoids per-push
    /// allocation AND avoids relying on Apple's documented-but-not-
    /// retrievable `Block_copy` semantics of the schedule API.
    completion_block: SendCompletionBlock,
    /// voiceIOFormat sample rate — the device's native rate, which
    /// VPIO forces input and output to share. Cached at construction
    /// so the `AudioSource::sample_rate()` / `AudioSink::sample_rate()`
    /// trait impls don't re-query the node.
    voice_io_rate: u32,
    /// Channel count the input bus naturally produces post-VPIO. The
    /// tap is installed at this channel count (Apple's `installTap`
    /// requires the tap format to match the bus's output format —
    /// unlike `connect()`, no implicit `AVAudioConverter` is
    /// inserted). The tap callback downmixes to mono before
    /// publishing.
    input_channels: u16,
    /// True after `engine.startAndReturnError` succeeds; reset on
    /// `engine.stop`. The source owns lifecycle; the sink reads it to
    /// decide whether `flush()` should re-arm the player.
    engine_running: AtomicBool,
}

impl Drop for EngineState {
    fn drop(&mut self) {
        unsafe {
            // Order matters: stop the engine FIRST so the underlying
            // I/O Audio Unit is uninitialized, then toggle VPIO off
            // to release the system-audio duck. Reversing this order
            // returns -10849 (`kAudioUnitErr_Initialized`) — the
            // property can't be changed on a still-initialized unit.
            if self.engine.isRunning() {
                self.engine.stop();
            }

            if self.input_node.isVoiceProcessingEnabled() {
                if let Err(err) = self.input_node.setVoiceProcessingEnabled_error(false) {
                    // -10849 (`kAudioUnitErr_Initialized`) here means
                    // the AU stayed initialized through stop()
                    // (e.g. the engine was prepared but never
                    // started). It's benign on shutdown — the duck
                    // releases when the engine deallocates regardless
                    // — so suppress the warning to avoid log noise on
                    // every clean shutdown.
                    if err.code() != -10849 {
                        log::warn!(
                            "VPIO: setVoiceProcessingEnabled(false) on drop: {}",
                            ns_error_str(&err)
                        );
                    }
                }
            }
        }
    }
}

/// macOS Voice Processing I/O audio backend. Construct once, then call
/// [`source()`](Self::source) and [`sink()`](Self::sink) to get the
/// halves the engine builder needs. Drop releases the AVAudioEngine.
pub struct VpioAudioIo {
    state: Arc<EngineState>,
}

impl VpioAudioIo {
    /// Build the AVAudioEngine with VPIO engaged. Mirrors Apple's
    /// `AVEchoTouch/AudioEngine.swift` setup sequence step-for-step:
    ///
    /// 1. Create engine + every player node up front.
    /// 2. `attachNode(player)` — must run BEFORE
    ///    `setVoiceProcessingEnabled` (per WWDC19 §510 the engine
    ///    must be in a configured-but-stopped state).
    /// 3. Reach `mainMixerNode` (forces the lazy mixer→output edge to
    ///    materialise so we can re-connect it explicitly below).
    /// 4. `inputNode.setVoiceProcessingEnabled(true)`.
    /// 5. Pick ONE canonical `voiceIOFormat` — mono Float32 at the
    ///    output node's native rate. Used on every connect AND on
    ///    the input tap. This is the single biggest difference vs.
    ///    the v2 attempt: VPIO's combined I/O Audio Unit validates
    ///    that the input scope, output scope, and mixer scopes all
    ///    speak the same PCM format. Mismatches surface as -10875
    ///    (`kAudioUnitErr_FailedInitialization`) at `start()`.
    /// 6. Connect `player → mainMixer` AND `mainMixer → outputNode`
    ///    at `voiceIOFormat`. The second edge is the one v2 missed —
    ///    we previously relied on AVAudioEngine's lazy auto-connect,
    ///    which uses the device's native multi-channel format.
    /// 7. `engine.prepare()` — pre-allocates render-thread buffers
    ///    against the now-canonical graph.
    ///
    /// Engine isn't started yet — call `source().start(tx)` to install
    /// the tap and begin capturing.
    ///
    /// `capture` and `playback` are mostly advisory; VPIO dictates
    /// the format. The sink and source both report `voiceIOFormat`'s
    /// rate (mono). The pipeline's existing resamplers (the same
    /// chain the cpal backend uses) match TTS output to it.
    pub fn new(capture: AudioDriverConfig, playback: PlaybackConfig) -> Result<Self> {
        let _ = capture;
        let _ = playback;

        unsafe {
            // Step 1 + 2: build the graph nodes BEFORE enabling VPIO.
            let engine = AVAudioEngine::new();
            let player = AVAudioPlayerNode::new();
            engine.attachNode(&player);

            // Step 3: touch mainMixerNode so the lazy mixer→output
            // edge is in place before we re-connect at voiceIOFormat.
            let mixer = engine.mainMixerNode();
            let output_node = engine.outputNode();
            let input_node = engine.inputNode();

            // Step 4: enable VPIO. Per Apple's docs the call may fail
            // if the underlying device pair is non-aggregatable; we
            // surface the NSError so the engine builder can decide
            // whether to fall back.
            input_node
                .setVoiceProcessingEnabled_error(true)
                .map_err(|err| {
                    anyhow!("setVoiceProcessingEnabled failed: {}", ns_error_str(&err))
                })?;
            log::info!("VPIO: voice processing enabled on input node");

            // Diagnostic logging — what each node reports post-VPIO.
            // Useful when triaging -10875: if input_rate ≠ output_rate
            // the device pair can't be voice-processed and the unit
            // will fail at Initialize().
            let input_format = input_node.outputFormatForBus(0);
            let input_rate = input_format.sampleRate() as u32;
            let input_channels = input_format.channelCount() as u16;
            log::info!(
                "VPIO: input format = {} Hz, {} ch (post-VPIO)",
                input_rate,
                input_channels,
            );
            let output_format = output_node.outputFormatForBus(0);
            let output_rate = output_format.sampleRate() as u32;
            log::info!(
                "VPIO: output format = {} Hz, {} ch",
                output_rate,
                output_format.channelCount() as u16,
            );

            // Step 5: pick the single canonical voiceIOFormat. Mono
            // Float32 at the output node's native rate. This format
            // flows through every edge of the graph and into the tap;
            // any other format on any edge breaks VPIO unit init.
            let voice_io_format = AVAudioFormat::initStandardFormatWithSampleRate_channels(
                AVAudioFormat::alloc(),
                f64::from(output_rate),
                1,
            )
            .ok_or_else(|| {
                let _ = input_node.setVoiceProcessingEnabled_error(false);
                anyhow!("AVAudioFormat init failed for {} Hz mono", output_rate)
            })?;
            log::info!(
                "VPIO: voiceIOFormat = {} Hz, mono Float32 deinterleaved",
                output_rate,
            );

            // Step 6: connect every edge at voiceIOFormat.
            //   player → mainMixer
            //   mainMixer → outputNode   (LOAD-BEARING — v2 missed this)
            engine.connect_to_format(&player, &mixer, Some(&voice_io_format));
            engine.connect_to_format(&mixer, &output_node, Some(&voice_io_format));
            log::info!("VPIO: graph connected (player→mixer→output) at voiceIOFormat");

            // Pre-build a no-op completion block once and reuse it for
            // every schedule call. `into_raw` leaks the RcBlock so the
            // pointer stays valid for the engine's lifetime.
            let completion_rc = RcBlock::new(|| {});
            let completion_ptr: AVAudioNodeCompletionHandler =
                RcBlock::into_raw(completion_rc).cast();

            // Step 7: prepare the graph. Apple's sample does this
            // before start; previously we skipped it on a hunch, but
            // that hunch was wrong — start()'s implicit prepare doesn't
            // run early enough on macOS and skipping it was costing us
            // first-start latency for no reason.
            engine.prepare();

            let state = Arc::new(EngineState {
                engine: SendNode(engine),
                input_node: SendNode(input_node),
                player: SendNode(player),
                player_format: SendNode(voice_io_format),
                completion_block: SendCompletionBlock(completion_ptr),
                voice_io_rate: output_rate,
                input_channels: input_channels.max(1),
                engine_running: AtomicBool::new(false),
            });

            Ok(Self { state })
        }
    }

    /// Build the `AudioSource` half. Cheap; the source borrows the
    /// shared engine state via `Arc`.
    pub fn source(&self) -> VpioAudioSource {
        VpioAudioSource {
            state: self.state.clone(),
            tap_installed: false,
        }
    }

    /// Build the `AudioSink` handle. Cheap and `Send + Sync` — clone
    /// freely; all clones push into the same player.
    pub fn sink(&self) -> VpioPlaybackHandle {
        VpioPlaybackHandle {
            state: self.state.clone(),
        }
    }

    /// voiceIOFormat sample rate — the rate both
    /// [`VpioAudioSource::sample_rate`] and
    /// [`VpioPlaybackHandle::sample_rate`] report. Under VPIO,
    /// input and output share this single rate.
    pub fn voice_io_rate(&self) -> u32 {
        self.state.voice_io_rate
    }
}

/// `AudioSource` half. Owns the tap lifecycle.
pub struct VpioAudioSource {
    state: Arc<EngineState>,
    tap_installed: bool,
}

impl AudioSource for VpioAudioSource {
    fn start(&mut self, tx: mpsc::Sender<AudioFrame>) -> Result<()> {
        if self.tap_installed {
            return Ok(());
        }

        // Mic permission gate: without authorization,
        // `AVAudioEngine.startAndReturnError` hangs forever on macOS
        // instead of returning a clean error. Surface a typed message
        // so the UI can prompt the user to open System Settings.
        match super::mic_permission() {
            super::MicPermission::Denied => {
                return Err(anyhow!(
                    "Microphone access denied. Open System Settings → \
                     Privacy & Security → Microphone, enable Voxtine, \
                     then restart the app."
                ));
            }
            super::MicPermission::Restricted => {
                return Err(anyhow!(
                    "Microphone access is restricted by your organisation \
                     or parental controls."
                ));
            }
            // NotDetermined is fine: the OS will throw up the consent
            // sheet on the first sample-fetch and we're allowed to
            // wait for the user to click Allow.
            _ => {}
        }

        let sample_rate = self.state.voice_io_rate;
        let channels = self.state.input_channels as usize;

        // Tap block runs on a CoreAudio real-time thread. We install
        // the tap with `format: nil` below so the buffer we see here
        // is at the input bus's natural post-VPIO format (sample rate
        // equals voiceIOFormat's rate per Apple's I/O-binding rule,
        // but channel count can be anything from 1 to N depending on
        // the physical mic array). Downmix to mono inside the
        // callback. Keep it tight: no locks, no allocations beyond
        // the `Vec<f32>` we hand off.
        let block = RcBlock::new(
            move |buffer: NonNull<AVAudioPCMBuffer>, _time: NonNull<AVAudioTime>| {
                // SAFETY: `buffer` is non-null by the AVAudioNodeTapBlock
                // contract; AVAudioPCMBuffer's float pointer + frame
                // length are stable for the duration of the callback.
                unsafe {
                    let buf = buffer.as_ref();
                    let frames = buf.frameLength() as usize;
                    if frames == 0 {
                        return;
                    }
                    let channel_data = buf.floatChannelData();
                    if channel_data.is_null() {
                        return;
                    }
                    let mut samples: Vec<f32> = Vec::with_capacity(frames);
                    if channels <= 1 {
                        let ch0 = (*channel_data).as_ptr();
                        samples.extend_from_slice(std::slice::from_raw_parts(ch0, frames));
                    } else {
                        // Mean across channels. Works for any channel
                        // count — multi-mic arrays on Apple Silicon
                        // collapse the same way as a stereo mic.
                        let inv = 1.0_f32 / channels as f32;
                        for i in 0..frames {
                            let mut acc = 0.0f32;
                            for c in 0..channels {
                                let ch_ptr = (*channel_data.add(c)).as_ptr();
                                acc += *ch_ptr.add(i);
                            }
                            samples.push(acc * inv);
                        }
                    }
                    let _ = tx.try_send(AudioFrame::new_mono(samples, sample_rate));
                }
            },
        );

        unsafe {
            let block_ptr = RcBlock::into_raw(block).cast();

            // Apple's `installTapOnBus` requires the tap format to
            // *match* the bus's output format — unlike `connect()` it
            // does NOT insert an implicit AVAudioConverter. Passing a
            // canonical mono format here (when the input bus naturally
            // produces multi-channel post-VPIO on devices with
            // beam-formed mic arrays) raises an NSException that
            // crosses the FFI boundary and aborts the process. Pass
            // `None` so the tap inherits the bus's natural format and
            // downmix in the callback above.
            log::info!(
                "VPIO: installing input tap ({} Hz, {} ch — bus-native, downmix in callback)",
                self.state.voice_io_rate,
                self.state.input_channels,
            );
            self.state.input_node.installTapOnBus_bufferSize_format_block(
                0,
                4096,
                None,
                block_ptr,
            );
            // Mark the tap as installed BEFORE attempting to start
            // the engine. AVAudioEngine rejects a second tap on the
            // same bus with an NSException that crosses the FFI
            // boundary and aborts; if start fails and the caller
            // retries, `stop()` must run the removal path on the
            // way out. Setting the flag here guarantees that.
            self.tap_installed = true;

            log::info!("VPIO: dispatching engine.startAndReturnError to main thread");
            if let Some(msg) = main_thread_start(&self.state.engine) {
                return Err(anyhow!("AVAudioEngine start: {msg}"));
            }
            self.state.engine_running.store(true, Ordering::SeqCst);

            self.state.player.play();
        }
        log::info!(
            "VPIO: capture started — {} Hz mono (voiceIOFormat)",
            self.state.voice_io_rate,
        );
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        if !self.tap_installed {
            return Ok(());
        }
        unsafe {
            self.state.input_node.removeTapOnBus(0);
            self.state.player.stop();
            if self.state.engine.isRunning() {
                self.state.engine.stop();
            }
        }
        self.state.engine_running.store(false, Ordering::SeqCst);
        self.tap_installed = false;
        log::info!("VPIO: capture stopped");
        Ok(())
    }

    fn is_capturing(&self) -> bool {
        self.tap_installed
    }

    fn sample_rate(&self) -> u32 {
        self.state.voice_io_rate
    }
}

/// `AudioSink` half. Cloneable handle into the shared player.
#[derive(Clone)]
pub struct VpioPlaybackHandle {
    state: Arc<EngineState>,
}

impl VpioPlaybackHandle {
    pub fn sample_rate(&self) -> u32 {
        self.state.voice_io_rate
    }

    pub fn channels(&self) -> u16 {
        1
    }

    fn schedule_samples(&self, samples: &[f32], frame_channels: u16) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        // The player is connected at voiceIOFormat (mono Float32);
        // see [`VpioAudioIo::new`]. Multi-channel input is rejected
        // here so callers know to downmix upstream — silent stereo
        // truncation is a worse failure mode than a clear error.
        if frame_channels != 1 {
            anyhow::bail!(
                "VPIO sink expects mono frames; got {} channels — downmix upstream",
                frame_channels,
            );
        }
        let frame_count = samples.len() as u32;
        if frame_count == 0 {
            return Ok(());
        }

        unsafe {
            let buffer = AVAudioPCMBuffer::initWithPCMFormat_frameCapacity(
                AVAudioPCMBuffer::alloc(),
                &self.state.player_format,
                frame_count,
            )
            .ok_or_else(|| {
                anyhow!("AVAudioPCMBuffer init failed (frames={})", frame_count)
            })?;
            buffer.setFrameLength(frame_count);

            let channel_data = buffer.floatChannelData();
            if channel_data.is_null() {
                anyhow::bail!("AVAudioPCMBuffer.floatChannelData was NULL");
            }

            // voiceIOFormat is mono → one channel pointer.
            let dst = (*channel_data).as_ptr();
            std::ptr::copy_nonoverlapping(samples.as_ptr(), dst, frame_count as usize);

            // scheduleBuffer:completionHandler: requires a non-null
            // block. We reuse one shared no-op completion handler
            // from EngineState, leaked once at construction.
            self.state
                .player
                .scheduleBuffer_completionHandler(&buffer, self.state.completion_block.0);
        }
        Ok(())
    }
}

impl AudioSink for VpioPlaybackHandle {
    fn push_frame(&self, frame: &AudioFrame) -> Result<()> {
        if frame.sample_rate != self.state.voice_io_rate {
            anyhow::bail!(
                "VPIO sink is {} Hz but frame is {} Hz; resample before push_frame",
                self.state.voice_io_rate,
                frame.sample_rate,
            );
        }
        self.schedule_samples(&frame.samples, frame.channels)
    }

    fn sample_rate(&self) -> u32 {
        self.state.voice_io_rate
    }

    fn channels(&self) -> u16 {
        1
    }
}

impl Flushable for VpioPlaybackHandle {
    fn flush(&self) {
        unsafe {
            // stop() drops every scheduled buffer + halts playback.
            // Re-arm with play() so the next push schedules onto a
            // live player. Skip play() if the engine isn't running yet
            // — calling it before engine start is a no-op but
            // log-noisy on some macOS versions.
            self.state.player.stop();
            if self.state.engine_running.load(Ordering::SeqCst) {
                self.state.player.play();
            }
        }
    }
}

fn ns_error_str(err: &Retained<NSError>) -> String {
    err.localizedDescription().to_string()
}

/// Run `AVAudioEngine.startAndReturnError` on the main thread.
/// Returns `Some(error_string)` on failure, `None` on success.
///
/// CoreAudio internally dispatches sub-tasks to the main queue while
/// initializing the I/O Audio Unit and blocks until they complete; if
/// `startAndReturnError` is called from a non-main thread that
/// happens to BE blocking the main queue (Tokio worker waiting on a
/// main-thread call, etc.) the result is a deadlock. Routing the
/// call to the main queue via `dispatch_sync_f` sidesteps that.
///
/// Special case: if we are already on the main thread,
/// `dispatch_sync_f` to that same queue would self-deadlock. The
/// `pthread_main_np()` guard catches that and runs the call in
/// place.
unsafe fn main_thread_start(engine: &AVAudioEngine) -> Option<String> {
    #[link(name = "System", kind = "dylib")]
    extern "C" {
        // 1 if the calling thread is the process's main thread.
        fn pthread_main_np() -> std::ffi::c_int;
        // `dispatch_get_main_queue()` is a static-inline in the SDK
        // headers; the actual exported symbol is the queue object
        // `_dispatch_main_q`. Linking against `System` (the umbrella
        // dylib) picks up libdispatch without needing a separate
        // `-ldispatch`, which doesn't exist as a standalone library
        // on macOS.
        static _dispatch_main_q: std::ffi::c_void;
        fn dispatch_sync_f(
            queue: *const std::ffi::c_void,
            context: *mut std::ffi::c_void,
            work: unsafe extern "C" fn(*mut std::ffi::c_void),
        );
    }

    if pthread_main_np() != 0 {
        log::info!("VPIO: already on main thread, calling startAndReturnError directly");
        return match engine.startAndReturnError() {
            Ok(()) => {
                log::info!("VPIO: engine.startAndReturnError ok");
                None
            }
            Err(err) => {
                let msg = ns_error_str(&err);
                log::error!("VPIO: engine.startAndReturnError failed: {msg}");
                Some(msg)
            }
        };
    }

    struct Ctx {
        engine: *const AVAudioEngine,
        error: Option<String>,
    }
    // SAFETY: dispatch_sync_f blocks until `do_start` returns, so the
    // pointer stays valid and the result is written before we read it.
    unsafe impl Send for Ctx {}

    unsafe extern "C" fn do_start(raw: *mut std::ffi::c_void) {
        let ctx = &mut *(raw as *mut Ctx);
        let engine = &*ctx.engine;
        match engine.startAndReturnError() {
            Ok(()) => log::info!("VPIO: engine.startAndReturnError ok"),
            Err(err) => {
                let msg = ns_error_str(&err);
                log::error!("VPIO: engine.startAndReturnError failed: {msg}");
                ctx.error = Some(msg);
            }
        }
    }

    let mut ctx = Ctx {
        engine: engine as *const AVAudioEngine,
        error: None,
    };
    dispatch_sync_f(
        &_dispatch_main_q as *const std::ffi::c_void,
        &mut ctx as *mut Ctx as *mut std::ffi::c_void,
        do_start,
    );
    ctx.error
}
