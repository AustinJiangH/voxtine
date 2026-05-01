//! Voice Processing I/O — macOS hardware AEC backend implementation.
//!
//! Compiled only on `cfg(all(target_os = "macos", feature = "vpio"))`;
//! the parent `vpio/mod.rs` keeps a no-op surface on every other target
//! so consumers don't see different APIs per platform.
//!
//! ## Architecture
//!
//! * [`VpioAudioIo`] is the *owner*. It creates a single `AVAudioEngine`,
//!   enables Voice Processing I/O on the input node, attaches an
//!   `AVAudioPlayerNode` to the main mixer, and stores both. Exposes
//!   `source()` and `sink()` accessors that hand out the public-facing
//!   handles.
//! * [`VpioAudioSource`] implements [`AudioSource`]. On `start(tx)` it
//!   installs an input-node tap, starts the engine, and starts the
//!   player. Tap callbacks downmix to mono `f32` and `try_send` an
//!   [`AudioFrame`] on `tx`.
//! * [`VpioPlaybackHandle`] implements [`AudioSink`] + [`Flushable`].
//!   Each `push_frame` allocates an `AVAudioPCMBuffer` matching the
//!   player's connection format, copies the samples in, and schedules
//!   it on the player. Flush clears the player's queue (`stop` +
//!   `play`).
//!
//! Both halves share the same `AVAudioEngine` instance via
//! `Arc<EngineState>`. That's load-bearing: VPIO uses the engine's
//! own playback as the far-end reference for echo cancellation, so
//! playback MUST flow through the same engine the input tap is on.
//! Wiring playback through a separate cpal stream defeats VPIO
//! entirely.
//!
//! ## Thread safety
//!
//! `Retained<T>` for AVFoundation classes is not `Send`/`Sync` by
//! default in `objc2`. For our usage:
//!
//! * `AVAudioPlayerNode`'s scheduling / transport methods are thread-
//!   safe per Apple docs (internally synchronized with the render
//!   thread).
//! * `AVAudioFormat` is immutable after init.
//! * `AVAudioEngine` and `AVAudioInputNode`: graph mutations and
//!   start/stop happen from the audio source's owning thread; the tap
//!   callback runs on a CoreAudio RT thread but only reads the buffer
//!   passed to it (no node touch).
//!
//! We wrap each retained pointer in [`SendNode`] with `unsafe impl
//! Send + Sync` reflecting those guarantees.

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
/// about. Each use site documents the specific Apple guarantee it
/// relies on (see the doc comments at construction).
struct SendNode<T>(Retained<T>);

// SAFETY: Each field this wraps is documented to be thread-safe at the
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

/// Send + Sync wrapper for an `AVAudioNodeCompletionHandler` raw
/// pointer. The block has no captures (`|| {}`) and no shared state, so
/// concurrent invocation from the audio render thread is trivially
/// safe. Wrapped purely to satisfy `Arc<EngineState>` auto-traits.
struct SendCompletionBlock(AVAudioNodeCompletionHandler);
// SAFETY: Underlying ObjC block is `|| {}` with no captures — invoking
// it from any thread is a no-op.
unsafe impl Send for SendCompletionBlock {}
unsafe impl Sync for SendCompletionBlock {}

/// Shared state between source and sink halves. Drop tears down VPIO
/// + stops the engine.
struct EngineState {
    engine: SendNode<AVAudioEngine>,
    input_node: SendNode<AVAudioInputNode>,
    player: SendNode<AVAudioPlayerNode>,
    /// Format the player is connected to the main mixer with. Every
    /// scheduled buffer must match this format.
    player_format: SendNode<AVAudioFormat>,
    /// One-off no-op completion handler reused across every
    /// `scheduleBuffer:completionHandler:` call. Constructed via
    /// `RcBlock::into_raw` so it leaks (~few hundred bytes) for the
    /// life of the engine — a one-time cost that avoids per-push
    /// allocation AND avoids relying on Apple's documented-but-not-
    /// retrievable `Block_copy` semantics of the schedule API.
    completion_block: SendCompletionBlock,
    /// Native input format VPIO emits — the input node's
    /// `outputFormatForBus:0` after VPIO is enabled. Cached so the
    /// AudioSource can advertise it via `sample_rate()` without
    /// touching the node again.
    input_sample_rate: u32,
    input_channels: u16,
    playback_sample_rate: u32,
    playback_channels: u16,
    /// True after `engine.startAndReturnError` succeeds; reset on
    /// `engine.stop`. The source owns lifecycle; the sink reads it to
    /// decide whether `flush()` should re-arm the player.
    engine_running: AtomicBool,
}

impl Drop for EngineState {
    fn drop(&mut self) {
        unsafe {
            // Disable VPIO before tear-down so the system audio duck
            // is released. Errors logged + swallowed: Drop can't fail
            // and a leaked duck on process exit isn't worth a panic.
            if self.input_node.isVoiceProcessingEnabled() {
                if let Err(err) = self.input_node.setVoiceProcessingEnabled_error(false) {
                    log::warn!(
                        "VPIO: setVoiceProcessingEnabled(false) on drop: {}",
                        ns_error_str(&err)
                    );
                }
            }
            if self.engine.isRunning() {
                self.engine.stop();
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
    /// Create the AVAudioEngine, enable VPIO on the input node, attach
    /// a player to the main mixer. Engine isn't started yet — call
    /// `source().start(tx)` to install the tap and begin capturing.
    ///
    /// `capture` is advisory: VPIO picks its own input format and the
    /// source advertises that via `sample_rate()`. `playback`'s
    /// `sample_rate` and `channels` ARE honoured — the player is
    /// connected at that exact format, so callers that push
    /// [`AudioFrame`]s must produce audio at this rate.
    pub fn new(capture: AudioDriverConfig, playback: PlaybackConfig) -> Result<Self> {
        let _ = capture;
        let playback_rate = playback.sample_rate.max(8_000);
        let playback_ch = playback.channels.max(1);

        unsafe {
            let engine = AVAudioEngine::new();
            let input_node = engine.inputNode();

            // Voice Processing I/O must be enabled BEFORE we query the
            // node's format — enabling changes the natural format and
            // the engine documents that toggling VPIO on a running
            // graph is undefined.
            input_node
                .setVoiceProcessingEnabled_error(true)
                .map_err(|err| {
                    anyhow!("setVoiceProcessingEnabled failed: {}", ns_error_str(&err))
                })?;
            log::info!("VPIO: voice processing enabled on input node");

            let input_format = input_node.outputFormatForBus(0);
            let input_rate = input_format.sampleRate() as u32;
            let input_channels = input_format.channelCount() as u16;
            log::info!(
                "VPIO: input format = {} Hz, {} ch (post-VPIO)",
                input_rate, input_channels,
            );

            // Standard formats only support 1-2 channels. If VPIO
            // returns a multi-channel input (aggregate device, pro audio
            // interface, virtual device chain), we can't build the
            // connect format AVAudioPlayerNode requires. Bail with a
            // clear error and disable VPIO so the duck releases.
            if input_channels == 0 || input_channels > 2 {
                let _ = input_node.setVoiceProcessingEnabled_error(false);
                return Err(anyhow!(
                    "VPIO returned an unsupported {}-channel input format. \
                     Switch the system input device to a mono/stereo mic, \
                     or set VOIXTIN_DISABLE_VPIO=1 to use cpal.",
                    input_channels,
                ));
            }

            log::info!("VPIO: creating AVAudioPlayerNode");
            let player = AVAudioPlayerNode::new();

            let completion_rc = RcBlock::new(|| {});
            let completion_ptr: AVAudioNodeCompletionHandler =
                RcBlock::into_raw(completion_rc).cast();

            log::info!("VPIO: attaching player to engine");
            engine.attachNode(&player);
            log::info!("VPIO: fetching mainMixerNode (auto-attaches mixer→output)");
            let mixer = engine.mainMixerNode();
            log::info!("VPIO: mainMixerNode ready");

            // Build a Float32-deinterleaved version of the input format
            // for the connection. AVAudioPlayerNode requires that
            // specific layout regardless of what VPIO returned natively.
            log::info!("VPIO: building connect format ({} Hz, {} ch)", input_rate, input_channels);
            let connect_format = match AVAudioFormat::initStandardFormatWithSampleRate_channels(
                AVAudioFormat::alloc(),
                input_format.sampleRate(),
                input_format.channelCount(),
            ) {
                Some(fmt) => fmt,
                None => {
                    let _ = input_node.setVoiceProcessingEnabled_error(false);
                    return Err(anyhow!(
                        "AVAudioFormat init failed for connect format ({} ch)",
                        input_format.channelCount(),
                    ));
                }
            };
            log::info!(
                "VPIO: connecting player→mixer at {} Hz, {} ch (Float32 deinterleaved)",
                connect_format.sampleRate() as u32,
                connect_format.channelCount() as u16,
            );
            engine.connect_to_format(&player, &mixer, Some(&connect_format));
            log::info!("VPIO: player→mixer connected");

            // The user-visible playback format is what callers must
            // produce for push_frame. Buffers scheduled at this format
            // are resampled by AVAudioEngine to the connect format
            // above before reaching the mixer.
            let player_format = match AVAudioFormat::initStandardFormatWithSampleRate_channels(
                AVAudioFormat::alloc(),
                f64::from(playback_rate),
                u32::from(playback_ch),
            ) {
                Some(fmt) => fmt,
                None => {
                    let _ = input_node.setVoiceProcessingEnabled_error(false);
                    return Err(anyhow!(
                        "AVAudioFormat init failed for {} ch (>2 unsupported)",
                        playback_ch,
                    ));
                }
            };

            // prepare() pre-allocates render-thread buffers. Not strictly
            // required but makes the first start cheaper.
            engine.prepare();

            let state = Arc::new(EngineState {
                engine: SendNode(engine),
                input_node: SendNode(input_node),
                player: SendNode(player),
                player_format: SendNode(player_format),
                completion_block: SendCompletionBlock(completion_ptr),
                input_sample_rate: input_rate,
                input_channels: input_channels.max(1),
                playback_sample_rate: playback_rate,
                playback_channels: playback_ch,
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

    /// Sample rate VPIO is producing on the input side. Cached at
    /// construction.
    pub fn input_sample_rate(&self) -> u32 {
        self.state.input_sample_rate
    }

    /// Sample rate the playback player is connected at.
    pub fn playback_sample_rate(&self) -> u32 {
        self.state.playback_sample_rate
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

        // Guard before calling startAndReturnError — on macOS that API
        // hangs indefinitely when mic access is denied instead of
        // returning a clean error.
        match super::mic_permission() {
            super::MicPermission::Denied => {
                return Err(anyhow!(
                    "Microphone access denied. Open System Settings → \
                     Privacy & Security → Microphone and enable Voixtin, \
                     then restart the app."
                ));
            }
            super::MicPermission::Restricted => {
                return Err(anyhow!(
                    "Microphone access is restricted by your organisation \
                     or parental controls."
                ));
            }
            _ => {}
        }

        let sample_rate = self.state.input_sample_rate;
        let channels = self.state.input_channels as usize;

        // Tap block runs on a CoreAudio real-time thread. Keep it
        // tight: read the buffer, downmix to mono, try_send. No
        // allocations beyond the Vec<f32> we hand off.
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
                        // Non-float buffer — should not occur post-VPIO.
                        return;
                    }
                    let mut samples: Vec<f32> = Vec::with_capacity(frames);
                    if channels <= 1 {
                        let ch0 = (*channel_data).as_ptr();
                        samples.extend_from_slice(std::slice::from_raw_parts(ch0, frames));
                    } else {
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
            log::info!("VPIO: installing input tap");
            self.state.input_node.installTapOnBus_bufferSize_format_block(
                0,
                4096,
                None,
                block_ptr,
            );

            // AVAudioEngine.startAndReturnError must run on the main thread.
            // Calling it from a background thread causes a deadlock because
            // CoreAudio internally dispatches back to the main queue
            // synchronously. Use dispatch_sync_f to jump to the main queue
            // for this single call, blocking the engine thread until done.
            log::info!("VPIO: dispatching startAndReturnError to main thread");
            let start_err = main_thread_start(&self.state.engine);
            if let Some(msg) = start_err {
                return Err(anyhow!("AVAudioEngine start: {msg}"));
            }
            log::info!("VPIO: engine started, calling player.play()");
            self.state.engine_running.store(true, Ordering::SeqCst);
            self.state.player.play();
        }

        self.tap_installed = true;
        log::info!(
            "VPIO: capture started — {} Hz, {} ch (post-VPIO)",
            self.state.input_sample_rate, self.state.input_channels,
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
        self.state.input_sample_rate
    }
}

/// `AudioSink` half. Cloneable handle into the shared player.
#[derive(Clone)]
pub struct VpioPlaybackHandle {
    state: Arc<EngineState>,
}

impl VpioPlaybackHandle {
    pub fn sample_rate(&self) -> u32 {
        self.state.playback_sample_rate
    }

    pub fn channels(&self) -> u16 {
        self.state.playback_channels
    }

    fn schedule_samples(&self, samples: &[f32], frame_channels: u16) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        let player_channels = self.state.playback_channels as usize;
        let frame_count = (samples.len() / frame_channels.max(1) as usize) as u32;
        if frame_count == 0 {
            return Ok(());
        }

        unsafe {
            let buffer = AVAudioPCMBuffer::initWithPCMFormat_frameCapacity(
                AVAudioPCMBuffer::alloc(),
                &self.state.player_format,
                frame_count,
            )
            .ok_or_else(|| anyhow!("AVAudioPCMBuffer init failed (frames={})", frame_count))?;
            buffer.setFrameLength(frame_count);

            let channel_data = buffer.floatChannelData();
            if channel_data.is_null() {
                anyhow::bail!("AVAudioPCMBuffer.floatChannelData was NULL");
            }

            let frames = frame_count as usize;
            if frame_channels as usize == 1 {
                // Mono in → replicate across all player channels (VPIO
                // standard format is deinterleaved, one ptr per channel).
                for c in 0..player_channels {
                    let dst = (*channel_data.add(c)).as_ptr();
                    std::ptr::copy_nonoverlapping(samples.as_ptr(), dst, frames);
                }
            } else if frame_channels as usize == player_channels {
                // Channel count matches: deinterleave from the caller's
                // interleaved buffer.
                for c in 0..player_channels {
                    let dst = (*channel_data.add(c)).as_ptr();
                    for i in 0..frames {
                        *dst.add(i) = samples[i * player_channels + c];
                    }
                }
            } else {
                anyhow::bail!(
                    "VPIO sink: frame channels {} don't match player {}; resample/downmix first",
                    frame_channels, player_channels,
                );
            }

            // scheduleBuffer:completionHandler: takes a non-null block.
            // Reuse the shared no-op completion handler from
            // EngineState — constructed once, leaks once. Avoids a
            // per-push allocation AND avoids relying on Apple's
            // Block_copy semantics for the per-call alternative.
            self.state
                .player
                .scheduleBuffer_completionHandler(&buffer, self.state.completion_block.0);
        }
        Ok(())
    }
}

impl AudioSink for VpioPlaybackHandle {
    fn push_frame(&self, frame: &AudioFrame) -> Result<()> {
        if frame.sample_rate != self.state.playback_sample_rate {
            anyhow::bail!(
                "VPIO sink is {} Hz but frame is {} Hz; resample before push_frame",
                self.state.playback_sample_rate, frame.sample_rate,
            );
        }
        self.schedule_samples(&frame.samples, frame.channels)
    }

    fn sample_rate(&self) -> u32 {
        self.state.playback_sample_rate
    }

    fn channels(&self) -> u16 {
        self.state.playback_channels
    }
}

impl Flushable for VpioPlaybackHandle {
    fn flush(&self) {
        unsafe {
            // stop() drops every scheduled buffer + halts playback.
            // Re-arm with play() so the next push schedules onto a
            // live player. Skip if engine isn't running yet — play()
            // before engine start is a no-op but log-noisy in some
            // macOS versions.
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

/// Run `AVAudioEngine.startAndReturnError` on the main thread via
/// `dispatch_sync_f`. Returns `Some(error_string)` on failure, `None`
/// on success. This MUST be called from a background thread — calling
/// from the main thread would deadlock (dispatch_sync to the queue you
/// are already on).
unsafe fn main_thread_start(engine: &AVAudioEngine) -> Option<String> {
    // dispatch_get_main_queue() is a static inline in the SDK headers;
    // the actual exported symbol is the queue object `_dispatch_main_q`.
    #[link(name = "System", kind = "dylib")]
    extern "C" {
        static _dispatch_main_q: std::ffi::c_void;
        fn dispatch_sync_f(
            queue: *const std::ffi::c_void,
            context: *mut std::ffi::c_void,
            work: unsafe extern "C" fn(*mut std::ffi::c_void),
        );
    }

    struct Ctx {
        engine: *const AVAudioEngine,
        error: Option<String>,
    }
    // SAFETY: we block until the dispatch completes, so the pointer
    // stays valid and the result is written before we read it.
    unsafe impl Send for Ctx {}

    unsafe extern "C" fn do_start(raw: *mut std::ffi::c_void) {
        log::info!("VPIO: do_start running on main thread");
        let ctx = &mut *(raw as *mut Ctx);
        let engine = &*ctx.engine;
        log::info!("VPIO: about to call engine.startAndReturnError()");
        match engine.startAndReturnError() {
            Ok(()) => log::info!("VPIO: startAndReturnError returned Ok"),
            Err(err) => {
                let msg = ns_error_str(&err);
                log::error!("VPIO: startAndReturnError returned Err: {msg}");
                ctx.error = Some(msg);
            }
        }
    }

    let mut ctx = Ctx {
        engine: engine as *const AVAudioEngine,
        error: None,
    };

    log::info!("VPIO: about to call dispatch_sync_f to main queue");
    dispatch_sync_f(
        &_dispatch_main_q as *const std::ffi::c_void,
        &mut ctx as *mut Ctx as *mut std::ffi::c_void,
        do_start,
    );
    log::info!("VPIO: dispatch_sync_f returned");

    ctx.error
}
