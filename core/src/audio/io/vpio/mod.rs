//! Voice Processing I/O (VPIO) — macOS hardware AEC backend.
//!
//! Implements [`AudioSource`](super::AudioSource) +
//! [`AudioSink`](super::AudioSink) on top of `AVAudioEngine` with the
//! input node's `setVoiceProcessingEnabled_` flag set. That engages
//! the same Voice Processing I/O Audio Unit FaceTime, Siri, and Zoom
//! use, delivering hardware AEC + noise suppression + AGC. The bot's
//! output audio is automatically taken as the far-end reference for
//! cancellation, so real barge-in works without headphones and
//! without any software DSP on our side.
//!
//! Build gating: the implementation is compiled only on
//! `cfg(all(target_os = "macos", feature = "vpio"))`. Building this
//! feature on Windows / Linux compiles to a no-op (this module
//! re-exports nothing) so feature flags can be set globally without
//! per-target plumbing.
//!
//! Reference implementation: the sibling Python project's
//! `voixful::audio::vpio` (see `src/voixful/audio/vpio.py`). Notable
//! constraints mirrored here:
//!
//! * Tap callback runs on a CoreAudio real-time thread — copy samples
//!   to an mpsc::Sender via `try_send`, no inference calls, no locks.
//! * Enable VPIO on the input node BEFORE querying the format —
//!   enabling changes the natural format.
//! * VPIO ducks all other system audio while engaged. The
//!   implementation explicitly disables VPIO on Drop to release the
//!   duck.
//! * Adaptive filter takes ~1–3 s to converge; callers that gate
//!   barge-in on confidence may want to suppress the first second of
//!   detections.
//!
//! Architectural note: voixtin's engine builders expose
//! `vpio_defaults()` (mac-only) alongside `cpal_defaults()`. The
//! `auto_audio_io()` convenience picks VPIO automatically on macOS
//! when the `vpio` feature is on, falling back to cpal otherwise.

#[cfg(all(target_os = "macos", feature = "vpio"))]
mod imp;

#[cfg(all(target_os = "macos", feature = "vpio"))]
pub use imp::{VpioAudioIo, VpioAudioSource, VpioPlaybackHandle};

/// Microphone authorization status on macOS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MicPermission {
    /// User has not been asked yet. The system dialog will appear on
    /// the next API call that requires mic access.
    NotDetermined,
    /// Restricted by parental controls or MDM — cannot be changed.
    Restricted,
    /// User explicitly denied access.
    Denied,
    /// Mic access is granted.
    Authorized,
}

/// Returns the current microphone authorization status by querying
/// `AVCaptureDevice`. Returns `Authorized` on non-macOS platforms
/// (no-op — they don't gate mic access the same way).
#[cfg(all(target_os = "macos", feature = "vpio"))]
pub fn mic_permission() -> MicPermission {
    use objc2::runtime::AnyClass;
    use objc2_foundation::NSString;

    let status: i64 = unsafe {
        let Some(cls) = AnyClass::get(c"AVCaptureDevice") else {
            return MicPermission::Authorized;
        };
        // AVMediaTypeAudio = @"soun"
        let media_type = NSString::from_str("soun");
        objc2::msg_send![cls, authorizationStatusForMediaType: &*media_type]
    };

    match status {
        0 => MicPermission::NotDetermined,
        1 => MicPermission::Restricted,
        2 => MicPermission::Denied,
        _ => MicPermission::Authorized,
    }
}

#[cfg(not(all(target_os = "macos", feature = "vpio")))]
pub fn mic_permission() -> MicPermission {
    MicPermission::Authorized
}
