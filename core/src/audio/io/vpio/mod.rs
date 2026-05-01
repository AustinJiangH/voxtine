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
//! `voixful::audio::vpio`. Notable constraints mirrored here:
//!
//! * Tap callback runs on a CoreAudio real-time thread — copy samples
//!   to an mpsc::Sender via `try_send`, no inference calls, no locks.
//! * Enable VPIO on the input node BEFORE querying the format —
//!   enabling changes the natural format.
//! * VPIO ducks all other system audio while engaged. The
//!   implementation makes a best-effort attempt to disable VPIO on
//!   Drop to release the duck eagerly; if the underlying AU is in a
//!   state that rejects the toggle the duck still releases when the
//!   engine deallocates.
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
///
/// Used as a hard gate before calling `AVAudioEngine.startAndReturnError`:
/// without microphone permission that API hangs indefinitely on
/// macOS instead of returning a clean error. Crate-internal — UI
/// code shouldn't pre-flight this; the source surfaces a typed error
/// message at start time that the UI can route to a settings prompt.
#[cfg(all(target_os = "macos", feature = "vpio"))]
pub(crate) fn mic_permission() -> MicPermission {
    use objc2::runtime::AnyClass;
    use objc2_foundation::NSString;

    let status: i64 = unsafe {
        let Some(cls) = AnyClass::get(c"AVCaptureDevice") else {
            // AVFoundation not loaded (shouldn't happen on macOS, but
            // don't pretend authority we don't have).
            return MicPermission::Authorized;
        };
        // AVMediaTypeAudio = @"soun".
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
pub(crate) fn mic_permission() -> MicPermission {
    MicPermission::Authorized
}

/// Runtime opt-out check for the `VOIXTIN_DISABLE_VPIO` env var.
/// Returns true only for explicit affirmative values (`1`, `true`,
/// case-insensitive). Empty / unset / `0` / `false` all leave VPIO
/// enabled — so a stale empty entry in a `.env` file doesn't
/// silently disable hardware AEC.
#[cfg(all(target_os = "macos", feature = "vpio"))]
pub(crate) fn disabled_via_env() -> bool {
    match std::env::var("VOIXTIN_DISABLE_VPIO") {
        Ok(val) => {
            let v = val.trim().to_ascii_lowercase();
            matches!(v.as_str(), "1" | "true")
        }
        Err(_) => false,
    }
}
