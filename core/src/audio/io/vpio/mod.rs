//! Voice Processing I/O (VPIO) — macOS hardware AEC backend.
//!
//! **Status:** placeholder. Not yet implemented.
//!
//! Will implement [`AudioSource`](super::AudioSource) +
//! [`AudioSink`](super::AudioSink) on top of `AVAudioEngine` with
//! the input node's `setVoiceProcessingEnabled_` flag set. That
//! engages the same Voice Processing I/O Audio Unit FaceTime, Siri,
//! and Zoom use, delivering hardware AEC + noise suppression + AGC.
//! The bot's output audio is automatically taken as the far-end
//! reference for cancellation, so real barge-in works without
//! headphones and without any software DSP on our side.
//!
//! Reference implementation: the sibling Python project's
//! `voixful::audio::vpio` (see `src/voixful/audio/vpio.py`). Notable
//! constraints to mirror when porting:
//!
//! * Tap callback runs on a CoreAudio real-time thread — only copy
//!   samples into a queue; no inference calls.
//! * Enable VPIO on the input node BEFORE querying the format —
//!   enabling changes the format.
//! * Skip the start/stop cycle to apply the config change, then
//!   install the tap, then restart.
//! * VPIO ducks all other system audio while engaged. Disable
//!   explicitly on shutdown to release the duck.
//! * Adaptive filter takes ~1–3 s to converge; gate barge-in
//!   detection during this warmup.
//!
//! Architectural note: when implemented, voixtin will pick this
//! backend automatically on macOS, falling back to cpal on Windows /
//! Linux. The selection happens in the engine builder; both
//! backends satisfy the same `AudioSource` + `AudioSink` traits, so
//! no engine code needs to know which is in use.
