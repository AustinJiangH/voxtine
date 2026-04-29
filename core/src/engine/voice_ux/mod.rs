//! Engine-level voice-UX wrappers.
//!
//! Thin engine-side layer over `crate::audio::voice_ux`. The audio-
//! level module owns the data shapes (`GreetingConfig`, `FillerConfig`,
//! `ThinkingSoundConfig`) and the heavy helpers (TTS pre-rendering,
//! WAV decoding, etc.). Modules in here translate those into the
//! engine's runtime-facing shapes — e.g. the
//! `Vec<(String, Arc<[AudioFrame]>)>` greeting cache that the shared
//! `RunningEngineCore::greeting_audio` expects.
//!
//! Lives in `engine/` rather than `audio/` because the contracts here
//! are with the engine builders (Direct + Agent), not the audio
//! subsystem. Both engines call into this module at `run()` time so
//! the prerender / wiring code stays in one place — Phase C of the
//! engine unification refactor.

pub(crate) mod filler;
pub(crate) mod greeting;
pub(crate) mod thinking_sound;
