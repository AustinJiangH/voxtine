//! Piper-on-ONNX TTS backend (skeleton).
//!
//! Full implementation lands in the next commit. This file exists now
//! so the `tts-piper` Cargo feature resolves to a real module and
//! downstream crates can start gating their wiring on the feature name.

#![cfg(feature = "tts-piper")]

use std::path::PathBuf;

/// User-facing configuration for a Piper voice. Defaults match
/// upstream Piper (`length_scale=1.0`, `noise_scale=0.667`,
/// `noise_w=0.8`).
#[derive(Debug, Clone)]
pub struct PiperConfig {
    pub model_path: PathBuf,
    pub speaker_id: Option<i64>,
    pub length_scale: f32,
    pub noise_scale: f32,
    pub noise_w: f32,
}

impl Default for PiperConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            speaker_id: None,
            length_scale: 1.0,
            noise_scale: 0.667,
            noise_w: 0.8,
        }
    }
}
