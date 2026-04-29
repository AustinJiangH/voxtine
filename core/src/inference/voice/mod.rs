//! Voice reference — `(reference_audio, transcript)` for cloning archs.
//!
//! Every voice-cloning TTS architecture (Chatterbox-Turbo,
//! Chatterbox-Multilingual, Qwen3-TTS, future XTTS / Bark, …) takes
//! a short PCM clip that conditions the model to produce a voice
//! resembling the speaker. **The transcript is required only by
//! Chatterbox-Turbo today** — its T3 LM cross-attends to reference
//! text + reference audio jointly. Chatterbox-Multilingual and
//! Qwen3-TTS condition on the audio-derived embedding alone and
//! ignore the transcript at synth time. Future architectures may
//! reintroduce a transcript dependency (XTTS-v2 does), so the field
//! stays on the type — `import` from a voicebox profile or
//! `add_voice_from_upload` from the UI populate it when known and
//! leave it empty otherwise.
//!
//! This module owns the **generic** loader. It does NOT touch any
//! architecture-specific encoding — turning the PCM into model-
//! specific tokens or speaker embeddings is the architecture's job
//! and lives next to that architecture's other code, since the
//! representation differs per backend (NeuCodec's 50 Hz single
//! codebook, Chatterbox's voice-encoder embedding, etc.).
//!
//! Audio normalisation (mono downmix, resample to a target rate,
//! sample-format coercion) lives here, since every cloning arch
//! wants the same "give me mono f32 in `[-1, 1]` at the rate I asked
//! for" contract.
//!
//! Gated behind the `voice-reference` Cargo feature, which any
//! `arch-*` cloning architecture pulls in transitively.

pub mod wav;

#[cfg(feature = "voicebox-import")]
pub mod voicebox;

use anyhow::Result;
use std::path::{Path, PathBuf};

/// One voice reference: PCM samples + the text spoken in them.
///
/// The PCM is always **mono f32 in `[-1, 1]`** at `sample_rate` Hz.
/// Resampling to a model-specific rate happens at the architecture
/// boundary (see [`VoiceReference::resampled`]), not here, so a
/// single `VoiceReference` can serve multiple architectures with
/// different rate requirements.
#[derive(Debug, Clone)]
pub struct VoiceReference {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub transcript: String,
    /// Original source path, kept for diagnostics + cache keying.
    /// `None` when the reference was constructed from in-memory PCM
    /// (e.g. from a Tauri-side recording widget).
    pub source: Option<PathBuf>,
}

impl VoiceReference {
    /// Construct from in-memory PCM. Caller is responsible for
    /// channel layout (must be mono) and sample range (must be
    /// `[-1, 1]`).
    pub fn from_pcm(samples: Vec<f32>, sample_rate: u32, transcript: impl Into<String>) -> Self {
        Self {
            samples,
            sample_rate,
            transcript: transcript.into(),
            source: None,
        }
    }

    /// Load from a WAV file on disk + an in-memory transcript. The
    /// WAV is normalised to mono f32; stereo is downmixed (L+R)/2;
    /// 16-bit / 24-bit / 32-bit-int / 32-bit-float WAVs are all
    /// accepted. Sample rate is preserved as-is — call
    /// [`Self::resampled`] if the architecture needs a specific rate.
    pub fn load_wav(audio_path: impl AsRef<Path>, transcript: impl Into<String>) -> Result<Self> {
        let path = audio_path.as_ref();
        let (samples, sample_rate) = wav::read_mono_f32(path)?;
        Ok(Self {
            samples,
            sample_rate,
            transcript: transcript.into(),
            source: Some(path.to_path_buf()),
        })
    }

    /// Load from a WAV file on disk + a transcript text file. The
    /// transcript file must be UTF-8; trailing whitespace + newlines
    /// are stripped. Convention many TTS reference packs follow:
    /// alongside `voice.wav`, ship `voice.txt`.
    pub fn load_wav_with_txt_sidecar(
        audio_path: impl AsRef<Path>,
        transcript_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let txt = std::fs::read_to_string(transcript_path.as_ref()).map_err(|e| {
            anyhow::anyhow!(
                "VoiceReference: failed to read transcript {:?}: {e}",
                transcript_path.as_ref()
            )
        })?;
        Self::load_wav(audio_path, txt.trim())
    }

    /// Return a copy of this reference with the audio resampled to
    /// `target_rate`. Allocates; cheap for short clips (~3-15 s is
    /// the typical reference length) but caller should cache the
    /// result if the same architecture re-uses the reference.
    pub fn resampled(&self, target_rate: u32) -> Self {
        if self.sample_rate == target_rate {
            return self.clone();
        }
        let resampled = resample_linear(&self.samples, self.sample_rate, target_rate);
        Self {
            samples: resampled,
            sample_rate: target_rate,
            transcript: self.transcript.clone(),
            source: self.source.clone(),
        }
    }

    /// Length of the reference clip in seconds.
    pub fn duration_secs(&self) -> f32 {
        if self.sample_rate == 0 {
            return 0.0;
        }
        self.samples.len() as f32 / self.sample_rate as f32
    }
}

/// Linear resampling. Cheap and good-enough for short voice
/// references. Production audio resampling (the engine's
/// capture-to-VAD path) uses the higher-quality resampler in
/// `crate::audio::core::resampler`; voice references are loaded
/// once at startup so quality matters less than zero deps.
fn resample_linear(input: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if from_rate == to_rate || input.is_empty() {
        return input.to_vec();
    }
    let ratio = from_rate as f64 / to_rate as f64;
    let out_len = ((input.len() as f64) / ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let lo = src_pos.floor() as usize;
        let hi = (lo + 1).min(input.len() - 1);
        let frac = (src_pos - lo as f64) as f32;
        let s = input[lo] * (1.0 - frac) + input[hi] * frac;
        out.push(s);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_pcm_preserves_fields() {
        let samples = vec![0.1, 0.2, -0.3];
        let v = VoiceReference::from_pcm(samples.clone(), 16_000, "hello world");
        assert_eq!(v.samples, samples);
        assert_eq!(v.sample_rate, 16_000);
        assert_eq!(v.transcript, "hello world");
        assert!(v.source.is_none());
    }

    #[test]
    fn duration_in_seconds() {
        let v = VoiceReference::from_pcm(vec![0.0; 16_000], 16_000, "");
        assert!((v.duration_secs() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn resample_doubles_then_halves_round_trip_close_enough() {
        // 1 s of a 1 kHz tone @ 16 kHz, upsample to 32 kHz, back to
        // 16 kHz — should be close to original modulo edge effects.
        let n = 16_000;
        let original: Vec<f32> = (0..n)
            .map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 1000.0 / 16_000.0).sin())
            .collect();
        let v = VoiceReference::from_pcm(original.clone(), 16_000, "");
        let up = v.resampled(32_000);
        assert!(up.samples.len() > n);
        let back = up.resampled(16_000);
        assert!(back.samples.len() <= n + 2 && back.samples.len() >= n - 2);
    }

    #[test]
    fn resample_to_same_rate_is_clone() {
        let v = VoiceReference::from_pcm(vec![1.0, 2.0, 3.0], 24_000, "x");
        let r = v.resampled(24_000);
        assert_eq!(r.samples, v.samples);
    }
}
