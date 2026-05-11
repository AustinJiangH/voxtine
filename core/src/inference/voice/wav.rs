//! WAV reading for voice references. Wraps `hound` with a uniform
//! "give me mono f32 in `[-1, 1]`" API.
//!
//! Supports the four sample formats `hound` exposes:
//! * 16-bit signed PCM (the most common)
//! * 24-bit signed PCM (common for studio voice samples)
//! * 32-bit signed PCM (rare but valid)
//! * 32-bit IEEE float PCM (already in our target form)
//!
//! Stereo is downmixed to mono via `(L + R) / 2`. Higher channel
//! counts are rejected — voice references are expected to be 1- or
//! 2-channel; if a 5.1 reference shows up it's a sign the user
//! supplied the wrong file.

use anyhow::{Context, Result};
use std::path::Path;

/// Read a WAV file and return `(samples, sample_rate)` as mono f32.
pub fn read_mono_f32(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path)
        .with_context(|| format!("VoiceReference: failed to open WAV {path:?}"))?;
    let spec = reader.spec();

    if spec.channels == 0 {
        anyhow::bail!("VoiceReference: WAV {path:?} declares zero channels");
    }
    if spec.channels > 2 {
        anyhow::bail!(
            "VoiceReference: WAV {path:?} has {} channels; only mono and stereo are supported",
            spec.channels
        );
    }

    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => {
            let scale = match spec.bits_per_sample {
                16 => i16::MAX as f32,
                24 | 32 => i32::MAX as f32,
                bits => anyhow::bail!(
                    "VoiceReference: WAV {path:?} uses {bits}-bit int PCM; \
                     only 16/24/32-bit int are supported"
                ),
            };
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<std::result::Result<Vec<_>, _>>()
                .with_context(|| {
                    format!("VoiceReference: failed to decode int PCM from {path:?}")
                })?
        }
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .with_context(|| format!("VoiceReference: failed to decode float PCM from {path:?}"))?,
    };

    let samples = if spec.channels == 1 {
        interleaved
    } else {
        // Stereo → mono via (L + R) / 2.
        interleaved
            .chunks_exact(2)
            .map(|c| (c[0] + c[1]) * 0.5)
            .collect()
    };

    Ok((samples, spec.sample_rate))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hound::{SampleFormat, WavSpec, WavWriter};
    use std::io::Cursor;

    /// Build an in-memory WAV with the requested spec + write a tiny
    /// signal, then write it to a tempfile and read it back. Avoids
    /// shipping a binary fixture for the WAV-format tests.
    fn round_trip_int16_mono() -> tempfile::NamedTempFile {
        let spec = WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let f = tempfile::Builder::new().suffix(".wav").tempfile().unwrap();
        let mut w = WavWriter::create(f.path(), spec).unwrap();
        for s in [0i16, 100, -100, 32_000, -32_000, 0] {
            w.write_sample(s).unwrap();
        }
        w.finalize().unwrap();
        f
    }

    #[test]
    fn reads_int16_mono() {
        let f = round_trip_int16_mono();
        let (samples, sr) = read_mono_f32(f.path()).unwrap();
        assert_eq!(sr, 16_000);
        assert_eq!(samples.len(), 6);
        assert!((samples[0] - 0.0).abs() < 1e-6);
        assert!((samples[3] - (32_000.0 / i16::MAX as f32)).abs() < 1e-3);
    }

    #[test]
    fn reads_stereo_int16_downmixes_to_mono() {
        let spec = WavSpec {
            channels: 2,
            sample_rate: 24_000,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let f = tempfile::Builder::new().suffix(".wav").tempfile().unwrap();
        let mut w = WavWriter::create(f.path(), spec).unwrap();
        // Interleaved L=100, R=-100 (downmix → 0); L=200, R=200 (→ 200)
        for (l, r) in [(100i16, -100i16), (200, 200)] {
            w.write_sample(l).unwrap();
            w.write_sample(r).unwrap();
        }
        w.finalize().unwrap();
        let (samples, sr) = read_mono_f32(f.path()).unwrap();
        assert_eq!(sr, 24_000);
        assert_eq!(samples.len(), 2);
        assert!(samples[0].abs() < 1e-3);
        assert!((samples[1] - 200.0 / i16::MAX as f32).abs() < 1e-3);
    }

    #[test]
    fn reads_float32_mono() {
        let spec = WavSpec {
            channels: 1,
            sample_rate: 24_000,
            bits_per_sample: 32,
            sample_format: SampleFormat::Float,
        };
        let f = tempfile::Builder::new().suffix(".wav").tempfile().unwrap();
        let mut w = WavWriter::create(f.path(), spec).unwrap();
        for s in [0.0f32, 0.5, -0.5, 1.0, -1.0] {
            w.write_sample(s).unwrap();
        }
        w.finalize().unwrap();
        let (samples, sr) = read_mono_f32(f.path()).unwrap();
        assert_eq!(sr, 24_000);
        assert_eq!(samples, vec![0.0, 0.5, -0.5, 1.0, -1.0]);
    }

    #[test]
    fn missing_file_returns_error() {
        let res = read_mono_f32(Path::new("does-not-exist.wav"));
        assert!(res.is_err());
        let err = format!("{:#}", res.unwrap_err());
        assert!(err.contains("VoiceReference"));
        assert!(err.contains("does-not-exist.wav"));
    }

    /// Buffer reader path — used to round-trip without a tempfile when
    /// we want to assert the cursor write completes (sanity that
    /// hound's in-memory write surface works for our test helpers).
    #[test]
    fn cursor_round_trip_compiles() {
        let spec = WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut buf = Cursor::new(Vec::<u8>::new());
        let mut w = WavWriter::new(&mut buf, spec).unwrap();
        w.write_sample(42i16).unwrap();
        w.finalize().unwrap();
        assert!(!buf.into_inner().is_empty());
    }
}
