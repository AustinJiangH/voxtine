//! Mel spectrogram for the Qwen3-TTS speaker encoder.
//!
//! The speaker encoder consumes a 128-band log-mel spectrogram of the
//! reference WAV at 24 kHz mono. Parameters (verified against the
//! upstream `audio_utils.mel_spectrogram_numpy` reference):
//!
//! ```text
//! n_fft   = 1024
//! n_mels  = 128
//! hop     = 256          (~10.7 ms at 24 kHz)
//! win     = 1024         (Hann)
//! fmin    = 0
//! fmax    = 12_000       (Nyquist for 24 kHz; covers the full band)
//! center  = True         (reflective pre-pad of n_fft/2 samples each side)
//! mel scale  = HTK       (NumPy reference uses HTK; Slaney is the librosa
//!                         default but the Qwen3-TTS paper + repo use HTK).
//! norm    = none         (no Slaney area-norm — raw triangular filters)
//! log     = natural log of (mel_spec + 1e-6)
//! ```
//!
//! Output shape: `(n_mels, n_frames)` row-major f32, exactly what
//! `speaker_encoder.onnx`'s `mel_spec` input wants. Frame count
//! depends on input length (`1 + samples / hop` after centering).

use rustfft::num_complex::{Complex, Complex32};
use rustfft::FftPlanner;

/// FFT window size — `audio_utils.mel_spectrogram_numpy` uses 1024.
pub const N_FFT: usize = 1024;

/// Hop length — 256 samples ≈ 10.7 ms @ 24 kHz.
pub const HOP_LENGTH: usize = 256;

/// Number of mel bands consumed by the speaker encoder.
pub const N_MELS: usize = 128;

/// Lower frequency cutoff for the mel filterbank.
pub const F_MIN: f32 = 0.0;

/// Upper frequency cutoff for the mel filterbank.
pub const F_MAX: f32 = 12_000.0;

/// Speaker-encoder sample rate.
pub const SAMPLE_RATE: u32 = 24_000;

/// HTK mel scale: `2595 * log10(1 + f / 700)`. The Qwen3-TTS reference
/// uses this (not Slaney). Match exactly.
fn hz_to_mel_htk(f: f32) -> f32 {
    2595.0 * (1.0 + f / 700.0).log10()
}

/// HTK mel-to-Hz inverse.
fn mel_to_hz_htk(m: f32) -> f32 {
    700.0 * (10.0_f32.powf(m / 2595.0) - 1.0)
}

/// Periodic Hann window (matches `numpy.hanning(N+1)[:-1]` and
/// `torch.hann_window(N, periodic=True)` — the convention librosa
/// uses).
pub fn hann_window() -> Vec<f32> {
    (0..N_FFT)
        .map(|n| 0.5 - 0.5 * (std::f32::consts::TAU * n as f32 / N_FFT as f32).cos())
        .collect()
}

/// Build the `(N_MELS, N_FFT/2 + 1)` mel filterbank for the speaker
/// encoder. Triangular bins, **HTK** mel scale, no normalisation
/// (raw triangle, peak = 1.0). Row-major.
///
/// This deliberately differs from the Slaney+area-norm filterbank
/// used by Whisper. The Qwen3-TTS speaker encoder was trained with
/// the simpler HTK no-norm triangle, and feeding Slaney+area-norm
/// here gives the model the wrong feature scale.
pub fn build_mel_filterbank() -> Vec<f32> {
    let n_bins = N_FFT / 2 + 1;
    let mut bank = vec![0.0f32; N_MELS * n_bins];

    let mel_min = hz_to_mel_htk(F_MIN);
    let mel_max = hz_to_mel_htk(F_MAX);
    // N_MELS + 2 mel points define N_MELS triangles.
    let mel_points: Vec<f32> = (0..(N_MELS + 2))
        .map(|i| mel_min + (mel_max - mel_min) * i as f32 / (N_MELS + 1) as f32)
        .collect();
    let hz_points: Vec<f32> = mel_points.iter().map(|&m| mel_to_hz_htk(m)).collect();
    // Map Hz to FFT bin index: f / (sr / n_fft).
    let bin_step = SAMPLE_RATE as f32 / N_FFT as f32;
    let bin_points: Vec<f32> = hz_points.iter().map(|&hz| hz / bin_step).collect();

    for m in 0..N_MELS {
        let left = bin_points[m];
        let center = bin_points[m + 1];
        let right = bin_points[m + 2];
        for k in 0..n_bins {
            let f = k as f32;
            let v = if f < left || f > right {
                0.0
            } else if f <= center {
                (f - left) / (center - left).max(1e-10)
            } else {
                (right - f) / (right - center).max(1e-10)
            };
            bank[m * n_bins + k] = v;
        }
    }
    bank
}

/// Compute the log-mel spectrogram of `audio` (mono f32 @ 24 kHz).
///
/// Returns a row-major `(N_MELS, n_frames)` buffer where `n_frames =
/// 1 + audio.len() / HOP_LENGTH` (centered STFT semantics).
///
/// Centering: reflect-pads the input by `N_FFT / 2` on each side so
/// frame `t` is centred on sample `t * HOP_LENGTH`. Matches the
/// reference's `librosa.stft(..., center=True)` default.
pub fn log_mel_spectrogram(audio: &[f32]) -> (Vec<f32>, usize) {
    let filterbank = build_mel_filterbank();
    let window = hann_window();
    log_mel_spectrogram_with(audio, &filterbank, &window)
}

/// Variant that takes a pre-built filterbank + window. Useful when
/// the caller wants to amortise the filterbank/window construction
/// across many calls (we only build once per engine, so the public
/// helper above is the convenient path).
pub fn log_mel_spectrogram_with(
    audio: &[f32],
    filterbank: &[f32],
    window: &[f32],
) -> (Vec<f32>, usize) {
    debug_assert_eq!(window.len(), N_FFT);
    let n_bins = N_FFT / 2 + 1;
    debug_assert_eq!(filterbank.len(), N_MELS * n_bins);

    if audio.is_empty() {
        return (Vec::new(), 0);
    }

    // Reflect-pad N_FFT/2 each side. NumPy reflection excludes the
    // endpoint sample (input [a, b, c, d], left pad of length 2 = [c, b]).
    let half = N_FFT / 2;
    let mut padded: Vec<f32> = Vec::with_capacity(audio.len() + N_FFT);
    let len = audio.len();
    let l_reflect = half.min(len.saturating_sub(1));
    for i in 1..=l_reflect {
        padded.push(audio[i.min(len - 1)]);
    }
    // If audio is shorter than `half`, repeat the last available
    // sample as a fallback. Real reference clips are several seconds
    // so this branch is purely defensive.
    while padded.len() < half {
        padded.push(audio[0]);
    }
    padded.extend_from_slice(audio);
    let r_reflect = half.min(len.saturating_sub(1));
    for i in 1..=r_reflect {
        let idx = len.saturating_sub(1 + i);
        padded.push(audio[idx]);
    }
    while padded.len() < len + N_FFT {
        padded.push(audio[len - 1]);
    }

    let n_frames = 1 + len / HOP_LENGTH;
    let mut mel_spec = vec![0.0f32; N_MELS * n_frames];

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let mut scratch = vec![Complex::<f32>::new(0.0, 0.0); fft.get_inplace_scratch_len()];
    let mut frame = vec![Complex::<f32>::new(0.0, 0.0); N_FFT];
    let mut power = vec![0.0f32; n_bins];

    for t in 0..n_frames {
        let start = t * HOP_LENGTH;
        for (i, slot) in frame.iter_mut().enumerate().take(N_FFT) {
            let idx = start + i;
            let x = if idx < padded.len() { padded[idx] } else { 0.0 };
            *slot = Complex32::new(x * window[i], 0.0);
        }
        fft.process_with_scratch(&mut frame, &mut scratch);

        for k in 0..n_bins {
            let re = frame[k].re;
            let im = frame[k].im;
            power[k] = re * re + im * im;
        }
        // mel = filterbank @ power. Row-major (m * n_bins + k).
        for m in 0..N_MELS {
            let mut acc = 0.0f32;
            let row = m * n_bins;
            for k in 0..n_bins {
                acc += filterbank[row + k] * power[k];
            }
            // Natural-log compression matches the NumPy reference.
            mel_spec[m * n_frames + t] = (acc + 1e-6).ln();
        }
    }

    (mel_spec, n_frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hann_window_periodicity() {
        let w = hann_window();
        assert_eq!(w.len(), N_FFT);
        // Periodic Hann: w[0] should be 0; w[N/2] should be 1.
        assert!(w[0].abs() < 1e-6);
        assert!((w[N_FFT / 2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn mel_filterbank_shape_and_nonzero() {
        let bank = build_mel_filterbank();
        let n_bins = N_FFT / 2 + 1;
        assert_eq!(bank.len(), N_MELS * n_bins);
        // Each row has at least one non-zero entry.
        for m in 0..N_MELS {
            let row = &bank[m * n_bins..(m + 1) * n_bins];
            assert!(
                row.iter().any(|&v| v > 0.0),
                "mel row {m} is all zeros"
            );
        }
    }

    #[test]
    fn mel_filterbank_rows_are_triangular() {
        let bank = build_mel_filterbank();
        let n_bins = N_FFT / 2 + 1;
        for m in 0..N_MELS {
            let row = &bank[m * n_bins..(m + 1) * n_bins];
            // Find the peak — should be a single contiguous max region
            // and the values either side should be non-increasing.
            let peak = row
                .iter()
                .copied()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                .unwrap()
                .0;
            // Monotonically non-decreasing up to peak.
            for k in 1..=peak {
                assert!(
                    row[k] >= row[k - 1] - 1e-6,
                    "row {m} not monotonic up at k={k}: {} > {}",
                    row[k - 1],
                    row[k],
                );
            }
            for k in peak + 1..row.len() {
                assert!(
                    row[k] <= row[k - 1] + 1e-6,
                    "row {m} not monotonic down at k={k}",
                );
            }
        }
    }

    #[test]
    fn log_mel_returns_expected_frame_count() {
        // 1 s of silence -> 24 000 samples -> 1 + 24 000 / 256 = 94 frames.
        let audio = vec![0.0f32; 24_000];
        let (spec, n_frames) = log_mel_spectrogram(&audio);
        assert_eq!(n_frames, 94);
        assert_eq!(spec.len(), N_MELS * n_frames);
    }

    #[test]
    fn log_mel_handles_empty_audio() {
        let (spec, n_frames) = log_mel_spectrogram(&[]);
        assert_eq!(n_frames, 0);
        assert!(spec.is_empty());
    }

    #[test]
    fn log_mel_of_silence_is_finite_floor() {
        let audio = vec![0.0f32; 8000];
        let (spec, _) = log_mel_spectrogram(&audio);
        // ln(1e-6) ≈ -13.81.
        for &v in &spec {
            assert!(v.is_finite(), "non-finite in silence mel: {v}");
            assert!(v < -10.0, "silence mel above -10: {v}");
        }
    }

    #[test]
    fn log_mel_of_pure_tone_has_a_peak_band() {
        // 1 kHz pure tone. The peak mel band should be reasonably
        // close to where 1 kHz lands on the HTK mel axis.
        let n = 24_000;
        let mut audio = Vec::with_capacity(n);
        for i in 0..n {
            audio.push((std::f32::consts::TAU * 1000.0 * i as f32 / SAMPLE_RATE as f32).sin());
        }
        let (spec, n_frames) = log_mel_spectrogram(&audio);
        // Find the peak band averaged across a middle frame.
        let mid = n_frames / 2;
        let mut best = (0usize, f32::NEG_INFINITY);
        for m in 0..N_MELS {
            let v = spec[m * n_frames + mid];
            if v > best.1 {
                best = (m, v);
            }
        }
        // 1 kHz on HTK mel = 2595*log10(1+1000/700) ≈ 999. Mel range
        // 0..F_MAX hz on HTK ≈ 0..3486 mels, so the peak should be
        // at roughly band 999/3486 * 128 ≈ 36, give or take a few.
        assert!(
            (10..=70).contains(&best.0),
            "1 kHz peak landed in band {} (expected ~36)",
            best.0,
        );
    }
}
