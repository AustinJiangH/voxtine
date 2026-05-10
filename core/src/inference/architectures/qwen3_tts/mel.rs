//! Mel spectrogram for the Qwen3-TTS speaker encoder.
//!
//! Direct port of the upstream
//! `pltobing/Qwen3-TTS-Streaming-ONNX/src/utils/audio_utils.py::mel_spectrogram_numpy`
//! pipeline. Parameters chosen to match exactly — the speaker
//! encoder was trained on these mel features and any divergence
//! puts the produced speaker embedding in the wrong feature space,
//! which downstream renders as the talker emitting wrong codec
//! tokens and the codec decoder producing audible static.
//!
//! ```text
//! n_fft       = 1024
//! n_mels      = 128
//! hop_size    = 256          (~10.7 ms at 24 kHz)
//! win_size    = 1024         (Hann, periodic)
//! fmin        = 0
//! fmax        = 12_000       (Nyquist for 24 kHz; covers the full band)
//! center      = False        (caller pre-pads with (n_fft - hop_size)/2 = 384
//!                             reflective samples on each side)
//! mel scale   = SLANEY       (NOT HTK — librosa-style Slaney mel formula
//!                             with f_sp = 200/3 and log break at 1 kHz)
//! filter norm = SLANEY       (area-norm: 2 / (hz[i+2] - hz[i]) per band)
//! spectrum    = MAGNITUDE    (sqrt(re² + im² + 1e-9), NOT power)
//! log clip    = 1e-5         (upstream's `clip_val` default, applied as
//!                             a min-clamp before the natural log)
//! ```
//!
//! Output shape: `(n_mels, n_frames)` row-major f32, exactly what
//! `speaker_encoder.onnx`'s `mel_spec` input wants. Frame count
//! follows upstream: `n_frames = 1 + (audio.len() + 2·pad - n_fft) / hop`
//! where `pad = (n_fft - hop_size) / 2`.
//!
//! Earlier versions of this file used HTK + raw-triangle filters +
//! power spectrum + a larger reflective pad. Each of those was
//! independently wrong relative to the upstream; together they
//! produced the "bad-radio static" noise the user reported.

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

/// Reflective padding applied to the input waveform before STFT.
/// Matches upstream `mel_spectrogram_numpy(center=False)` behaviour:
/// `pad = (n_fft - hop_size) / 2 = 384`. NOT `n_fft/2`.
const STFT_PAD: usize = (N_FFT - HOP_LENGTH) / 2;

/// Floor applied to mel energies before the log. Matches upstream's
/// `clip_val = 1e-5` default. Implemented as a min-clamp on the
/// energy (not an additive epsilon).
const LOG_CLIP_VAL: f32 = 1e-5;

// ---------------------------------------------------------------------
// Slaney mel scale — direct port of upstream `hz_to_mel` / `mel_to_hz`
// (which are themselves bit-faithful to librosa's Slaney variant).
//
// Two-piece formula:
//   • below 1000 Hz: linear in mel  (f_sp = 200/3 Hz per mel)
//   • at/above 1000 Hz: logarithmic (logstep = ln(6.4)/27 mels per
//                                    e-fold of frequency above 1 kHz)
// ---------------------------------------------------------------------

const SLANEY_F_SP: f32 = 200.0 / 3.0;
const SLANEY_MIN_LOG_HZ: f32 = 1000.0;
/// `min_log_mel = (1000 - 0) / (200/3) = 15`
const SLANEY_MIN_LOG_MEL: f32 = SLANEY_MIN_LOG_HZ / SLANEY_F_SP;
/// `logstep = ln(6.4) / 27`. Pre-computed at compile time using a
/// const-evaluable approximation: ln(6.4) ≈ 1.85629799…  (verified
/// against `f32::ln(6.4)` to within `1e-7`).
const SLANEY_LOGSTEP_NUM: f32 = 1.856_298_0;
const SLANEY_LOGSTEP: f32 = SLANEY_LOGSTEP_NUM / 27.0;

fn hz_to_mel_slaney(f: f32) -> f32 {
    if f >= SLANEY_MIN_LOG_HZ {
        SLANEY_MIN_LOG_MEL + (f / SLANEY_MIN_LOG_HZ).ln() / SLANEY_LOGSTEP
    } else {
        f / SLANEY_F_SP
    }
}

fn mel_to_hz_slaney(m: f32) -> f32 {
    if m >= SLANEY_MIN_LOG_MEL {
        SLANEY_MIN_LOG_HZ * (SLANEY_LOGSTEP * (m - SLANEY_MIN_LOG_MEL)).exp()
    } else {
        SLANEY_F_SP * m
    }
}

/// Periodic Hann window matching `torch.hann_window(N, periodic=True)`
/// — the convention librosa / torchaudio use.
pub fn hann_window() -> Vec<f32> {
    (0..N_FFT)
        .map(|n| 0.5 - 0.5 * (std::f32::consts::TAU * n as f32 / N_FFT as f32).cos())
        .collect()
}

/// Build the `(N_MELS, N_FFT/2 + 1)` Slaney-scaled, area-normalised
/// mel filterbank. Each row's two-side area is `2 / (hz[i+2] - hz[i])`,
/// matching upstream's `librosa_style_mel_filterbank` exactly. Row-major.
pub fn build_mel_filterbank() -> Vec<f32> {
    let n_bins = N_FFT / 2 + 1;
    let mut bank = vec![0.0f32; N_MELS * n_bins];

    // FFT bin centres in Hz, per upstream `np.linspace(0, sr/2, n_freqs)`.
    let fft_freqs: Vec<f32> = (0..n_bins)
        .map(|k| (SAMPLE_RATE as f32 / 2.0) * k as f32 / (n_bins - 1) as f32)
        .collect();

    let m_min = hz_to_mel_slaney(F_MIN);
    let m_max = hz_to_mel_slaney(F_MAX);
    // N_MELS + 2 mel points define N_MELS triangles.
    let mel_points: Vec<f32> = (0..(N_MELS + 2))
        .map(|i| m_min + (m_max - m_min) * i as f32 / (N_MELS + 1) as f32)
        .collect();
    let hz_points: Vec<f32> = mel_points.iter().map(|&m| mel_to_hz_slaney(m)).collect();

    for m in 0..N_MELS {
        let left = hz_points[m];
        let center = hz_points[m + 1];
        let right = hz_points[m + 2];
        // Slaney area-norm: 2 / (right - left).
        let enorm = 2.0 / ((right - left).max(1e-10));
        for k in 0..n_bins {
            let f = fft_freqs[k];
            // Upstream uses Hz directly (not bin index) for slopes —
            // they call `(fft_freqs - left) / (center - left + 1e-10)`
            // and `(right - fft_freqs) / (right - center + 1e-10)`,
            // then `np.maximum(0, np.minimum(left_slope, right_slope))`.
            let left_slope = (f - left) / ((center - left).max(1e-10));
            let right_slope = (right - f) / ((right - center).max(1e-10));
            let v = left_slope.min(right_slope).max(0.0);
            bank[m * n_bins + k] = v * enorm;
        }
    }
    bank
}

/// Compute the log-mel spectrogram of `audio` (mono f32 @ 24 kHz).
///
/// Returns a row-major `(N_MELS, n_frames)` buffer. Frame count
/// matches upstream:
/// `n_frames = 1 + (audio.len() + 2·STFT_PAD - N_FFT) / HOP_LENGTH`.
///
/// Padding: reflect-pads the input by `STFT_PAD = (N_FFT - HOP_LENGTH)/2`
/// = 384 samples on each side (NOT `N_FFT/2 = 512`). The frame count
/// formula and the resulting alignment of frame `t` to audio sample
/// `t · HOP_LENGTH` then match the speaker-encoder's training-time
/// expectations exactly.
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

    // Reflect-pad STFT_PAD samples on each side. NumPy reflection
    // excludes the endpoint sample (input [a, b, c, d], left pad of
    // length 2 = [c, b]).
    let pad = STFT_PAD;
    let len = audio.len();
    let mut padded: Vec<f32> = Vec::with_capacity(len + 2 * pad);
    let l_reflect = pad.min(len.saturating_sub(1));
    for i in 1..=l_reflect {
        padded.push(audio[i.min(len - 1)]);
    }
    while padded.len() < pad {
        padded.push(audio[0]);
    }
    padded.extend_from_slice(audio);
    let r_reflect = pad.min(len.saturating_sub(1));
    for i in 1..=r_reflect {
        let idx = len.saturating_sub(1 + i);
        padded.push(audio[idx]);
    }
    while padded.len() < len + 2 * pad {
        padded.push(audio[len - 1]);
    }

    // n_frames = 1 + (padded_len - N_FFT) / HOP_LENGTH
    //          = 1 + (len + 2·pad - N_FFT) / HOP_LENGTH
    //          = 1 + (len - HOP_LENGTH) / HOP_LENGTH    (since 2·pad = N_FFT - HOP_LENGTH)
    if padded.len() < N_FFT {
        return (Vec::new(), 0);
    }
    let n_frames = 1 + (padded.len() - N_FFT) / HOP_LENGTH;
    let mut mel_spec = vec![0.0f32; N_MELS * n_frames];

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let mut scratch = vec![Complex::<f32>::new(0.0, 0.0); fft.get_inplace_scratch_len()];
    let mut frame = vec![Complex::<f32>::new(0.0, 0.0); N_FFT];
    let mut mag = vec![0.0f32; n_bins];

    for t in 0..n_frames {
        let start = t * HOP_LENGTH;
        for (i, slot) in frame.iter_mut().enumerate().take(N_FFT) {
            let idx = start + i;
            let x = if idx < padded.len() { padded[idx] } else { 0.0 };
            *slot = Complex32::new(x * window[i], 0.0);
        }
        fft.process_with_scratch(&mut frame, &mut scratch);

        // Magnitude = sqrt(re² + im² + 1e-9). Upstream uses 1e-9 inside
        // the sqrt as a numerical floor, NOT power-of-spectrum.
        for k in 0..n_bins {
            let re = frame[k].re;
            let im = frame[k].im;
            mag[k] = (re * re + im * im + 1e-9).sqrt();
        }
        // mel = filterbank @ mag. Row-major (m * n_bins + k). Then
        // log applied with a min-clamp at LOG_CLIP_VAL (1e-5),
        // matching upstream's `np.log(np.clip(..., a_min=clip_val))`.
        for m in 0..N_MELS {
            let mut acc = 0.0f32;
            let row = m * n_bins;
            for k in 0..n_bins {
                acc += filterbank[row + k] * mag[k];
            }
            mel_spec[m * n_frames + t] = acc.max(LOG_CLIP_VAL).ln();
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

    /// The Slaney scale is two-piece: linear below 1 kHz, log
    /// above. Pin a few canonical values against librosa so a
    /// future "let's switch back to HTK" regression gets caught
    /// at compile time.
    #[test]
    fn hz_to_mel_slaney_matches_librosa_canonical_values() {
        // Below the log break: linear with f_sp = 200/3.
        //   hz_to_mel(200) = 200 / (200/3) = 3.0
        assert!((hz_to_mel_slaney(200.0) - 3.0).abs() < 1e-4);
        //   hz_to_mel(700) = 700 / (200/3) = 10.5
        assert!((hz_to_mel_slaney(700.0) - 10.5).abs() < 1e-4);
        //   hz_to_mel(1000) = 15.0 exactly (the break point).
        assert!((hz_to_mel_slaney(1000.0) - 15.0).abs() < 1e-4);
        // Above the log break: log scale.
        //   hz_to_mel(2000) = 15 + ln(2) / (ln(6.4)/27)
        //                   ≈ 15 + 10.084  ≈ 25.084
        let expected_2000 = 15.0 + (2.0_f32).ln() / SLANEY_LOGSTEP;
        assert!((hz_to_mel_slaney(2000.0) - expected_2000).abs() < 1e-3);
    }

    /// Round-trip Slaney mel ↔ Hz to catch sign flips or formula
    /// transcription errors. ±1e-4 Hz tolerance is well below the
    /// FFT bin width (~23 Hz at 24 kHz / 1024-pt).
    #[test]
    fn slaney_mel_hz_roundtrip() {
        for hz in [100.0_f32, 500.0, 999.9, 1000.0, 1500.0, 6000.0, 12000.0] {
            let back = mel_to_hz_slaney(hz_to_mel_slaney(hz));
            assert!(
                (back - hz).abs() < 1e-3,
                "round-trip Hz={hz} -> Mel -> Hz={back} drifted",
            );
        }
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

    /// Slaney area-norm makes each filter integrate to ~1 over its
    /// support (the `2 / (right - left)` factor compensates for
    /// triangle width). Without this, low-frequency bands would have
    /// 100×+ larger output than high-frequency bands, putting the
    /// speaker embedding in a wildly wrong scale. Pin a sanity check
    /// that the row sums are bounded.
    #[test]
    fn mel_filterbank_rows_are_normalised() {
        let bank = build_mel_filterbank();
        let n_bins = N_FFT / 2 + 1;
        // Slaney filters peak at 2 / (right - left); since fft bin
        // spacing is ~23.4 Hz at 24 kHz, even narrow low-freq bands
        // span enough bins to keep peaks finite. Just verify no row's
        // sum exceeds a reasonable bound — without the area-norm, the
        // first ~10 rows blow up to >100.
        for m in 0..N_MELS {
            let row = &bank[m * n_bins..(m + 1) * n_bins];
            let sum: f32 = row.iter().sum();
            assert!(
                sum < 5.0,
                "row {m} sum {sum} too large — Slaney area-norm probably missing",
            );
            assert!(sum > 0.0, "row {m} sum is zero");
        }
    }

    #[test]
    fn mel_filterbank_rows_are_triangular() {
        let bank = build_mel_filterbank();
        let n_bins = N_FFT / 2 + 1;
        for m in 0..N_MELS {
            let row = &bank[m * n_bins..(m + 1) * n_bins];
            let peak = row
                .iter()
                .copied()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                .unwrap()
                .0;
            for k in 1..=peak {
                assert!(
                    row[k] >= row[k - 1] - 1e-6,
                    "row {m} not monotonic up at k={k}",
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

    /// Frame-count formula matches upstream's `_stft_magnitude` with
    /// the outer `mel_spectrogram_numpy(center=False)` pre-padding by
    /// `(n_fft - hop_size) / 2` on each side. For 1 s of audio at
    /// 24 kHz, padded length = 24000 + 768 = 24768, and
    /// `1 + (24768 - 1024) / 256 = 1 + 92.75 → 1 + 92 = 93` frames.
    #[test]
    fn log_mel_returns_expected_frame_count() {
        let audio = vec![0.0f32; 24_000];
        let (spec, n_frames) = log_mel_spectrogram(&audio);
        assert_eq!(n_frames, 93);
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
        // ln(LOG_CLIP_VAL) = ln(1e-5) ≈ -11.51.
        for &v in &spec {
            assert!(v.is_finite(), "non-finite in silence mel: {v}");
            assert!(
                (v - LOG_CLIP_VAL.ln()).abs() < 1e-3,
                "silence mel not at clip floor: {v} vs expected {}",
                LOG_CLIP_VAL.ln(),
            );
        }
    }

    #[test]
    fn log_mel_of_pure_tone_has_a_peak_band() {
        // 1 kHz pure tone. At the Slaney break point, 1 kHz lands at
        // mel = 15. The mel range 0..F_MAX(12 kHz) on Slaney spans
        // 15 + ln(12000/1000)/(ln(6.4)/27) = 15 + ~36.4 ≈ 51.4 mels.
        // Band 128 / 51.4 mels per band → 1 kHz ≈ band 128*15/51.4 ≈ 37.
        let n = 24_000;
        let mut audio = Vec::with_capacity(n);
        for i in 0..n {
            audio.push((std::f32::consts::TAU * 1000.0 * i as f32 / SAMPLE_RATE as f32).sin());
        }
        let (spec, n_frames) = log_mel_spectrogram(&audio);
        let mid = n_frames / 2;
        let mut best = (0usize, f32::NEG_INFINITY);
        for m in 0..N_MELS {
            let v = spec[m * n_frames + mid];
            if v > best.1 {
                best = (m, v);
            }
        }
        assert!(
            (10..=70).contains(&best.0),
            "1 kHz peak landed in band {} (expected ~37 on Slaney)",
            best.0,
        );
    }
}
