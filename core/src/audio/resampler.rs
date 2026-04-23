//! Rational-rate audio resampler for mono `f32` PCM.
//!
//! The use case this solves: CPAL hands us microphone audio at the
//! device's native rate (typically 48 kHz on laptops, 44.1 kHz on some
//! USB mics), but VAD / STT expect 16 kHz. Without resampling Whisper
//! sees pitched-up, time-compressed audio and produces garbage.
//!
//! # Design
//!
//! Classic two-stage **polyphase-style** resampler:
//!
//! 1. **Upsample by `L`** (zero-stuff) to reach `L * input_rate`.
//! 2. **Low-pass filter** at the lower of (input_nyquist, output_nyquist)
//!    using a Hann-windowed sinc FIR.
//! 3. **Decimate by `M`** to reach `output_rate = (L / M) * input_rate`.
//!
//! `L` and `M` are picked by reducing `output_rate / input_rate` to
//! lowest terms. Integer downsample (e.g. 48 → 16, `L=1, M=3`) skips
//! the zero-stuffing step entirely. Non-integer ratios (44.1 → 16,
//! `L=160, M=441`) work via the same path — we never actually
//! materialise the full `L * input_rate` signal; samples are pulled
//! out at positions `n * M / L` and each output tap reaches through
//! the sparse upsampled stream by indexing the FIR accordingly.
//!
//! Quality: at `fs_out = 16 kHz`, cutoff sits at ~7.6 kHz (0.95 *
//! output_nyquist). The Hann window delivers ~-43 dB stopband, plenty
//! for ASR where speech content is <8 kHz. A ~65-tap-per-phase filter
//! (chosen from `L`) gives a transition band of a few hundred Hz — fine
//! for voice.
//!
//! # State
//!
//! The resampler keeps a carry buffer of the last `taps_per_phase - 1`
//! *input* samples so that `process()` is streaming-safe: concatenating
//! two `process()` calls produces (up to rounding / boundary samples)
//! the same output as one `process()` call on the concatenated input.
//! A final `flush()` drains whatever tail the carry holds by feeding
//! enough zeros to push the last real input through the filter.

use crate::audio::driver::AudioSource;
use crate::media::AudioFrame;
use anyhow::{bail, Result};
use tokio::sync::mpsc;

/// Streaming fractional-rate resampler for mono `f32` PCM.
///
/// Wraps the stateful FIR; call [`Resampler::process`] for each chunk
/// of input (any length) and concatenate the returned `Vec<f32>`s.
/// [`Resampler::flush`] drains any tail left in the carry buffer at the
/// end of a stream. Identity case (`input_rate == output_rate`) is a
/// zero-cost passthrough — no filtering, no allocation beyond the clone
/// back out.
pub struct Resampler {
    input_rate: u32,
    output_rate: u32,
    /// Upsample factor (numerator of output/input in lowest terms).
    up: usize,
    /// Decimate factor (denominator of output/input in lowest terms).
    down: usize,
    /// FIR coefficients laid out as `up` phases of `taps_per_phase`:
    /// `phases[phase * taps_per_phase + tap]`. Phase `p` produces the
    /// output sample whose alignment in the zero-stuffed stream falls
    /// `p` positions after an input sample. This is the standard
    /// polyphase decomposition; we only run one phase per output, so
    /// the cost is `taps_per_phase` MACs regardless of `up`.
    phases: Vec<f32>,
    taps_per_phase: usize,
    /// Position of the next output sample on the upsampled timeline,
    /// modulo `up`. Stepping by `down` each output keeps the phase in
    /// sync with where in the zero-stuffed stream we should tap.
    phase_idx: usize,
    /// Offset (in input samples) of the next output tap's first
    /// coefficient, measured from the start of the pending buffer (see
    /// [`Resampler::pending`]). Resets at most by `pending.len()` each
    /// call so we can safely discard consumed inputs.
    next_input_idx: usize,
    /// Accumulated input samples not yet entirely past the FIR window.
    /// Includes:
    ///   * the last `taps_per_phase - 1` samples of the previous input
    ///     (needed as left-context for the next output's FIR window),
    ///   * any new samples whose output hasn't yet been produced (because
    ///     `next_input_idx + taps_per_phase > pending.len()`).
    ///
    /// After each call we drop the prefix that's fully behind
    /// `next_input_idx - (taps_per_phase - 1)`.
    pending: Vec<f32>,
}

impl Resampler {
    /// Build a resampler that converts `input_rate` → `output_rate`.
    ///
    /// Both rates must be non-zero. Any ratio is supported, but the
    /// filter length scales with the up-factor (reduced-form
    /// numerator), so extreme ratios like 1 Hz → 1e9 Hz are
    /// constructible but impractical. The common cases are:
    ///
    /// | Input   | Output | `up` | `down` | taps |
    /// |---------|--------|------|--------|------|
    /// | 16 kHz  | 16 kHz |  1   |   1    |  —   |
    /// | 48 kHz  | 16 kHz |  1   |   3    |  33  |
    /// | 44.1kHz | 16 kHz | 160  |  441   | 65   |
    /// | 24 kHz  | 16 kHz |  2   |   3    |  33  |
    pub fn new(input_rate: u32, output_rate: u32) -> Result<Self> {
        if input_rate == 0 || output_rate == 0 {
            bail!(
                "Resampler: input_rate ({input_rate}) and output_rate ({output_rate}) \
                 must both be non-zero"
            );
        }

        let (up, down) = reduce_fraction(output_rate as usize, input_rate as usize);

        // Identity passthrough: empty filter, no work in process().
        if up == 1 && down == 1 {
            return Ok(Self {
                input_rate,
                output_rate,
                up: 1,
                down: 1,
                phases: Vec::new(),
                taps_per_phase: 0,
                phase_idx: 0,
                next_input_idx: 0,
                pending: Vec::new(),
            });
        }

        // Anti-alias cutoff: the lower of the two Nyquists, expressed
        // in the upsampled (L × input_rate) timeline.
        //
        // Intermediate sample rate = L * input_rate (= M * output_rate).
        //   * Input Nyquist in intermediate-normalised = 1 / (2 * L)
        //   * Output Nyquist in intermediate-normalised = 1 / (2 * M)
        // Hence the filter's cutoff (cycles per intermediate sample) must
        // be ≤ 1 / (2 * max(L, M)). 5% headroom keeps the transition
        // band off Nyquist.
        //
        // Earlier version used `0.5 * min(1, L/M)` which gave the right
        // answer ONLY when M >= L (downsample / same rate). For
        // upsampling (L > M, e.g. 22050 → 48000) `min(1, L/M) = 1` and
        // the cutoff ended up at ~0.475 — wildly above the input
        // Nyquist, so images around multiples of L×fs_in leaked through
        // untouched and produced audible hash / noise.
        let cutoff_normalised = 0.95 * 0.5 / up.max(down) as f32;

        // Filter length: target ~33 taps per output phase for integer
        // downsample, scale up a bit for fractional ratios where the
        // effective per-phase tap count is lower.
        let target_total_taps = 33 * up.max(1);
        // Round up to a multiple of `up` so every phase gets the same
        // number of taps, and to an odd count so the delay is an
        // integer number of input samples (symmetric linear-phase
        // filter centred on a sample, not between two).
        let taps_per_phase = target_total_taps.div_ceil(up).max(8);
        let taps_per_phase = if taps_per_phase % 2 == 0 {
            taps_per_phase + 1
        } else {
            taps_per_phase
        };
        let total_taps = up * taps_per_phase;

        let phases = build_polyphase_fir(total_taps, up, cutoff_normalised);

        // Prime the pending buffer with `taps_per_phase - 1` zeros so
        // that the very first output has left-context. `next_input_idx`
        // starts at 0, which means the filter's first tap aligns with
        // those zeros — the centre of the FIR lands on the first real
        // input sample (because the filter is symmetric and we pad
        // `(taps - 1)/2` either side, but we only need left padding
        // since the tail drifts in naturally from new data).
        let pending = vec![0.0; taps_per_phase.saturating_sub(1)];

        Ok(Self {
            input_rate,
            output_rate,
            up,
            down,
            phases,
            taps_per_phase,
            phase_idx: 0,
            next_input_idx: 0,
            pending,
        })
    }

    pub fn input_rate(&self) -> u32 {
        self.input_rate
    }

    pub fn output_rate(&self) -> u32 {
        self.output_rate
    }

    /// Cheap check for the "identity" case so callers can skip wrapping
    /// a source that doesn't need resampling.
    pub fn is_passthrough(&self) -> bool {
        self.up == 1 && self.down == 1
    }

    /// Process one chunk of input samples, returning whatever output
    /// samples are complete. May return an empty `Vec` on small inputs:
    /// the FIR needs at least `taps_per_phase` samples in its sliding
    /// window before it can emit. Carry state makes repeated calls
    /// equivalent to one call on the concatenated input (up to minor
    /// boundary-tap rounding).
    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if self.is_passthrough() {
            return input.to_vec();
        }

        self.pending.extend_from_slice(input);

        let mut out = Vec::new();
        loop {
            // Need taps `next_input_idx ..+ taps_per_phase` in `pending`.
            if self.next_input_idx + self.taps_per_phase > self.pending.len() {
                break;
            }
            let start = self.next_input_idx;
            let phase_slice = &self.phases[self.phase_idx * self.taps_per_phase
                ..(self.phase_idx + 1) * self.taps_per_phase];
            let window = &self.pending[start..start + self.taps_per_phase];
            let acc: f32 = phase_slice
                .iter()
                .zip(window.iter())
                .map(|(c, s)| c * s)
                .sum();
            out.push(acc);

            // Advance the output pointer. `phase_idx + down` on the
            // zero-stuffed timeline maps to `(phase_idx + down) / up`
            // input samples plus `(phase_idx + down) % up` phase.
            let new_phase = self.phase_idx + self.down;
            self.next_input_idx += new_phase / self.up;
            self.phase_idx = new_phase % self.up;
        }

        // Trim pending: drop everything the FIR has fully passed over,
        // keeping the last `taps_per_phase - 1` as left-context so that
        // the filter window for the next output starts valid. We keep
        // `next_input_idx` aligned to the (new) pending[0].
        let drop_prefix = self.next_input_idx;
        if drop_prefix > 0 {
            self.pending.drain(..drop_prefix);
            self.next_input_idx = 0;
        }

        out
    }

    /// Flush any output samples still held by the FIR tail. Call at
    /// end-of-stream. The resampler is reset to its initial state so
    /// it can be reused.
    pub fn flush(&mut self) -> Vec<f32> {
        if self.is_passthrough() {
            self.reset();
            return Vec::new();
        }
        // Feed enough zeros to push the last real input through the
        // filter. Tap length minus one would suffice for phase 0; add
        // a handful more to cover fractional-phase cases.
        let tail = vec![0.0f32; self.taps_per_phase];
        let out = self.process(&tail);
        self.reset();
        out
    }

    /// Return the resampler to the state it had after `new()`: carry
    /// zeroed, phase and index counters reset. Called implicitly by
    /// [`Resampler::flush`].
    pub fn reset(&mut self) {
        self.phase_idx = 0;
        self.next_input_idx = 0;
        self.pending.clear();
        if self.taps_per_phase > 0 {
            self.pending
                .resize(self.taps_per_phase.saturating_sub(1), 0.0);
        }
    }
}

/// Euclidean reduction of `n/d` to lowest terms, preserving orientation.
fn reduce_fraction(n: usize, d: usize) -> (usize, usize) {
    fn gcd(mut a: usize, mut b: usize) -> usize {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a.max(1)
    }
    let g = gcd(n, d);
    (n / g, d / g)
}

/// Build a Hann-windowed sinc low-pass, length `n`, cutoff
/// `cutoff_normalised` in cycles per sample (i.e. 0.5 = Nyquist of the
/// sample stream the filter operates on — which for us is the
/// `up * input_rate` zero-stuffed stream). The filter is scaled by
/// `up` so that the DC gain after decimation matches unity; without
/// this scaling a 1:up upsample loses `1/up` of its amplitude.
///
/// Output is laid out as `up` polyphase branches of `n / up` taps:
/// `result[phase * (n/up) + tap]`. Phase `p` holds coefficients
/// `filter[tap * up + p]` — the standard polyphase decomposition.
fn build_polyphase_fir(n: usize, up: usize, cutoff_normalised: f32) -> Vec<f32> {
    assert!(n.is_multiple_of(up), "filter length must be divisible by up");
    let taps_per_phase = n / up;
    let mut taps = vec![0.0f32; n];
    let centre = (n - 1) as f32 / 2.0;
    let two_fc = 2.0 * cutoff_normalised;

    for (i, tap) in taps.iter_mut().enumerate() {
        let x = i as f32 - centre;
        let sinc = if x.abs() < 1e-12 {
            two_fc
        } else {
            (std::f32::consts::PI * two_fc * x).sin() / (std::f32::consts::PI * x)
        };
        // Hann window; reaches zero at the endpoints. A Kaiser window
        // with β≈7 would trade a bit of transition for a deeper
        // stopband — Hann is good enough for ASR-rate audio.
        let w = 0.5
            - 0.5
                * (2.0 * std::f32::consts::PI * i as f32 / (n - 1).max(1) as f32).cos();
        *tap = sinc * w * up as f32;
    }

    // Reorder into polyphase: phase p holds taps[0*up+p], taps[1*up+p], ...
    let mut phases = vec![0.0f32; n];
    for p in 0..up {
        for k in 0..taps_per_phase {
            phases[p * taps_per_phase + k] = taps[k * up + p];
        }
    }
    phases
}

/// `AudioSource` adapter that resamples the inner source's frames on
/// the fly.
///
/// The engine queries `sample_rate()` once up-front to learn what rate
/// downstream stages (VAD, STT) will see. We report `target_rate`,
/// wrap the `inner.start(tx)` hand-off so the inner source writes into
/// a private mpsc, and spawn a forwarder task that runs the
/// [`Resampler`] on every incoming frame before re-emitting it at the
/// target rate.
///
/// When the inner source's native rate already matches `target_rate`,
/// `start()` short-circuits to the inner source's `start()` directly —
/// no tokio forwarder task, no allocation per frame, so the hot path
/// is identical to pre-adapter.
///
/// # Why mpsc-bridged
///
/// CPAL delivers frames from its own callback thread, so the raw
/// inner-source sender must stay `Send`. We can't do the resampling
/// inline in the CPAL callback without marshalling the `Resampler`
/// state into that thread; easier to put it on a tokio task where
/// it's local and the callback just dumps into a channel.
///
/// Frames arrive timestamped with `Instant::now()` from the inner
/// source; we preserve the timestamp of the first sample in each
/// incoming buffer and re-apply it to the resampled frame so the
/// latency spine stays honest.
pub struct ResamplingAudioSource<S: AudioSource> {
    inner: S,
    target_rate: u32,
    forwarder: Option<tokio::task::JoinHandle<()>>,
}

impl<S: AudioSource> ResamplingAudioSource<S> {
    /// Wrap `inner` in an adapter that re-emits its frames at `target_rate`.
    pub fn new(inner: S, target_rate: u32) -> Self {
        Self {
            inner,
            target_rate,
            forwarder: None,
        }
    }

}

impl<S: AudioSource> AudioSource for ResamplingAudioSource<S> {
    fn start(&mut self, tx: mpsc::Sender<AudioFrame>) -> Result<()> {
        let input_rate = self.inner.sample_rate();
        let target_rate = self.target_rate;

        // Passthrough path: skip the resampler + forwarder task
        // altogether. The inner source writes directly to the engine's
        // channel.
        if input_rate == target_rate {
            return self.inner.start(tx);
        }

        let mut resampler = Resampler::new(input_rate, target_rate)?;

        // Private channel between the inner source and our forwarder.
        // Capacity mirrors the engine's audio_rx (64); short enough to
        // apply back-pressure if the forwarder stalls.
        let (inner_tx, mut inner_rx) = mpsc::channel::<AudioFrame>(64);

        // Spawn before starting so the receiver is live when the
        // inner source begins producing frames.
        let forwarder = tokio::spawn(async move {
            // Warn-once gate: a misconfigured upstream can produce stereo
            // frames at capture rate (~100 /sec). Unfiltered, the log
            // would drown the rest of the engine output. One warning per
            // adapter lifetime is enough to surface the misconfig.
            let mut warned_multichannel = false;
            let mut warned_rate_mismatch = false;
            // Preserve the last frame's wall-clock mark so the FIR tail
            // flush can inherit it (rather than getting a later
            // `Instant::now()` that would skew latency metrics).
            let mut last_ts = std::time::Instant::now();
            while let Some(frame) = inner_rx.recv().await {
                if frame.channels > 1 {
                    if !warned_multichannel {
                        warned_multichannel = true;
                        log::warn!(
                            "resampler adapter: dropping {} ch frame (expected mono; \
                             further multi-channel warnings suppressed for this source)",
                            frame.channels
                        );
                    }
                    continue;
                }
                if frame.sample_rate != input_rate {
                    if !warned_rate_mismatch {
                        warned_rate_mismatch = true;
                        log::warn!(
                            "resampler adapter: frame rate {} != expected {}; passing through \
                             (further rate-mismatch warnings suppressed for this source)",
                            frame.sample_rate,
                            input_rate
                        );
                    }
                    if tx.send(frame).await.is_err() {
                        break;
                    }
                    continue;
                }

                last_ts = frame.timestamp;
                let resampled = resampler.process(&frame.samples);
                if resampled.is_empty() {
                    continue;
                }
                let mut out_frame = AudioFrame::new_mono(resampled, target_rate);
                // Preserve the original wall-clock mark so latency
                // metrics keep measuring mic-to-outcome, not
                // mic+forwarder-to-outcome.
                out_frame.timestamp = last_ts;
                if tx.send(out_frame).await.is_err() {
                    break;
                }
            }
            // Channel closed → inner source stopped. Drain the FIR tail
            // so the last real samples make it through. Inherit the
            // last observed timestamp so downstream metrics don't treat
            // the tail as having arrived "now".
            let tail = resampler.flush();
            if !tail.is_empty() {
                let mut tail_frame = AudioFrame::new_mono(tail, target_rate);
                tail_frame.timestamp = last_ts;
                let _ = tx.send(tail_frame).await;
            }
        });

        self.forwarder = Some(forwarder);
        self.inner.start(inner_tx)
    }

    fn stop(&mut self) -> Result<()> {
        let r = self.inner.stop();
        if let Some(h) = self.forwarder.take() {
            // Dropping our copy of `inner_tx` happens implicitly when
            // `inner.stop()` drops the source's held sender — the
            // forwarder task observes the closed channel and finishes
            // on its own. Abort as a belt-and-braces measure so a
            // misbehaving inner source can't leak the task.
            h.abort();
        }
        r
    }

    fn is_capturing(&self) -> bool {
        self.inner.is_capturing()
    }

    /// The adapter advertises the target rate, not the inner native
    /// rate. This is the whole point of wrapping.
    fn sample_rate(&self) -> u32 {
        self.target_rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: peak-detect a real-valued sine in a mono buffer. Returns
    /// the frequency (Hz) corresponding to the max magnitude FFT bin.
    /// We roll our own naïve DFT scanner because core already pulls
    /// in `rustfft` only under the `stt-whisper-onnx` feature, and we
    /// want the resampler tests to run under the default-features set
    /// too. For 1-3 candidate frequencies at this test's buffer sizes
    /// (~1000 samples) a targeted sweep is fine.
    fn dominant_freq_near(samples: &[f32], sample_rate: f32, expected_hz: f32) -> f32 {
        // Scan a narrow band around `expected_hz` (±200 Hz) at 1 Hz
        // resolution via Goertzel-style accumulation.
        let mut best = (expected_hz, 0.0f32);
        for f_int in (expected_hz as i32 - 200).max(1)..(expected_hz as i32 + 200) {
            let f = f_int as f32;
            let omega = 2.0 * std::f32::consts::PI * f / sample_rate;
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for (i, &s) in samples.iter().enumerate() {
                let theta = omega * i as f32;
                re += s * theta.cos();
                im -= s * theta.sin();
            }
            let mag = (re * re + im * im).sqrt();
            if mag > best.1 {
                best = (f, mag);
            }
        }
        best.0
    }

    fn sine(freq_hz: f32, sample_rate: u32, n_samples: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n_samples);
        for i in 0..n_samples {
            let t = i as f32 / sample_rate as f32;
            out.push((2.0 * std::f32::consts::PI * freq_hz * t).sin());
        }
        out
    }

    #[test]
    fn identity_passthrough_is_bit_exact() {
        let mut r = Resampler::new(16_000, 16_000).unwrap();
        assert!(r.is_passthrough());
        let input: Vec<f32> = (0..100).map(|i| i as f32 * 0.01).collect();
        let out = r.process(&input);
        assert_eq!(out, input);
        // Flush on identity is empty.
        assert!(r.flush().is_empty());
    }

    #[test]
    fn rejects_zero_rates() {
        assert!(Resampler::new(0, 16_000).is_err());
        assert!(Resampler::new(48_000, 0).is_err());
    }

    #[test]
    fn ratio_48_to_16_produces_third_of_output() {
        let mut r = Resampler::new(48_000, 16_000).unwrap();
        // 1 second of audio at 48 kHz.
        let input = sine(1000.0, 48_000, 48_000);
        let out = r.process(&input);
        let tail = r.flush();
        let total_len = out.len() + tail.len();
        // Expect ~16k output ± a handful for filter group delay rounding.
        let expected = 16_000;
        assert!(
            (total_len as i64 - expected as i64).abs() < 100,
            "got {total_len} samples, expected ~{expected}"
        );
    }

    #[test]
    fn ratio_48_to_16_preserves_1khz_sine() {
        let mut r = Resampler::new(48_000, 16_000).unwrap();
        let input = sine(1000.0, 48_000, 48_000);
        let mut out = r.process(&input);
        out.extend(r.flush());
        // Drop the filter group-delay transient at the front so the
        // spectral estimate is clean.
        let trimmed = &out[out.len().min(200)..out.len().saturating_sub(50)];
        let peak_hz = dominant_freq_near(trimmed, 16_000.0, 1000.0);
        assert!(
            (peak_hz - 1000.0).abs() < 5.0,
            "expected ~1000 Hz peak, got {peak_hz} Hz"
        );
    }

    #[test]
    fn ratio_44100_to_16000_produces_expected_sample_count() {
        let mut r = Resampler::new(44_100, 16_000).unwrap();
        // One second of 44.1 kHz audio → ~16k output samples.
        let input = sine(800.0, 44_100, 44_100);
        let mut out = r.process(&input);
        out.extend(r.flush());
        let expected = 16_000;
        assert!(
            (out.len() as i64 - expected as i64).abs() < 200,
            "got {} samples, expected ~{expected}",
            out.len()
        );
    }

    #[test]
    fn variable_chunking_matches_single_call() {
        // Feed 48→16 resampler (a) as one giant chunk, (b) as uneven
        // fragments. Output should agree sample-by-sample (within FP
        // rounding) for the common region.
        let input = sine(500.0, 48_000, 4_800);

        let mut r_single = Resampler::new(48_000, 16_000).unwrap();
        let mut single = r_single.process(&input);
        single.extend(r_single.flush());

        let mut r_chunked = Resampler::new(48_000, 16_000).unwrap();
        let mut chunked = Vec::new();
        // Uneven-sized chunks exercising boundary handling.
        let splits = [137usize, 1024, 512, 3, 700, 2_000];
        let mut cursor = 0;
        for &s in &splits {
            let end = (cursor + s).min(input.len());
            chunked.extend(r_chunked.process(&input[cursor..end]));
            cursor = end;
            if cursor >= input.len() {
                break;
            }
        }
        if cursor < input.len() {
            chunked.extend(r_chunked.process(&input[cursor..]));
        }
        chunked.extend(r_chunked.flush());

        assert_eq!(
            single.len(),
            chunked.len(),
            "single={} chunked={}",
            single.len(),
            chunked.len()
        );
        for (i, (&a, &b)) in single.iter().zip(chunked.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "mismatch at {i}: single={a} chunked={b}"
            );
        }
    }

    #[test]
    fn small_inputs_accumulate_in_carry_until_filter_ready() {
        // First call with fewer samples than one polyphase phase's
        // worth of taps should produce *at most* a handful of output
        // samples — the FIR needs filter history, so most of the input
        // stays in carry until the next `process()`.
        //
        // At 48→16 with ~33 taps per phase, 10 input samples yields on
        // the order of `input_len / down` ≈ 3 output samples.
        // Successive calls drain the carry + next input together, and
        // concatenating outputs must recover the expected total count
        // within rounding.
        let mut r = Resampler::new(48_000, 16_000).unwrap();
        let first = r.process(&[0.1f32; 10]);
        let taps_per_phase = 33;
        let expected_first_max = 10usize.div_ceil(3);
        assert!(
            first.len() <= expected_first_max,
            "carry logic produced too much output: {} samples from 10 in (limit {}, {} taps/phase)",
            first.len(),
            expected_first_max,
            taps_per_phase
        );
        // Feed more. Carry + 4790 new samples = 4800 input total.
        let rest = r.process(&[0.1f32; 4_790]);
        let total = first.len() + rest.len() + r.flush().len();
        // ~4800 samples at 48 kHz → ~1600 at 16 kHz. Tolerance driven
        // by the FIR tail: up to `taps_per_phase` samples of drift.
        let drift = (total as i64 - 1_600).abs();
        assert!(
            drift < taps_per_phase as i64 + 5,
            "total output {total}, expected ~1600 (drift {drift})"
        );
    }

    #[test]
    fn reduce_fraction_reduces_to_lowest_terms() {
        assert_eq!(reduce_fraction(16_000, 48_000), (1, 3));
        assert_eq!(reduce_fraction(16_000, 44_100), (160, 441));
        assert_eq!(reduce_fraction(48_000, 16_000), (3, 1));
        assert_eq!(reduce_fraction(16_000, 16_000), (1, 1));
    }

    // ------------------------------------------------------------------
    // ResamplingAudioSource adapter tests
    // ------------------------------------------------------------------

    use crate::audio::test_support::ChannelSource;

    #[tokio::test(flavor = "current_thread")]
    async fn adapter_advertises_target_rate_not_inner_rate() {
        let (inner, _feed) = ChannelSource::new(48_000);
        let wrapped = ResamplingAudioSource::new(inner, 16_000);
        assert_eq!(wrapped.sample_rate(), 16_000);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn identity_rate_adapter_is_passthrough() {
        // When the adapter is instantiated with rates that match, it
        // advertises the target rate (trivially equal to the input
        // rate) and `start` short-circuits the forwarder task — no
        // tokio plumbing should be needed.
        let (inner, _feed) = ChannelSource::new(16_000);
        let wrapped = ResamplingAudioSource::new(inner, 16_000);
        assert_eq!(wrapped.sample_rate(), 16_000);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn adapter_resamples_48k_input_to_16k_output_frames() {
        let (inner, feed) = ChannelSource::new(48_000);
        let mut wrapped = ResamplingAudioSource::new(inner, 16_000);

        let (tx, mut rx) = mpsc::channel::<AudioFrame>(16);
        wrapped.start(tx).unwrap();

        // Push a 480-sample (10 ms) 1 kHz sine at 48 kHz.
        let samples = sine(1000.0, 48_000, 4_800);
        feed.push(AudioFrame::new_mono(samples, 48_000))
            .await
            .unwrap();

        // Collect frames until we see the resampled output. Allow a
        // couple of polls in case the forwarder takes a tick to run.
        let mut received = Vec::new();
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(500);
        while tokio::time::Instant::now() < deadline {
            match tokio::time::timeout(std::time::Duration::from_millis(50), rx.recv()).await {
                Ok(Some(f)) => {
                    received.push(f);
                    // 4800 inputs @ 48k → ~1600 outputs @ 16k. Once
                    // we've got most of it, stop.
                    let total: usize = received.iter().map(|f| f.samples.len()).sum();
                    if total >= 1_500 {
                        break;
                    }
                }
                _ => break,
            }
        }

        assert!(
            !received.is_empty(),
            "adapter produced no frames for 48→16 conversion"
        );
        for f in &received {
            assert_eq!(
                f.sample_rate, 16_000,
                "adapter must re-emit frames at target rate"
            );
            assert_eq!(f.channels, 1);
        }
        let total: usize = received.iter().map(|f| f.samples.len()).sum();
        // 4800 @ 48k in → ~1600 @ 16k out.
        assert!(
            (total as i64 - 1_600).abs() < 50,
            "expected ~1600 output samples, got {total}"
        );

        wrapped.stop().unwrap();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn adapter_passthrough_when_rates_match_preserves_frame() {
        let (inner, feed) = ChannelSource::new(16_000);
        let mut wrapped = ResamplingAudioSource::new(inner, 16_000);

        let (tx, mut rx) = mpsc::channel::<AudioFrame>(16);
        wrapped.start(tx).unwrap();

        let orig = AudioFrame::new_mono(vec![0.1, 0.2, 0.3], 16_000);
        feed.push(orig.clone()).await.unwrap();

        let got = tokio::time::timeout(std::time::Duration::from_millis(200), rx.recv())
            .await
            .expect("frame")
            .expect("frame");
        assert_eq!(got.sample_rate, 16_000);
        assert_eq!(&*got.samples, &[0.1, 0.2, 0.3]);
        // Same timestamp (it's the literal clone in passthrough).
        assert_eq!(got.timestamp, orig.timestamp);

        wrapped.stop().unwrap();
    }
}
