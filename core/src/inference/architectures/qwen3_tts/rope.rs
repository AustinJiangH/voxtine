//! Rotary position embedding tables for the Qwen3-TTS pipeline.
//!
//! Two flavours land here:
//!
//! 1. **Multimodal RoPE** (Talker LM). The Talker is a Llama-style
//!    decoder that treats the rotary embedding as 3 disjoint
//!    "modalities" — text / audio / spatial — packed into the head
//!    dimension via `mrope_section = [24, 20, 20]` (sums to 64; the
//!    full head dim is 128 — first half holds the cosine bands, the
//!    second half repeats them along the imaginary axis exactly the
//!    way Llama does). Only the 0th dimension of the position tuple
//!    is used at synth-time inference (the model ignores the audio /
//!    spatial channels on streaming text-only generation), but we
//!    still have to materialise the 3-axis layout because the ONNX
//!    graph hard-codes the slicing.
//!
//! 2. **Standard rotary** (Local Talker depth transformer + Codec
//!    decoder). One band of inverse frequencies, replicated across
//!    the head dim. `theta` differs per use site (`1e6` for the
//!    Local Talker, `1e4` for the codec decoder).
//!
//! Output layout matches `numpy.cos(...)`, `numpy.sin(...)` row-major
//! `[1, 1, seq_len, head_dim]`. The sessions take these as
//! `cos_position_ids`, `sin_position_ids` (or names along those
//! lines — the exact input names land at session-validation time).

// `TAU` only used in the test-only `slowest_period` helper below.

/// Build a standard rotary table for the given positions.
///
/// `head_dim` must be even. Returns `(cos, sin)` each of length
/// `positions.len() * head_dim`, row-major
/// `[positions.len(), head_dim]`.
///
/// Matches the canonical Llama formula:
///
/// ```text
/// inv_freq[i] = 1 / theta^(2i / head_dim),  i in [0, head_dim/2)
/// freqs[t, i] = positions[t] * inv_freq[i]
/// cos[t, i]                = cos(freqs[t, i])
/// cos[t, i + head_dim/2]   = cos(freqs[t, i])     // repeat — matches HF Llama
/// sin[t, i]                = sin(freqs[t, i])
/// sin[t, i + head_dim/2]   = sin(freqs[t, i])
/// ```
pub fn standard_rope(positions: &[i64], head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    assert!(
        head_dim.is_multiple_of(2),
        "head_dim must be even, got {head_dim}"
    );
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| {
            // 2 * i / head_dim ∈ [0, 1).
            let exp = (2 * i) as f32 / head_dim as f32;
            theta.powf(-exp)
        })
        .collect();

    let n = positions.len();
    let mut cos = vec![0.0f32; n * head_dim];
    let mut sin = vec![0.0f32; n * head_dim];
    for (t, &pos) in positions.iter().enumerate() {
        let p = pos as f32;
        for i in 0..half {
            let theta = p * inv_freq[i];
            let c = theta.cos();
            let s = theta.sin();
            cos[t * head_dim + i] = c;
            cos[t * head_dim + i + half] = c;
            sin[t * head_dim + i] = s;
            sin[t * head_dim + i + half] = s;
        }
    }
    (cos, sin)
}

/// Build the multimodal RoPE table for the Talker LM.
///
/// Qwen3-TTS uses a 3-axis position tuple per token but at streaming
/// inference time the audio + spatial axes are tied to the text
/// position (the model was trained with all three channels driven by
/// the same scalar position during text-only generation). The
/// `mrope_section` array gives the per-axis slice widths *within the
/// half-head*; it must sum to `head_dim / 2`.
///
/// `mrope_section = [24, 20, 20]` -> sums to 64 -> head_dim = 128.
///
/// We compute three separate inv-freq bands (one per axis), then
/// stripe them across the half-head according to `mrope_section`.
/// The two halves of the full head dim duplicate each other (Llama
/// convention), exactly like [`standard_rope`].
pub fn multimodal_rope(
    positions: &[i64],
    head_dim: usize,
    theta: f32,
    mrope_section: &[usize],
) -> (Vec<f32>, Vec<f32>) {
    assert!(
        head_dim.is_multiple_of(2),
        "head_dim must be even, got {head_dim}"
    );
    let half = head_dim / 2;
    let total: usize = mrope_section.iter().sum();
    assert_eq!(
        total, half,
        "mrope_section ({:?}) must sum to head_dim/2 = {half}",
        mrope_section
    );

    // One inverse-frequency band per axis. We share the same `theta`
    // across all three axes — Qwen3-TTS doesn't decouple them at the
    // base; the per-axis difference is all in the position values
    // (here we use the same scalar for all three, which is what the
    // streaming text path does).
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| {
            let exp = (2 * i) as f32 / head_dim as f32;
            theta.powf(-exp)
        })
        .collect();

    let n = positions.len();
    let mut cos = vec![0.0f32; n * head_dim];
    let mut sin = vec![0.0f32; n * head_dim];

    for (t, &pos) in positions.iter().enumerate() {
        let p = pos as f32;
        // Compute per-axis sub-bands. The axes share `inv_freq`
        // because at inference all three carry the same position.
        // When the text/audio/spatial positions diverge (training
        // path), the call site should compute three separate bands
        // and feed them in via a richer entry point — not needed for
        // greedy generation today.
        let mut col = 0usize;
        for &axis_len in mrope_section.iter() {
            for k in 0..axis_len {
                let theta_tk = p * inv_freq[col + k];
                let c = theta_tk.cos();
                let s = theta_tk.sin();
                cos[t * head_dim + col + k] = c;
                cos[t * head_dim + col + k + half] = c;
                sin[t * head_dim + col + k] = s;
                sin[t * head_dim + col + k + half] = s;
            }
            col += axis_len;
        }
    }
    (cos, sin)
}

/// Convenience: also includes the leading two dims `[1, 1, seq, head]`
/// shape, returning `(cos, sin, shape)`. Most ONNX graphs expect a
/// rank-4 tensor so the call site can feed it straight in.
pub fn multimodal_rope_4d(
    positions: &[i64],
    head_dim: usize,
    theta: f32,
    mrope_section: &[usize],
) -> ((Vec<f32>, Vec<f32>), [i64; 4]) {
    let (cos, sin) = multimodal_rope(positions, head_dim, theta, mrope_section);
    let shape = [1_i64, 1, positions.len() as i64, head_dim as i64];
    ((cos, sin), shape)
}

/// Convenience: rank-4 standard rotary.
pub fn standard_rope_4d(
    positions: &[i64],
    head_dim: usize,
    theta: f32,
) -> ((Vec<f32>, Vec<f32>), [i64; 4]) {
    let (cos, sin) = standard_rope(positions, head_dim, theta);
    let shape = [1_i64, 1, positions.len() as i64, head_dim as i64];
    ((cos, sin), shape)
}

/// Sanity helper used by tests + diagnostic checks. Computes
/// `TAU / theta^(2i / head_dim)` periods at i = head_dim/2 - 1 (the
/// slowest band) — always larger than 2π so positions wrap into a
/// well-defined codomain.
#[cfg(test)]
pub(crate) fn slowest_period(head_dim: usize, theta: f32) -> f32 {
    let half = head_dim / 2;
    let i = half - 1;
    let exp = (2 * i) as f32 / head_dim as f32;
    let inv = theta.powf(-exp);
    std::f32::consts::TAU / inv
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_rope_shapes_and_zero_position() {
        let (cos, sin) = standard_rope(&[0, 1, 2], 64, 10_000.0);
        assert_eq!(cos.len(), 3 * 64);
        assert_eq!(sin.len(), 3 * 64);
        // At position 0, every cos = 1, every sin = 0.
        for v in &cos[..64] {
            assert!((v - 1.0).abs() < 1e-6, "cos[0] = {v}");
        }
        for v in &sin[..64] {
            assert!(v.abs() < 1e-6, "sin[0] = {v}");
        }
    }

    #[test]
    fn standard_rope_repeats_lower_into_upper_half() {
        let (cos, sin) = standard_rope(&[5], 64, 10_000.0);
        let half = 32;
        for i in 0..half {
            assert!((cos[i] - cos[i + half]).abs() < 1e-6);
            assert!((sin[i] - sin[i + half]).abs() < 1e-6);
        }
    }

    #[test]
    fn multimodal_rope_shape_for_head_dim_128() {
        let mrope = [24_usize, 20, 20];
        let positions: Vec<i64> = (0..9).collect();
        let (cos, sin) = multimodal_rope(&positions, 128, 1_000_000.0, &mrope);
        assert_eq!(cos.len(), 9 * 128);
        assert_eq!(sin.len(), 9 * 128);
    }

    #[test]
    fn multimodal_rope_zero_position_is_identity() {
        let mrope = [24_usize, 20, 20];
        let (cos, sin) = multimodal_rope(&[0], 128, 1_000_000.0, &mrope);
        for &c in &cos {
            assert!((c - 1.0).abs() < 1e-6);
        }
        for &s in &sin {
            assert!(s.abs() < 1e-6);
        }
    }

    #[test]
    fn multimodal_rope_4d_carries_shape() {
        let mrope = [24_usize, 20, 20];
        let positions: Vec<i64> = (0..9).collect();
        let ((cos, sin), shape) = multimodal_rope_4d(&positions, 128, 1_000_000.0, &mrope);
        assert_eq!(shape, [1, 1, 9, 128]);
        assert_eq!(cos.len(), (shape[2] * shape[3]) as usize);
        assert_eq!(sin.len(), (shape[2] * shape[3]) as usize);
    }

    #[test]
    #[should_panic(expected = "mrope_section")]
    fn multimodal_rope_rejects_mismatched_section_sum() {
        let mrope = [10_usize, 10]; // sums to 20, not 64
        let _ = multimodal_rope(&[0], 128, 1_000_000.0, &mrope);
    }

    #[test]
    fn slowest_period_scales_with_theta() {
        let p_small = slowest_period(128, 10_000.0);
        let p_large = slowest_period(128, 1_000_000.0);
        assert!(p_large > p_small);
    }
}
