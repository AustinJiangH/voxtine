//! ORT tensor-construction helpers that paper over `ort
//! 2.0.0-rc.12` quirks.
//!
//! ## Why this module exists
//!
//! `ort::Tensor::from_array((shape, vec))` rejects any shape with a
//! dimension `< 1`:
//!
//! ```text
//! Invalid dimension #N; all dimensions must be >= 1 when creating
//! a tensor from raw data
//! ```
//!
//! That check lives in `to_shape` (ort
//! `src/value/impl_tensor/create.rs:336`), the entry point every
//! `(D: ToShape, Vec<T>)` impl funnels through. The decoder-only
//! transformer KV-cache pattern hands the model a zero-length
//! tensor (`[batch, heads, 0, head_dim]`) on the first decode step
//! to signal "no past" — exactly what `to_shape` rejects.
//!
//! `Tensor::<T>::new(allocator, shape)` is the allocator-backed
//! constructor; it goes through `Shape::new` (no `>= 1` check) and
//! lets ORT manage the (zero-byte) backing buffer. We use that
//! path for empty tensors and the normal `from_array` path
//! otherwise — same wire-level bytes either way, just a different
//! Rust API for the empty case.

use anyhow::{Context, Result};
use ort::memory::Allocator;
use ort::value::Tensor;

/// Build an `f32` tensor from `(shape, data)`. Falls back to the
/// allocator-backed [`Tensor::new`] when any dimension is zero,
/// because the standard [`Tensor::from_array`] path validates
/// `dim >= 1` and refuses zero-length tensors. Caller-provided
/// `data` must equal `shape.iter().product()` in length when the
/// shape is non-empty; this is asserted by ORT internally.
///
/// Useful for any decoder that feeds an empty KV-cache on the
/// first step (Chatterbox-Turbo, Chatterbox-Multilingual, Qwen3-TTS,
/// any HuggingFace-exported `decoder_model_merged.onnx` with
/// `past_key_values.*` inputs).
pub fn empty_or_filled_f32(shape: Vec<i64>, data: Vec<f32>) -> Result<Tensor<f32>> {
    let total: i64 = shape.iter().product();
    if total == 0 {
        // Empty tensor. The data Vec is irrelevant (length 0); ORT
        // owns the backing buffer for allocator-built tensors.
        //
        // Lifetime note: `Allocator::default()` returns a wrapper
        // around a process-static `OrtAllocator*` (the default CPU
        // allocator ORT installs at lib init). `Tensor::new` calls
        // ORT's `CreateTensorAsOrtValue`, which copies the
        // allocator handle into the resulting `OrtValue` —
        // verified in
        // `ort-2.0.0-rc.12/src/value/impl_tensor/mod.rs::DynTensor::new`.
        // So the temporary `Allocator` going out of scope at the
        // end of this expression doesn't dangle the tensor.
        Tensor::<f32>::new(&Allocator::default(), shape)
            .context("ort: allocate empty f32 tensor")
    } else {
        Tensor::from_array((shape, data))
            .context("ort: build f32 tensor from owned data")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The whole reason this module exists is to round-trip a
    /// zero-shape tensor without tripping `to_shape`'s `>= 1`
    /// check. Pin that behaviour: a `[1, 16, 0, 64]` shape (the
    /// canonical empty-KV cache pattern) must build successfully.
    #[test]
    fn empty_kv_shape_builds_without_panicking() {
        let t = empty_or_filled_f32(vec![1, 16, 0, 64], Vec::new())
            .expect("empty KV tensor should build via the allocator path");
        // Sanity: the tensor's shape matches what we asked for.
        // `Tensor::shape()` returns the dims as `[i64]`.
        let shape: Vec<i64> = t.shape().iter().copied().collect();
        assert_eq!(shape, vec![1, 16, 0, 64]);
    }

    /// Non-empty shapes must still go through the
    /// `from_array`-with-owned-data path. Build something tiny and
    /// check the shape is preserved.
    #[test]
    fn filled_shape_round_trips_via_from_array() {
        let t = empty_or_filled_f32(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .expect("filled tensor should build");
        let shape: Vec<i64> = t.shape().iter().copied().collect();
        assert_eq!(shape, vec![2, 3]);
    }

    /// A zero-element shape with a *non-empty* data vec is also
    /// fine — ORT ignores the data when total elements is 0. We
    /// don't assert it errors; the contract is "any shape with a
    /// 0-dim takes the allocator path."
    #[test]
    fn zero_total_shape_ignores_data_len() {
        let t = empty_or_filled_f32(vec![0, 16], vec![99.0])
            .expect("zero-dim shape should build regardless of data");
        let shape: Vec<i64> = t.shape().iter().copied().collect();
        assert_eq!(shape, vec![0, 16]);
    }
}
