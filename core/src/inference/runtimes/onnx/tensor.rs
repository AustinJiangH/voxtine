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
        Tensor::<f32>::new(&Allocator::default(), shape)
            .context("ort: allocate empty f32 tensor")
    } else {
        Tensor::from_array((shape, data))
            .context("ort: build f32 tensor from owned data")
    }
}
