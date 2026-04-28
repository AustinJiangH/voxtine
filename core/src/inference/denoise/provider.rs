//! Denoise provider trait + shared types.
//!
//! Mirrors the shape of the other capability traits (`VadProvider`,
//! `SttProvider`, `TtsProvider`, `LlmProvider`): one trait, swapped
//! at the engine boundary via the matching `DenoiseSettings` /
//! `DenoiseBackend` enums in [`crate::settings::denoise`].
//!
//! Backends process mono PCM in fixed-size frames. The frame size
//! is backend-defined because every neural denoiser ships with its
//! own input contract (RNNoise: 480 samples @ 48 kHz = 10 ms;
//! DeepFilterNet: 1920 @ 48 kHz = 40 ms; nsnet2: 480 @ 16 kHz =
//! 30 ms). Callers query the frame size at construction and
//! re-chunk upstream audio to match. The pipeline's existing
//! resampler / accumulator infrastructure handles the mismatch.

use anyhow::Result;

/// Single-frame in-place denoise. Backends carry recurrent state
/// across calls, so the trait is `&mut self`.
///
/// Implementations should be `Send` so the engine can run them on
/// the blocking pool the same way TTS / STT inference does — keeps
/// the audio loop free of CPU-bound DSP work.
pub trait DenoiseProvider: Send + 'static {
    /// Process one frame in-place. `samples.len()` must equal
    /// [`Self::frame_size_samples`] for the given `sample_rate`,
    /// otherwise the backend may bail or produce undefined output.
    fn process(&mut self, samples: &mut [f32], sample_rate: u32) -> Result<()>;

    /// Required frame size for the given sample rate. Backends that
    /// only support specific rates should return 0 for unsupported
    /// rates (callers detect and resample accordingly).
    fn frame_size_samples(&self, sample_rate: u32) -> usize;

    /// Native sample rate the backend was trained on. Audio at other
    /// rates should be resampled before `process` is called; the
    /// pipeline will handle that wiring when denoise lands as a
    /// proper feature.
    fn native_sample_rate(&self) -> u32;
}

/// Shared config skeleton for backends that need a model file. Per-
/// backend configs (e.g. `RnnoiseConfig`, `DeepFilterNetConfig`) can
/// embed this or define their own, mirroring how `SttConfig` is used
/// by both whisper.cpp and whisper-onnx.
#[derive(Debug, Clone, Default)]
pub struct DenoiseConfig {
    pub model_path: String,
    pub sample_rate: u32,
}
