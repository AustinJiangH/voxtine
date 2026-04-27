//! Kokoro / MLX TTS — feature-gated stub for the macOS native path.
//!
//! ## What this is
//!
//! A placeholder so the rest of the engine can already reference an
//! MLX-backed Kokoro variant under a Cargo feature, even though no
//! one has wired the actual MLX forward pass yet. Keeps the
//! `TtsBackend` enum and `TtsProvider` trait stable for the day a
//! contributor lands the real implementation.
//!
//! ## Why MLX on macOS
//!
//! Apple's MLX runtime targets the Neural Engine + GPU via Metal
//! Performance Shaders. For Kokoro-class models (~80M params, int8)
//! it's roughly 5–10× faster than ONNX-CPU and competitive with the
//! published `mlx-audio` Python library — see
//! [[2026-04-26 Per-Response Streaming Latency]] § Phase H.
//!
//! ## Why a stub, not a real implementation
//!
//! Kokoro is StyleTTS2 + iSTFTNet. There is no off-the-shelf Rust
//! crate that loads the model into MLX. Two viable contributor paths:
//!
//! 1. **mlx-rs port.** Use the [`mlx-rs`] crate (`oxideai/mlx-rs`,
//!    actively maintained as of 2026-Q1) to port the StyleTTS2
//!    forward pass + iSTFT inverter directly. ~1–2 weeks of work
//!    once you have the model architecture mapped.
//! 2. **Swift bridge.** Wrap Apple's Swift `mlx-audio-swift` package
//!    via an Objective-C / Swift bridging header. Easier to start
//!    but introduces a Swift toolchain dep at build time.
//!
//! Either way: replace `KokoroMlxTts::synthesize_stream` with the
//! real call. The trait surface is already what the rest of the
//! engine expects.
//!
//! ## How to enable
//!
//! Build voixtin with `--features tts-kokoro-mlx`. The feature is
//! also gated on `target_os = "macos"` so cross-builds for Windows
//! / Linux that happen to flip the feature flag still compile —
//! they just don't expose the variant.
//!
//! ## Today's behaviour
//!
//! `KokoroMlxTts::new` returns an error. `synthesize` /
//! `synthesize_stream` never run because `new` fails first. Until
//! the real implementation lands, this variant is selectable in
//! configuration but engine startup will surface the "not yet
//! implemented" error and prompt the operator to fall back to the
//! ONNX backend.
//!
//! [`mlx-rs`]: https://crates.io/crates/mlx-rs

use crate::inference::tts::{TtsCapabilities, TtsProvider};
use crate::media::AudioFrame;
use anyhow::{anyhow, Result};
use std::path::PathBuf;

/// Construction parameters for the MLX backend. Mirrors the shape of
/// `KokoroConfig` (the ONNX backend) so configuration code can switch
/// variants without touching field names.
#[derive(Debug, Clone)]
pub struct KokoroMlxConfig {
    /// Path to the MLX-format Kokoro weights. Format TBD by the
    /// implementation (likely `.safetensors` or `.npz` matching what
    /// `mlx-audio` expects on disk).
    pub model_path: PathBuf,
    /// Voice pack root (analogous to ONNX `voices_dir`).
    pub voices_dir: Option<PathBuf>,
    /// Voice stem (`af_heart`, `am_adam`, …).
    pub voice: Option<String>,
    pub speed: f32,
    pub british_english: bool,
}

pub struct KokoroMlxTts {
    _config: KokoroMlxConfig,
}

impl KokoroMlxTts {
    pub fn new(config: KokoroMlxConfig) -> Result<Self> {
        // Stub. The day someone lands the real implementation, replace
        // this with model loading via `mlx-rs` (or a Swift bridge) and
        // remove the `bail!` below.
        let _ = config;
        Err(anyhow!(
            "KokoroMlxTts: MLX backend is not yet implemented. \
             See `core/src/inference/tts/kokoro_mlx.rs` for the \
             contributor entry-point. Use the ONNX `Kokoro` variant \
             (with `--features gpu-coreml` for Metal acceleration) \
             until the MLX port lands."
        ))
    }
}

impl TtsProvider for KokoroMlxTts {
    fn sample_rate(&self) -> u32 {
        // Kokoro is 24 kHz native regardless of runtime. Listed here
        // so callers that hold a `&dyn TtsProvider` see the right
        // rate without a runtime call.
        24_000
    }

    fn synthesize(&mut self, _text: &str) -> Result<AudioFrame> {
        Err(anyhow!("KokoroMlxTts::synthesize: MLX backend not implemented"))
    }

    fn synthesize_stream(
        &mut self,
        _text: &str,
        _emit: &mut dyn FnMut(AudioFrame) -> bool,
    ) -> Result<()> {
        Err(anyhow!(
            "KokoroMlxTts::synthesize_stream: MLX backend not implemented"
        ))
    }

    fn capabilities(&self) -> TtsCapabilities {
        // Forward-looking caps. Once real, MLX should land at RTF
        // ~0.05 (well under realtime — first frame in ~50 ms for a
        // typical clause). Streaming = true because mlx-audio yields
        // per-segment, and mid-synth abort is straightforward in a
        // user-driven generator loop.
        TtsCapabilities {
            native_sample_rate: 24_000,
            native_channels: 1,
            streaming: true,
            realtime_factor: 0.05,
            supports_mid_synth_abort: true,
        }
    }
}
