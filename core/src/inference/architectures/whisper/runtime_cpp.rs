//! whisper.cpp-backed STT (via the `whisper-rs` crate).
//!
//! Gated behind the `arch-whisper-cpp` Cargo feature. Historically
//! this backend was opt-in only because `whisper-rs` and
//! `llama-cpp-2` each statically embedded their own copy of `ggml`
//! and the symbols collided at link time. As of `llama-cpp-2 0.1.146`
//! we enable the `dynamic-link` cargo feature which builds llama+ggml
//! as separate dylibs (`BUILD_SHARED_LIBS=ON` + `GGML_BACKEND_DL=ON`);
//! the two ggml copies (whisper-rs's static one and llama-cpp-2's
//! dynamic one) live in distinct linkage namespaces and don't
//! collide.
//!
//! On macOS this build pulls `whisper-rs/metal`, which compiles in
//! whisper.cpp's Metal backend. We additionally set `use_gpu = true`
//! and `flash_attn = true` on the context so the encoder + decoder
//! run on the Apple Silicon GPU with the flash-attention kernel — the
//! handy / WhisperKit-style configuration. Per published M-series
//! benchmarks this is roughly 10-20× realtime on `base.en` and the
//! perceived "sub-100 ms STT" experience for short utterances.

#![cfg(feature = "arch-whisper-cpp")]

use crate::inference::traits::{SttConfig, SttProvider, Transcript};
use crate::media::AudioFrame;
use anyhow::{Context, Result};
use std::path::Path;
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
};

pub struct WhisperEngine {
    // The owned `WhisperState` borrows from `ctx`, so the safe move would be a
    // self-referential struct. We re-create state on demand (cheap relative to
    // inference) but cache it inside this struct to amortise allocation across
    // the same engine instance via `Option`.
    ctx: WhisperContext,
    state: Option<WhisperState>,
    audio_buffer: Vec<f32>,
    config: SttConfig,
    start_idx: usize,
}

impl WhisperEngine {
    pub fn new(config: SttConfig) -> Result<Self> {
        let path = Path::new(&config.model_path);
        if !path.exists() {
            anyhow::bail!("Whisper model not found at {}", config.model_path);
        }

        let mut params = WhisperContextParameters::default();
        // Engage the Metal (macOS) / CUDA (other platforms) backend
        // when whisper-rs was built with the corresponding feature.
        // `use_gpu = true` + `flash_attn = true` is the
        // handy / WhisperKit-style fast path on Apple Silicon.
        // `config.use_gpu` is the user's per-engine toggle (defaults
        // to true on macOS; see `app/src-tauri/src/engine_driver.rs`).
        params.use_gpu = config.use_gpu;
        params.flash_attn = config.use_gpu;
        let ctx = WhisperContext::new_with_params(&config.model_path, params)
            .context("Failed to load Whisper model")?;
        log::info!(
            "WhisperEngine: loaded model={} use_gpu={} flash_attn={}",
            config.model_path,
            config.use_gpu,
            config.use_gpu,
        );

        Ok(Self {
            ctx,
            state: None,
            audio_buffer: Vec::with_capacity(config.sample_rate as usize * 30),
            config,
            start_idx: 0,
        })
    }

    fn ensure_state(&mut self) -> Result<&mut WhisperState> {
        if self.state.is_none() {
            self.state = Some(
                self.ctx
                    .create_state()
                    .context("Failed to create whisper state")?,
            );
        }
        Ok(self.state.as_mut().unwrap())
    }
}

impl SttProvider for WhisperEngine {
    fn push_audio(&mut self, frame: &AudioFrame) {
        if frame.sample_rate != self.config.sample_rate {
            log::warn!(
                "WhisperEngine configured for {} Hz, received {} Hz frame — audio quality will degrade until a resampler is wired in",
                self.config.sample_rate,
                frame.sample_rate
            );
        }
        self.audio_buffer.extend_from_slice(&frame.samples);
        let max_samples = (self.config.sample_rate * 30) as usize;
        if self.audio_buffer.len() > max_samples {
            let drain_amount = self.audio_buffer.len() - max_samples;
            self.audio_buffer.drain(0..drain_amount);
            self.start_idx = self.start_idx.saturating_sub(drain_amount);
        }
    }

    fn set_start_offset(&mut self) {
        self.start_idx = self.audio_buffer.len();
    }

    fn clear_buffer(&mut self) {
        self.audio_buffer.clear();
        self.start_idx = 0;
    }

    fn transcribe(&mut self, is_final: bool) -> Result<Transcript> {
        if self.start_idx >= self.audio_buffer.len() {
            return Ok(Transcript::now(String::new(), is_final));
        }

        // Greedy for fast partial passes; beam search for the final,
        // high-quality pass. Beam=3 matches handy / transcribe-rs;
        // beam=5 was the historical voixtin choice but 3 is the
        // production default and runs ~30-40% faster with negligible
        // quality loss.
        let strategy = if is_final {
            SamplingStrategy::BeamSearch {
                beam_size: 3,
                patience: -1.0,
            }
        } else {
            SamplingStrategy::Greedy { best_of: 1 }
        };
        let mut params = FullParams::new(strategy);
        // GPU offload does the work; spinning lots of host threads
        // contends with Metal's GCD queues. Keep modest (handy uses 4
        // for finals, 2 for partials).
        params.set_n_threads(if is_final { 4 } else { 2 });
        params.set_language(Some("en"));
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        // Each transcribe call covers a complete VAD-bounded utterance;
        // there's no sliding-context dependency on the previous one.
        // Disabling cross-call context speeds finals up and matches
        // handy's push-to-talk semantics.
        params.set_no_context(true);
        if let Some(prompt) = self.config.initial_prompt.as_deref() {
            params.set_initial_prompt(prompt);
        }

        // Snapshot slice end so we can borrow state mutably below.
        let slice_start = self.start_idx;
        let slice_end = self.audio_buffer.len();
        let slice = self.audio_buffer[slice_start..slice_end].to_vec();

        let state = self.ensure_state()?;
        state.full(params, &slice).context("Transcription failed")?;

        let num_segments = state.full_n_segments();
        let mut full_text = String::new();
        for i in 0..num_segments {
            if let Some(segment) = state.get_segment(i) {
                full_text.push_str(&segment.to_string());
            }
        }

        Ok(Transcript::now(full_text.trim().to_string(), is_final))
    }
}
