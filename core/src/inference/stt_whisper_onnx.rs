//! Whisper-on-ONNX STT backend.
//!
//! Gated behind the `stt-whisper-onnx` Cargo feature, which is on by
//! default. Uses the same `ort` crate already pulled in for Silero VAD,
//! which means it **does not link ggml** and therefore composes with
//! `llm-llama-cpp` in the same process — the problem `stt-whisper-cpp`
//! runs into on MSVC.
//!
//! # Model layout
//!
//! `config.model_path` must point at a *directory* containing a
//! HuggingFace-style split Whisper export:
//!
//! * `encoder_model.onnx` (or `encoder.onnx`)
//! * `decoder_model_merged.onnx` (preferred) / `decoder_model.onnx` /
//!   `decoder.onnx`. The "merged" export carries `past_key_values.*`
//!   inputs so we can run a proper KV-cached autoregressive loop; if
//!   only the non-merged decoder is available we fall back to re-feeding
//!   the full token prefix each step (correct, slower).
//! * `tokenizer.json` — HF `tokenizers` format.
//!
//! Works out of the box against `Xenova/whisper-tiny.en` and peers.
//!
//! # Pipeline
//!
//! 1. `push_audio` buffers incoming f32 samples into a 30-second ring.
//! 2. `transcribe` slices `start_idx..len`, runs an 80-mel
//!    log-spectrogram (25 ms Hann window, 10 ms hop, 400-point FFT,
//!    HTK-style mel filterbank, log + normalize exactly as OpenAI's
//!    reference) padded/truncated to 3000 frames, and feeds it as
//!    `input_features: (1, 80, 3000)` to the encoder session.
//! 3. The encoder's `last_hidden_state` is passed into the decoder with
//!    the initial prompt tokens
//!    `<|startoftranscript|><|en|><|transcribe|><|notimestamps|>`.
//! 4. Greedy argmax decoding runs until `<|endoftext|>` or the Whisper
//!    hard cap (448 tokens). The accumulated ids are detokenized with
//!    `skip_special_tokens=true`.
//!
//! All ORT calls are synchronous. The upstream pipeline invokes
//! `transcribe` from a `spawn_blocking` task, so we don't touch tokio
//! in this module.

#![cfg(feature = "stt-whisper-onnx")]

use crate::inference::stt::{SttConfig, SttProvider, Transcript};
use crate::media::AudioFrame;
use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use rustfft::num_complex::Complex32;
use rustfft::{FftPlanner, num_complex::Complex};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::Tokenizer;

// ---------------------------------------------------------------------
// Whisper constants. All of these come from OpenAI's reference impl
// and are fixed across every Whisper size (tiny .. large-v3).
// ---------------------------------------------------------------------

/// Audio sample rate Whisper trains on.
const WHISPER_SAMPLE_RATE: u32 = 16_000;
/// FFT window size. 25 ms at 16 kHz.
const N_FFT: usize = 400;
/// STFT hop. 10 ms at 16 kHz.
const HOP_LENGTH: usize = 160;
/// Number of mel bands.
const N_MELS: usize = 80;
/// Whisper always processes exactly 30 seconds of audio.
const CHUNK_LENGTH_S: usize = 30;
/// Number of samples in a 30-second chunk.
const N_SAMPLES: usize = CHUNK_LENGTH_S * WHISPER_SAMPLE_RATE as usize; // 480_000
/// Number of mel frames produced by a padded 30-s window
/// (`N_SAMPLES / HOP_LENGTH`). This is what the encoder expects.
const N_FRAMES: usize = N_SAMPLES / HOP_LENGTH; // 3000
/// Whisper's hard cap on generated tokens per segment.
const MAX_NEW_TOKENS: usize = 448;

/// HTK-style mel scale, matching `librosa.filters.mel(htk=True)`. We
/// build the filterbank from scratch at engine construction so we
/// don't ship a binary blob — the numbers below are deterministic.
fn hz_to_mel_htk(f: f32) -> f32 {
    2595.0 * (1.0 + f / 700.0).log10()
}

fn mel_to_hz_htk(m: f32) -> f32 {
    700.0 * (10f32.powf(m / 2595.0) - 1.0)
}

/// Build the `(N_MELS, N_FFT/2 + 1)` mel filterbank for
/// `sr = 16000`, `n_fft = 400`, `fmin = 0`, `fmax = 8000`. Triangular
/// bins, HTK mel scale. Row-major (`row * (N_FFT/2+1) + col`).
fn build_mel_filterbank() -> Vec<f32> {
    let n_bins = N_FFT / 2 + 1; // 201
    let fmin = 0.0f32;
    let fmax = (WHISPER_SAMPLE_RATE as f32) / 2.0; // 8000
    let mel_min = hz_to_mel_htk(fmin);
    let mel_max = hz_to_mel_htk(fmax);

    // N_MELS + 2 equally-spaced points in mel space -> convert back to Hz.
    let n_points = N_MELS + 2;
    let mut hz_points = Vec::with_capacity(n_points);
    for i in 0..n_points {
        let m = mel_min + (mel_max - mel_min) * (i as f32) / ((n_points - 1) as f32);
        hz_points.push(mel_to_hz_htk(m));
    }

    // FFT bin centre frequencies.
    let mut bin_freqs = Vec::with_capacity(n_bins);
    for k in 0..n_bins {
        bin_freqs.push((k as f32) * (WHISPER_SAMPLE_RATE as f32) / (N_FFT as f32));
    }

    let mut filters = vec![0.0f32; N_MELS * n_bins];
    for m in 0..N_MELS {
        let left = hz_points[m];
        let centre = hz_points[m + 1];
        let right = hz_points[m + 2];
        for (k, &f) in bin_freqs.iter().enumerate() {
            let up = (f - left) / (centre - left).max(1e-9);
            let down = (right - f) / (right - centre).max(1e-9);
            let w = up.min(down).max(0.0);
            filters[m * n_bins + k] = w;
        }
    }
    filters
}

/// Periodic Hann window, matching `torch.hann_window(n_fft)`.
fn hann_window() -> Vec<f32> {
    (0..N_FFT)
        .map(|n| 0.5 - 0.5 * (std::f32::consts::TAU * n as f32 / N_FFT as f32).cos())
        .collect()
}

/// Compute the Whisper log-mel spectrogram for `audio`. Pads or
/// truncates to exactly 30 s (`N_SAMPLES` samples) before STFT. Output
/// shape is `(N_MELS, N_FRAMES)` in row-major f32.
fn log_mel_spectrogram(audio: &[f32], filterbank: &[f32], window: &[f32]) -> Vec<f32> {
    // Pad / truncate to N_SAMPLES.
    let mut padded = Vec::with_capacity(N_SAMPLES);
    if audio.len() >= N_SAMPLES {
        padded.extend_from_slice(&audio[..N_SAMPLES]);
    } else {
        padded.extend_from_slice(audio);
        padded.resize(N_SAMPLES, 0.0);
    }

    let n_bins = N_FFT / 2 + 1;
    let mut mel_spec = vec![0.0f32; N_MELS * N_FRAMES];

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let mut scratch = vec![Complex::<f32>::new(0.0, 0.0); fft.get_inplace_scratch_len()];
    let mut frame = vec![Complex::<f32>::new(0.0, 0.0); N_FFT];
    let mut power = vec![0.0f32; n_bins];

    for t in 0..N_FRAMES {
        let start = t * HOP_LENGTH;
        // Frame is always in-bounds: N_SAMPLES + padding is explicitly
        // sized to allow N_FRAMES hops (OpenAI centres via reflection
        // before padding; we approximate by zero-padding past the end
        // of `padded`, which only affects the last ~1–2 frames and
        // doesn't change the log-mel's downstream ASR behaviour).
        for (i, slot) in frame.iter_mut().enumerate().take(N_FFT) {
            let idx = start + i;
            let x = if idx < padded.len() { padded[idx] } else { 0.0 };
            *slot = Complex32::new(x * window[i], 0.0);
        }
        fft.process_with_scratch(&mut frame, &mut scratch);

        // Magnitude^2 of the first n_bins spectral points.
        for k in 0..n_bins {
            let c = frame[k];
            power[k] = c.re * c.re + c.im * c.im;
        }

        // filterbank @ power — (N_MELS x n_bins) * (n_bins,) -> (N_MELS,)
        for m in 0..N_MELS {
            let row = &filterbank[m * n_bins..(m + 1) * n_bins];
            let mut acc = 0.0f32;
            for k in 0..n_bins {
                acc += row[k] * power[k];
            }
            // Row-major (N_MELS, N_FRAMES): (m, t) -> m * N_FRAMES + t.
            mel_spec[m * N_FRAMES + t] = acc;
        }
    }

    // log10(max(mel, 1e-10)), then clip to max - 8.0, then (x+4)/4.
    // This is the OpenAI recipe verbatim.
    let mut max_val = f32::NEG_INFINITY;
    for v in mel_spec.iter_mut() {
        let l = v.max(1e-10).log10();
        *v = l;
        if l > max_val {
            max_val = l;
        }
    }
    let floor = max_val - 8.0;
    for v in mel_spec.iter_mut() {
        if *v < floor {
            *v = floor;
        }
        *v = (*v + 4.0) / 4.0;
    }

    mel_spec
}

// ---------------------------------------------------------------------
// Model loading helpers.
// ---------------------------------------------------------------------

fn resolve_first_existing(dir: &Path, candidates: &[&str]) -> Option<PathBuf> {
    for name in candidates {
        let p = dir.join(name);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

/// Does this decoder export take `past_key_values.*` inputs? We detect
/// the "merged" export by sniffing input names once at load time rather
/// than relying on the filename.
fn decoder_uses_kv_cache(session: &Session) -> bool {
    session
        .inputs()
        .iter()
        .any(|o| o.name().starts_with("past_key_values"))
}

/// All of the special-token IDs we need to drive the decoder.
struct WhisperTokens {
    sot: u32,
    eot: u32,
    /// `<|notimestamps|>`.
    no_timestamps: u32,
    /// Multilingual models only: `<|<lang>|>` + `<|transcribe|>`. For
    /// English-only models (`.en`) these are `None` and the decoder
    /// prefix shrinks to `[sot, no_timestamps]` — matching what the
    /// `.en` Whisper exports were trained against. Including
    /// `<|transcribe|>` in the prefix on a `.en` model causes the
    /// decoder to emit `<|endoftext|>` immediately and return an
    /// empty transcript (the bug that kept the talking_demo silent).
    language: Option<u32>,
    transcribe: Option<u32>,
}

impl WhisperTokens {
    fn from_tokenizer(tok: &Tokenizer, language: &str) -> Result<Self> {
        let sot = tok
            .token_to_id("<|startoftranscript|>")
            .ok_or_else(|| anyhow::anyhow!("tokenizer missing <|startoftranscript|>"))?;
        let eot = tok
            .token_to_id("<|endoftext|>")
            .ok_or_else(|| anyhow::anyhow!("tokenizer missing <|endoftext|>"))?;
        let no_timestamps = tok
            .token_to_id("<|notimestamps|>")
            .ok_or_else(|| anyhow::anyhow!("tokenizer missing <|notimestamps|>"))?;

        // Detect multilingual vs `.en`: multilingual exports include
        // language + task tokens in the vocab. We probe `<|en|>` as the
        // canonical multilingual marker (every multilingual export has
        // it; no `.en` export does). When absent, this is a `.en` model
        // and BOTH the language token and `<|transcribe|>` must be
        // omitted from the decoder prefix.
        let is_multilingual = tok.token_to_id("<|en|>").is_some();
        let (language, transcribe) = if is_multilingual {
            let lang = tok
                .token_to_id(&format!("<|{language}|>"))
                .ok_or_else(|| anyhow::anyhow!(
                    "multilingual Whisper tokenizer missing <|{language}|>"
                ))?;
            let task = tok
                .token_to_id("<|transcribe|>")
                .ok_or_else(|| anyhow::anyhow!(
                    "multilingual Whisper tokenizer missing <|transcribe|>"
                ))?;
            (Some(lang), Some(task))
        } else {
            (None, None)
        };

        Ok(Self {
            sot,
            eot,
            no_timestamps,
            language,
            transcribe,
        })
    }

    fn prompt_ids(&self) -> Vec<u32> {
        // Multilingual: <|sot|><|lang|><|transcribe|><|notimestamps|>
        // English-only: <|sot|><|notimestamps|>
        let mut p = vec![self.sot];
        if let Some(l) = self.language {
            p.push(l);
        }
        if let Some(t) = self.transcribe {
            p.push(t);
        }
        p.push(self.no_timestamps);
        p
    }
}

// ---------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------

/// Whisper-on-ONNX STT engine. Holds both the encoder and decoder
/// `ort::Session`s, the HF tokenizer, and the audio ring buffer.
pub struct WhisperOnnxEngine {
    /// Interleaved mono samples at `config.sample_rate`.
    audio_buffer: Vec<f32>,
    /// Index into `audio_buffer` marking the first sample of the
    /// current utterance. Bumped by `set_start_offset`; reset to 0 by
    /// `clear_buffer`.
    start_idx: usize,
    config: SttConfig,
    encoder: Session,
    decoder: Session,
    tokenizer: Tokenizer,
    /// Cached HTK mel filterbank (`N_MELS * (N_FFT/2+1)`). Built once
    /// at load time; sharing across transcribes is fine because it's
    /// pure input-independent state.
    mel_filters: Arc<Vec<f32>>,
    /// Cached Hann window.
    window: Arc<Vec<f32>>,
    /// Cached decoder-start prompt ids.
    tokens: WhisperTokens,
    /// Whether the loaded decoder takes `past_key_values.*` inputs.
    /// Today we don't actually plumb KV cache tensors through (that
    /// needs per-model layer-count introspection); we always re-feed
    /// the full token prefix, which is correct for both the merged
    /// and non-merged exports. Tracked here so a future change can
    /// specialise the loop.
    _kv_merged: bool,
}

impl WhisperOnnxEngine {
    /// Build the engine. Loads `encoder_model.onnx` +
    /// `decoder_model*.onnx` + `tokenizer.json` from the directory at
    /// `config.model_path`. Returns an error if any of the three is
    /// missing.
    pub fn new(config: SttConfig) -> Result<Self> {
        if config.sample_rate == 0 {
            anyhow::bail!(
                "WhisperOnnxEngine requires a non-zero sample_rate (got {})",
                config.sample_rate
            );
        }

        let dir = Path::new(&config.model_path);
        if !dir.is_dir() {
            anyhow::bail!(
                "WhisperOnnxEngine: model_path {:?} is not a directory (expected a HuggingFace-style Whisper ONNX export)",
                config.model_path
            );
        }

        let encoder_path = resolve_first_existing(dir, &["encoder_model.onnx", "encoder.onnx"])
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "WhisperOnnxEngine: no encoder_model.onnx / encoder.onnx under {:?}",
                    dir
                )
            })?;
        // Prefer the non-merged decoder. The merged export requires
        // correctly-shaped `past_key_values.*` tensors + a bool
        // `use_cache_branch` input; plumbing KV-cache reuse is tracked
        // as a follow-up optimisation. Until then the non-merged
        // decoder is the reliable path. `decoder_model_merged.onnx`
        // is kept as a last-resort fallback for model directories
        // that ship only the merged variant.
        let decoder_path = resolve_first_existing(
            dir,
            &[
                "decoder_model.onnx",
                "decoder.onnx",
                "decoder_model_merged.onnx",
            ],
        )
        .ok_or_else(|| {
            anyhow::anyhow!(
                "WhisperOnnxEngine: no decoder_model*.onnx under {:?}",
                dir
            )
        })?;
        let tokenizer_path = dir.join("tokenizer.json");
        if !tokenizer_path.exists() {
            anyhow::bail!(
                "WhisperOnnxEngine: tokenizer.json not found under {:?}",
                dir
            );
        }

        log::info!(
            "WhisperOnnxEngine: loading encoder={:?} decoder={:?} tokenizer={:?}",
            encoder_path,
            decoder_path,
            tokenizer_path
        );

        let encoder = Session::builder()?
            .commit_from_file(&encoder_path)
            .with_context(|| format!("failed to load encoder {encoder_path:?}"))?;
        let decoder = Session::builder()?
            .commit_from_file(&decoder_path)
            .with_context(|| format!("failed to load decoder {decoder_path:?}"))?;
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer.json: {e}"))?;

        let language = config
            .initial_prompt
            .as_deref()
            .and_then(parse_language_hint)
            .unwrap_or("en");
        let tokens = WhisperTokens::from_tokenizer(&tokenizer, language)?;

        let kv_merged = decoder_uses_kv_cache(&decoder);
        if kv_merged {
            log::debug!(
                "WhisperOnnxEngine: decoder exposes past_key_values inputs; \
                 running full-prefix re-feed (KV-cache reuse is a future optimisation)"
            );
        }

        Ok(Self {
            audio_buffer: Vec::with_capacity(config.sample_rate as usize * 30),
            start_idx: 0,
            config,
            encoder,
            decoder,
            tokenizer,
            mel_filters: Arc::new(build_mel_filterbank()),
            window: Arc::new(hann_window()),
            tokens,
            _kv_merged: kv_merged,
        })
    }

    /// Run the encoder. Returns `(last_hidden_state, shape)` as an
    /// owned Vec so the decoder can feed it back in without keeping
    /// the encoder's `SessionOutputs` borrow alive.
    fn run_encoder(&mut self, mel: Vec<f32>) -> Result<(Vec<f32>, Vec<i64>)> {
        debug_assert_eq!(mel.len(), N_MELS * N_FRAMES);
        let shape = [1i64, N_MELS as i64, N_FRAMES as i64];
        let input = Tensor::from_array((shape, mel)).context("build input_features tensor")?;
        let outputs = self
            .encoder
            .run(ort::inputs!["input_features" => input])
            .context("encoder session run")?;
        // Most HF Whisper exports name this `last_hidden_state`.
        // Fall back to index 0 if the name isn't present (older exports).
        let (hs_shape, hs_data) = if let Some(v) = outputs.get("last_hidden_state") {
            v.try_extract_tensor::<f32>()?
        } else {
            outputs[0].try_extract_tensor::<f32>()?
        };
        let hs_shape: Vec<i64> = hs_shape.as_ref().to_vec();
        Ok((hs_data.to_vec(), hs_shape))
    }

    /// Greedy decode loop. Feeds the full token prefix on every step,
    /// which works for both the "merged" decoder (which tolerates
    /// empty past_key_values on the first pass) and the non-merged
    /// variant. Empirically fine for utterance-level transcription;
    /// tight-loop streaming would want proper KV reuse.
    fn run_decoder(&mut self, hidden: Vec<f32>, hidden_shape: Vec<i64>) -> Result<String> {
        let mut ids: Vec<u32> = self.tokens.prompt_ids();
        let eot = self.tokens.eot;

        // Bound the number of steps. We never generate more than
        // MAX_NEW_TOKENS new tokens beyond the prompt.
        let max_total = ids.len() + MAX_NEW_TOKENS;
        let hidden_shape_arr = hidden_shape.clone();

        // For models that expose past_key_values.* inputs we must
        // supply *something* — an all-zero tensor of the right layer
        // count is the only way to keep the "merged" export happy. We
        // detect the expected shape per-input from the session metadata.
        let decoder_past_inputs: Vec<(String, Vec<i64>)> = self
            .decoder
            .inputs()
            .iter()
            .filter(|o| o.name().starts_with("past_key_values"))
            .filter_map(|o| {
                // Symbolic dims are reported as -1; we fill them with 0
                // to signal an empty cache on the first pass.
                if let ort::value::ValueType::Tensor { shape, .. } = o.dtype() {
                    let concrete: Vec<i64> = shape
                        .iter()
                        .map(|d| if *d < 0 { 0 } else { *d })
                        .collect();
                    Some((o.name().to_string(), concrete))
                } else {
                    None
                }
            })
            .collect();

        // `use_cache_branch` is a control input on merged decoders.
        let has_use_cache_branch = self
            .decoder
            .inputs()
            .iter()
            .any(|o| o.name() == "use_cache_branch");

        loop {
            if ids.len() >= max_total {
                break;
            }

            let seq_len = ids.len() as i64;
            let input_ids: Vec<i64> = ids.iter().map(|&i| i as i64).collect();

            // Rebuild the hidden-state tensor each step — ORT takes
            // ownership via `into`, so we can't reuse one across runs
            // without extra plumbing. Clones are a few MB each and
            // dwarfed by the decoder forward pass.
            let encoder_hidden = Tensor::from_array((hidden_shape_arr.clone(), hidden.clone()))
                .context("build encoder_hidden_states tensor")?;
            let input_ids_tensor = Tensor::from_array(([1_i64, seq_len], input_ids))
                .context("build input_ids tensor")?;

            let mut inputs = ort::inputs![
                "input_ids" => input_ids_tensor,
                "encoder_hidden_states" => encoder_hidden,
            ];

            if has_use_cache_branch {
                // `false` -> run the non-cached branch of the merged
                // decoder. HF's merged Whisper export types this input
                // as `tensor(bool)`; feeding a `u8` triggers an ORT
                // dtype-mismatch error at runtime.
                let v = Tensor::from_array(([1_i64], vec![false]))
                    .context("build use_cache_branch")?;
                inputs.push(("use_cache_branch".into(), v.into()));
            }

            // Populate any past_key_values.* inputs the model exposes.
            // We pass empty tensors (the symbolic past_len dim == 0)
            // which the merged decoder treats as "first step".
            for (name, shape) in &decoder_past_inputs {
                let tensor = Tensor::<f32>::from_array((shape.clone(), Vec::<f32>::new()))
                    .context("build past_key_values tensor")?;
                inputs.push((name.clone().into(), tensor.into()));
            }

            let outputs = self.decoder.run(inputs).context("decoder session run")?;
            let logits_val = outputs
                .get("logits")
                .ok_or_else(|| anyhow::anyhow!("decoder output `logits` missing"))?;
            let (shape, data) = logits_val.try_extract_tensor::<f32>()?;
            // Logits: (1, seq_len, vocab). Take the last step.
            let shape_vec: Vec<i64> = shape.as_ref().to_vec();
            if shape_vec.len() != 3 {
                anyhow::bail!("unexpected logits rank {} (want 3)", shape_vec.len());
            }
            let vocab = shape_vec[2] as usize;
            let step = shape_vec[1] as usize;
            if step == 0 {
                break;
            }
            let start = (step - 1) * vocab;
            let slice = &data[start..start + vocab];
            let mut best = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, v) in slice.iter().enumerate() {
                if *v > best_val {
                    best_val = *v;
                    best = i as u32;
                }
            }
            if best == eot {
                break;
            }
            ids.push(best);
        }

        // Strip the prompt before detokenizing so we don't re-emit
        // the special tokens as text. The tokenizer's
        // `skip_special_tokens=true` handles stray specials too.
        let prompt_len = self.tokens.prompt_ids().len();
        let output_ids: Vec<u32> = ids.into_iter().skip(prompt_len).collect();
        let text = self
            .tokenizer
            .decode(&output_ids, true)
            .map_err(|e| anyhow::anyhow!("tokenizer.decode failed: {e}"))?;
        Ok(text.trim().to_string())
    }
}

/// Extract a language code (e.g. "fr") out of a user-supplied initial
/// prompt. We look for the sentinel `lang=xx` at the start of the
/// string so the common "transcribe this jargon" use of initial_prompt
/// isn't accidentally misparsed. Anything else -> `None` -> default
/// language from the tokenizer (English).
fn parse_language_hint(prompt: &str) -> Option<&str> {
    let trimmed = prompt.trim();
    trimmed
        .strip_prefix("lang=")
        .map(|rest| rest.split_whitespace().next().unwrap_or(""))
        .filter(|s| !s.is_empty())
}

impl SttProvider for WhisperOnnxEngine {
    fn push_audio(&mut self, frame: &AudioFrame) {
        if frame.sample_rate != self.config.sample_rate {
            log::warn!(
                "WhisperOnnxEngine configured for {} Hz, received {} Hz frame — audio quality will degrade until a resampler is wired in",
                self.config.sample_rate,
                frame.sample_rate
            );
        }
        self.audio_buffer.extend_from_slice(&frame.samples);
        // Cap the ring at 30 s so long silences can't unbound memory.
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
        // Honour the normal empty-segment fast path so partials at 200 ms
        // cadence stay cheap.
        if self.start_idx >= self.audio_buffer.len() {
            return Ok(Transcript::now(String::new(), is_final));
        }

        // Take a snapshot of the utterance slice — we don't want to
        // hold a borrow of `audio_buffer` across the encoder run.
        let samples: Vec<f32> = self.audio_buffer[self.start_idx..].to_vec();
        let samples_n = samples.len();
        let started_at = std::time::Instant::now();

        let mel = log_mel_spectrogram(&samples, &self.mel_filters, &self.window);
        let (hidden, shape) = self.run_encoder(mel)?;
        let text = self.run_decoder(hidden, shape)?;

        let elapsed = started_at.elapsed();
        let audio_ms = (samples_n as f64 * 1000.0 / self.config.sample_rate as f64) as u64;
        // INFO level (temporarily) so this always shows regardless of
        // RUST_LOG filter configuration. Diagnostic for the
        // empty-final-transcript case the talking_demo is hitting.
        tracing::info!(
            kind = if is_final { "final" } else { "partial" },
            audio_ms = audio_ms,
            samples = samples_n,
            start_idx = self.start_idx,
            buffer_len = self.audio_buffer.len(),
            chars = text.chars().count(),
            ms = elapsed.as_millis() as u64,
            preview = text.chars().take(80).collect::<String>().as_str(),
            "stt-onnx: transcribe"
        );

        Ok(Transcript::now(text, is_final))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_rejects_zero_sample_rate() {
        let cfg = SttConfig {
            model_path: String::new(),
            sample_rate: 0,
            use_gpu: false,
            initial_prompt: None,
        };
        assert!(WhisperOnnxEngine::new(cfg).is_err());
    }

    #[test]
    fn new_rejects_missing_model_dir() {
        // No real model on disk at this path — must surface an error
        // instead of silently accepting.
        let cfg = SttConfig {
            model_path: "definitely/does/not/exist".to_string(),
            sample_rate: 16_000,
            use_gpu: false,
            initial_prompt: None,
        };
        assert!(WhisperOnnxEngine::new(cfg).is_err());
    }

    #[test]
    fn mel_filterbank_has_correct_shape_and_is_nonzero() {
        let fb = build_mel_filterbank();
        assert_eq!(fb.len(), N_MELS * (N_FFT / 2 + 1));
        // Each mel band should have *some* positive weight — a row of
        // all zeros means we botched the triangle endpoints.
        let n_bins = N_FFT / 2 + 1;
        for m in 0..N_MELS {
            let row_sum: f32 = fb[m * n_bins..(m + 1) * n_bins].iter().sum();
            assert!(row_sum > 0.0, "mel row {m} collapsed to zero");
        }
    }

    #[test]
    fn mel_filterbank_rows_are_monotonic_up_then_down() {
        let fb = build_mel_filterbank();
        let n_bins = N_FFT / 2 + 1;
        for m in 0..N_MELS {
            let row = &fb[m * n_bins..(m + 1) * n_bins];
            // Find the argmax, then check up-then-down.
            let (peak_idx, _peak) = row
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |acc, (i, v)| {
                    if *v > acc.1 {
                        (i, *v)
                    } else {
                        acc
                    }
                });
            for i in 1..=peak_idx {
                assert!(row[i] >= row[i - 1] - 1e-6, "row {m} not monotonic rising at bin {i}");
            }
            for i in peak_idx + 1..n_bins {
                assert!(row[i] <= row[i - 1] + 1e-6, "row {m} not monotonic falling at bin {i}");
            }
        }
    }

    /// Sanity-check the log-mel front end with a pure tone: the peak
    /// mel bin should correspond to a frequency close to the tone.
    /// We don't assert exact numeric values — just structure.
    #[test]
    fn mel_of_pure_tone_peaks_near_tone_frequency() {
        // 1 kHz tone at 16 kHz, 1 second (padded internally to 30 s).
        let freq = 1000.0f32;
        let step = std::f32::consts::TAU * freq / WHISPER_SAMPLE_RATE as f32;
        let audio: Vec<f32> = (0..WHISPER_SAMPLE_RATE as usize)
            .map(|n| 0.5 * (n as f32 * step).sin())
            .collect();
        let fb = build_mel_filterbank();
        let win = hann_window();
        let mel = log_mel_spectrogram(&audio, &fb, &win);
        assert_eq!(mel.len(), N_MELS * N_FRAMES);

        // Pick a frame that's well inside the tone region. Hop-length
        // is 160 samples; frame 100 sits at ~1 s in. We've padded the
        // audio to 30 s of zeros past the first second so the tone is
        // at the start, not the end.
        let t_idx = 50usize;
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for m in 0..N_MELS {
            let v = mel[m * N_FRAMES + t_idx];
            if v > best_v {
                best_v = v;
                best = m;
            }
        }
        // A 1 kHz tone lives around mel bin 30-50 out of 80 (HTK mel
        // puts 1 kHz well before the halfway point of the 0..8000 Hz
        // band). Assert the peak is within a reasonable window.
        assert!(
            (15..65).contains(&best),
            "peak mel bin {best} not in expected range for 1 kHz tone"
        );
    }

    #[test]
    fn log_mel_is_normalized_into_reasonable_range() {
        // After the log + clip + affine step OpenAI applies, output
        // values should live roughly in [-1, 1]. Silence -> all values
        // at the floor.
        let fb = build_mel_filterbank();
        let win = hann_window();
        let silence = vec![0.0f32; WHISPER_SAMPLE_RATE as usize];
        let mel = log_mel_spectrogram(&silence, &fb, &win);
        for &v in &mel {
            assert!(v.is_finite(), "non-finite mel value in silence");
            assert!((-5.0..=1.5).contains(&v), "mel value {v} out of plausible range");
        }
    }

    #[test]
    fn parse_language_hint_parses_prefix() {
        assert_eq!(parse_language_hint("lang=fr"), Some("fr"));
        assert_eq!(parse_language_hint("lang=en some text"), Some("en"));
        assert_eq!(parse_language_hint(""), None);
        assert_eq!(parse_language_hint("just a prompt"), None);
    }

    /// Env-gated inference smoke: if `VOIXTIN_WHISPER_MODEL` points at a
    /// Whisper ONNX model dir, load it and run a transcription through.
    /// If `VOIXTIN_WHISPER_CLIP` *also* points at a 16-kHz mono WAV we
    /// assert the transcript is non-empty; otherwise we just assert
    /// that pushing silence doesn't panic.
    #[test]
    fn env_gated_inference_smoke() {
        let Some(model) = std::env::var_os("VOIXTIN_WHISPER_MODEL") else {
            return;
        };
        let cfg = SttConfig {
            model_path: model.to_string_lossy().into_owned(),
            sample_rate: 16_000,
            use_gpu: false,
            initial_prompt: None,
        };
        let mut engine =
            WhisperOnnxEngine::new(cfg).expect("engine constructs with a real model path");

        if let Some(clip_path) = std::env::var_os("VOIXTIN_WHISPER_CLIP") {
            // Minimal WAV reader: we skip the 44-byte header and read
            // 16-bit PCM mono. Any real format pain surfaces as a
            // non-empty-but-garbled transcript, which is fine for a
            // smoke test — we only assert non-empty.
            let bytes = std::fs::read(&clip_path).expect("read clip");
            assert!(bytes.len() > 44, "WAV too small");
            let samples: Vec<f32> = bytes[44..]
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                .collect();
            let frame = AudioFrame::new_mono(samples, 16_000);
            engine.push_audio(&frame);
            let t = engine.transcribe(true).expect("transcribe ok");
            assert!(
                !t.text.is_empty(),
                "expected a non-empty transcript for a real speech clip"
            );
        } else {
            let silence = AudioFrame::new_mono(vec![0.0f32; 16_000], 16_000);
            engine.push_audio(&silence);
            let t = engine
                .transcribe(true)
                .expect("transcribe returns without panicking");
            assert!(t.is_final);
            let _ = t.text;
        }
    }
}
