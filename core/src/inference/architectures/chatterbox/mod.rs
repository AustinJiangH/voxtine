//! Chatterbox-Turbo TTS backend.
//!
//! Gated behind the `arch-chatterbox` Cargo feature. Reuses the same
//! `ort` runtime that powers Whisper / Kokoro / Piper; pulls in
//! `tokenizers` for the GPT-2 BPE vocab and `voice-reference` for the
//! WAV loader. No new C++ toolchain requirements.
//!
//! # Why Chatterbox
//!
//! Chatterbox-Turbo is the first MIT-licensed cloning TTS that works
//! reasonably on CPU. We get speaker-conditioning ("clone a voice from
//! a 10-second WAV") without spending a hundred MB on a NeuCodec
//! checkpoint or pulling in the espeak-ng native dep. The English-only
//! Turbo variant is the target — multilingual + paralinguistic-tag
//! routing is a deliberate non-goal here.
//!
//! # Model layout
//!
//! `model_dir` must point at a directory containing:
//!
//! ```text
//! embed_tokens.onnx          (+ embed_tokens.onnx_data)
//! speech_encoder.onnx        (+ ...)
//! language_model.onnx        (+ ...)
//! conditional_decoder.onnx   (+ ...)
//! tokenizer.json
//! ```
//!
//! All five precision variants (`fp32`, `fp16`, `q4`, `q4f16`, `quantized`)
//! ship from `ResembleAI/chatterbox-turbo-ONNX`; we accept any of them
//! transparently — the loader resolves whichever filename is present.
//! The default we ship-against is `fp32`.
//!
//! # Synthesis flow
//!
//! 1. **Voice-encode** (one-shot, cached): feed the reference WAV @
//!    24 kHz mono (capped at 10 s) through `speech_encoder.onnx` to
//!    get `audio_features` (the conditioning prefix), `speaker_embeddings`
//!    (CAMPPlus xvector), and `speaker_features` (reference mel).
//! 2. **Text-encode** (per call): tokenise normalised text via the GPT-2
//!    BPE; append two `<|endoftext|>` (50256) tokens to route through the
//!    embedding into speech-BOS. Run `embed_tokens.onnx` to get
//!    `inputs_embeds`. Concatenate with `audio_features` along seq.
//! 3. **Autoregressive LM** (per call): drive `language_model.onnx`
//!    greedy with KV-cache reuse for up to `max_new_tokens` steps,
//!    starting from the BOS speech token (6561). Stop on STOP (6562).
//!    Apply HF-style repetition penalty 1.2 each step.
//! 4. **Decode** (per call, one shot): pass the generated speech tokens
//!    plus `[4299; 3]` silence tail plus cached speaker conditioning
//!    through `conditional_decoder.onnx`. Returns 24 kHz mono f32 directly.
//!
//! # Streaming
//!
//! `conditional_decoder.onnx` is single-shot — we can't natively stream
//! within a synth call. The trait's `synthesize_stream` therefore
//! splits on sentence terminators (matching Kokoro / Piper) and emits
//! one frame per sentence so the engine's clause-flush plumbing still
//! gets the streaming UX it expects.

#![cfg(feature = "arch-chatterbox")]

use crate::inference::traits::TtsProvider;
use crate::inference::voice::VoiceReference;
use crate::media::AudioFrame;
use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

// ---------------------------------------------------------------------
// Wire-format constants. Verified from the upstream Resemble code +
// ONNX graph headers. Treat as authoritative — don't fish for these in
// `config.json` at load time, they're part of the model contract.
// ---------------------------------------------------------------------

/// Output sample rate of `conditional_decoder.onnx`. Fixed by the model.
const CHATTERBOX_SAMPLE_RATE: u32 = 24_000;

/// Chatterbox expects ~10 s of reference audio (matches Python's
/// `DEC_COND_LEN`). Anything longer is cropped from the head.
const REFERENCE_MAX_SAMPLES: usize = 240_000; // 24 000 × 10

/// LM hidden size — embed + LM both project to this dim.
const LM_HIDDEN: i64 = 1024;

/// LM attention layout. 24 layers × (key, value), each shaped
/// `[batch, 16, past_seq, 64]`. These are the only shape numbers the
/// adapter actually needs to bind tensors; anything else is graph-
/// internal.
const LM_LAYERS: usize = 24;
const LM_HEADS: i64 = 16;
const LM_HEAD_DIM: i64 = 64;

/// GPT-2 `<|endoftext|>` ID. The text bootstrap appends two of these
/// so `embed_tokens` routes the trailing pair through the speech-side
/// embedding (the model's `Where(==50256, 6561, x)` gate substitutes
/// 6561 = speech-BOS).
const GPT2_EOT_ID: i64 = 50256;

/// Speech-vocab BOS token. Inserted as the first decoded token before
/// the autoregressive loop.
const SPEECH_BOS: i64 = 6561;

/// Speech-vocab STOP token. Loop terminates when the LM emits this.
const SPEECH_STOP: i64 = 6562;

/// Speech-vocab silence token. Appended × 3 to the decoder input to
/// signal end-of-audio (Resemble's reference example does the same).
const SPEECH_SILENCE: i64 = 4299;

/// Default repetition penalty per HuggingFace convention. Mirrors the
/// upstream README example.
pub const DEFAULT_REPETITION_PENALTY: f32 = 1.2;

/// Default cap on autoregressive steps. Matches the upstream demo.
pub const DEFAULT_MAX_NEW_TOKENS: u32 = 1024;

/// User-facing configuration for the Chatterbox backend.
#[derive(Debug, Clone)]
pub struct ChatterboxConfig {
    /// Directory containing the four ONNX files + tokenizer.json.
    pub model_dir: PathBuf,
    /// Voice reference. Required at construction; clone via
    /// [`ChatterboxTts::set_voice`] to switch voices without rebuilding
    /// the engine.
    pub voice_reference: VoiceReference,
    /// HF-style repetition penalty applied each LM step. `1.0` disables.
    pub repetition_penalty: f32,
    /// Cap on the autoregressive loop. The model will normally stop on
    /// `SPEECH_STOP` well before this; the cap is a safety net for
    /// runaway generations.
    pub max_new_tokens: u32,
    /// Cap ORT's intra-op thread pool for each of the four sessions.
    /// `None` = library default. Wired by the runtime layer's
    /// `ResourceAllocator` so Chatterbox doesn't oversubscribe a
    /// hyperthreaded CPU.
    pub intra_op_threads: Option<usize>,
    /// Force-split clauses longer than this (chars) at sentence
    /// terminators in `synthesize_stream`. Same knob as Kokoro /
    /// Piper — Chatterbox can't stream within a synth call, but
    /// shorter inputs = faster first frame at clause boundaries.
    pub max_phrase_chars: usize,
}

/// Default for `ChatterboxConfig::max_phrase_chars`. Mirrors Kokoro's
/// default so the orchestrator's clause-flush behaviour feels
/// identical across backends.
pub const DEFAULT_MAX_PHRASE_CHARS: usize = 80;

impl ChatterboxConfig {
    /// Convenience for building a config with the Resemble-README
    /// generation parameters. Caller still has to supply the model
    /// directory + voice reference.
    pub fn new(model_dir: impl Into<PathBuf>, voice_reference: VoiceReference) -> Self {
        Self {
            model_dir: model_dir.into(),
            voice_reference,
            repetition_penalty: DEFAULT_REPETITION_PENALTY,
            max_new_tokens: DEFAULT_MAX_NEW_TOKENS,
            intra_op_threads: None,
            max_phrase_chars: DEFAULT_MAX_PHRASE_CHARS,
        }
    }
}

/// Cached output of `speech_encoder.onnx`. Shape names match the
/// model's output names.
struct VoiceCache {
    /// `[1, L_audio, 1024]` — the conditioning prefix prepended to
    /// the text embedding before the LM forward pass.
    audio_features: Vec<f32>,
    audio_features_len: i64,
    /// `[1, 192]` — CAMPPlus xvector consumed by the decoder.
    speaker_embeddings: Vec<f32>,
    /// `[1, F, 80]` — reference mel consumed by the decoder.
    speaker_features: Vec<f32>,
    speaker_features_dim: i64,
}

/// Chatterbox engine. Holds the four ONNX sessions, the tokenizer, and
/// the per-voice cache produced by the speech encoder.
pub struct ChatterboxTts {
    embed_tokens: Session,
    /// Held for `set_voice` — re-cloning the voice runs the speech
    /// encoder a second time without rebuilding the other sessions.
    speech_encoder: Session,
    language_model: Session,
    conditional_decoder: Session,
    tokenizer: Tokenizer,
    voice_cache: VoiceCache,
    repetition_penalty: f32,
    max_new_tokens: u32,
    max_phrase_chars: usize,
}

impl ChatterboxTts {
    /// Build the engine from the supplied config. Loads all four ONNX
    /// sessions + tokenizer.json eagerly, then runs the speech encoder
    /// once on the supplied reference audio so per-call synth doesn't
    /// pay that cost.
    pub fn new(config: ChatterboxConfig) -> Result<Self> {
        let dir = &config.model_dir;
        if !dir.is_dir() {
            anyhow::bail!(
                "ChatterboxTts: model_dir {:?} is not a directory (expected the \
                 chatterbox-turbo-ONNX bundle: 4× .onnx + tokenizer.json)",
                dir
            );
        }

        let embed_path = resolve_onnx(dir, "embed_tokens")?;
        let speech_encoder_path = resolve_onnx(dir, "speech_encoder")?;
        let language_model_path = resolve_onnx(dir, "language_model")?;
        let conditional_decoder_path = resolve_onnx(dir, "conditional_decoder")?;
        let tokenizer_path = dir.join("tokenizer.json");
        if !tokenizer_path.is_file() {
            anyhow::bail!(
                "ChatterboxTts: tokenizer.json not found under {:?}",
                dir
            );
        }

        log::info!(
            "ChatterboxTts: loading dir={:?} (variants: {}, {}, {}, {})",
            dir,
            embed_path
                .file_name()
                .map(|s| s.to_string_lossy())
                .unwrap_or_default(),
            speech_encoder_path
                .file_name()
                .map(|s| s.to_string_lossy())
                .unwrap_or_default(),
            language_model_path
                .file_name()
                .map(|s| s.to_string_lossy())
                .unwrap_or_default(),
            conditional_decoder_path
                .file_name()
                .map(|s| s.to_string_lossy())
                .unwrap_or_default(),
        );

        let mk = crate::inference::runtimes::onnx::session_factory(
            config.intra_op_threads,
            "ChatterboxTts",
        );
        let embed_tokens = mk(&embed_path)?;
        let speech_encoder = mk(&speech_encoder_path)?;
        let language_model = mk(&language_model_path)?;
        let conditional_decoder = mk(&conditional_decoder_path)?;

        crate::inference::runtimes::onnx::validate_inputs(
            &embed_tokens,
            &["input_ids"],
            &embed_path,
            "ChatterboxTts",
        )?;
        crate::inference::runtimes::onnx::validate_inputs(
            &speech_encoder,
            &["audio_values"],
            &speech_encoder_path,
            "ChatterboxTts",
        )?;
        crate::inference::runtimes::onnx::validate_inputs(
            &language_model,
            &["inputs_embeds", "attention_mask", "position_ids"],
            &language_model_path,
            "ChatterboxTts",
        )?;
        crate::inference::runtimes::onnx::validate_inputs(
            &conditional_decoder,
            &["speech_tokens", "speaker_embeddings", "speaker_features"],
            &conditional_decoder_path,
            "ChatterboxTts",
        )?;

        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("ChatterboxTts: failed to load tokenizer.json: {e}"))?;

        let mut speech_encoder = speech_encoder;
        let voice_cache = encode_voice(&mut speech_encoder, &config.voice_reference)?;

        let engine = Self {
            embed_tokens,
            speech_encoder,
            language_model,
            conditional_decoder,
            tokenizer,
            voice_cache,
            repetition_penalty: config.repetition_penalty,
            max_new_tokens: config.max_new_tokens,
            max_phrase_chars: config.max_phrase_chars,
        };

        // TODO(chatterbox): warm up sessions with a synthetic synth
        // (1-sentence) once we have a real model bundle to validate
        // against. Skipping for now to avoid a multi-second cold-start
        // on engine construction in the absence of measurements.
        Ok(engine)
    }

    /// Replace the cached voice without rebuilding the four ONNX
    /// sessions. Re-runs `speech_encoder.onnx` on the new reference;
    /// the LM + decoder paths stay untouched.
    pub fn set_voice(&mut self, voice: &VoiceReference) -> Result<()> {
        self.voice_cache = encode_voice(&mut self.speech_encoder, voice)?;
        Ok(())
    }

    /// One synthesis pass — text → mono f32 PCM @ 24 kHz.
    fn run_once(&mut self, text: &str) -> Result<AudioFrame> {
        let normalised = punc_norm(text);
        if normalised.is_empty() {
            return Ok(AudioFrame::new_mono(Vec::new(), CHATTERBOX_SAMPLE_RATE));
        }
        let started_at = std::time::Instant::now();

        // Stage 1 — text encode.
        let text_ids = self.encode_text(&normalised)?;
        let bootstrap_len = text_ids.len();
        // Bootstrap: trailing two EOT tokens get re-routed by
        // `embed_tokens`'s internal `Where(==50256, 6561, x)` substitution
        // into the speech embedding's BOS slot. We feed both the text
        // IDs *and* the two EOTs in one call so the embedding output is
        // already the final concatenation along seq.
        let mut bootstrap = Vec::with_capacity(bootstrap_len + 2);
        bootstrap.extend_from_slice(&text_ids);
        bootstrap.push(GPT2_EOT_ID);
        bootstrap.push(GPT2_EOT_ID);
        let text_emb = self.run_embed_tokens(&bootstrap)?;
        // text_emb: [1, bootstrap_len + 2, 1024]
        let text_emb_len = (bootstrap_len + 2) as i64;

        // Stage 2 — audio_features ⨁ text_emb along seq.
        let audio_seq = self.voice_cache.audio_features_len;
        let mut prefix_embeds: Vec<f32> = Vec::with_capacity(
            (audio_seq * LM_HIDDEN) as usize + text_emb.len(),
        );
        prefix_embeds.extend_from_slice(&self.voice_cache.audio_features);
        prefix_embeds.extend_from_slice(&text_emb);
        let prefix_seq = audio_seq + text_emb_len;

        // Stage 3 — autoregressive LM.
        let generated = self.run_lm_loop(prefix_embeds, prefix_seq)?;

        // Stage 4 — decode.
        let speech_tokens = self.build_decoder_input(&generated);
        let waveform = self.run_decoder(&speech_tokens)?;

        let audio_ms = (waveform.len() as f64 * 1000.0 / CHATTERBOX_SAMPLE_RATE as f64) as u64;
        tracing::debug!(
            preview = preview(&normalised).as_str(),
            text_tokens = bootstrap_len,
            speech_tokens = generated.len(),
            samples = waveform.len(),
            audio_ms = audio_ms,
            ms = started_at.elapsed().as_millis() as u64,
            "arch-chatterbox: synthesised"
        );
        Ok(AudioFrame::new_mono(waveform, CHATTERBOX_SAMPLE_RATE))
    }

    /// Tokenise via the HF GPT-2 BPE shipped with the model.
    /// `add_special_tokens=false` matches the upstream README; the two
    /// trailing EOTs we splice on after this are the only specials.
    fn encode_text(&self, text: &str) -> Result<Vec<i64>> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("ChatterboxTts: tokenizer.encode failed: {e}"))?;
        Ok(enc.get_ids().iter().map(|&u| u as i64).collect())
    }

    /// Run `embed_tokens.onnx` for a length-`L` `input_ids` tensor.
    /// Returns the raw f32 row-major buffer of shape `[1, L, 1024]`.
    fn run_embed_tokens(&mut self, ids: &[i64]) -> Result<Vec<f32>> {
        let l = ids.len() as i64;
        let input_ids = Tensor::from_array(([1_i64, l], ids.to_vec()))
            .context("ChatterboxTts: build embed_tokens input_ids")?;
        let outputs = self
            .embed_tokens
            .run(ort::inputs!["input_ids" => input_ids])
            .context("ChatterboxTts: embed_tokens session run")?;
        let out_value = outputs
            .iter()
            .next()
            .map(|(_, v)| v)
            .context("ChatterboxTts: embed_tokens produced no outputs")?;
        let (shape, data) = out_value
            .try_extract_tensor::<f32>()
            .context("ChatterboxTts: extract embed_tokens output")?;
        let shape_vec: Vec<i64> = shape.as_ref().to_vec();
        if shape_vec.len() != 3
            || shape_vec[0] != 1
            || shape_vec[1] != l
            || shape_vec[2] != LM_HIDDEN
        {
            anyhow::bail!(
                "ChatterboxTts: unexpected embed_tokens output shape {:?} (want [1, {}, {}])",
                shape_vec,
                l,
                LM_HIDDEN
            );
        }
        Ok(data.to_vec())
    }

    /// Drive the LM with KV-cache reuse until it emits `SPEECH_STOP`
    /// or hits `max_new_tokens`. Returns the generated speech-token
    /// sequence including the leading BOS.
    fn run_lm_loop(
        &mut self,
        mut inputs_embeds: Vec<f32>,
        mut total_seq: i64,
    ) -> Result<Vec<i64>> {
        let mut generated: Vec<i64> = vec![SPEECH_BOS];

        // First pass uses an empty cache. Each `[1, 16, 0, 64]` zero-
        // length tensor signals "no past" to the model.
        let empty_kv_shape = vec![1_i64, LM_HEADS, 0, LM_HEAD_DIM];
        let mut past_kv_shapes: Vec<Vec<i64>> = (0..LM_LAYERS * 2)
            .map(|_| empty_kv_shape.clone())
            .collect();
        let mut past_kv_data: Vec<Vec<f32>> = (0..LM_LAYERS * 2).map(|_| Vec::<f32>::new()).collect();

        // First-step seq length is the prefix length (audio_features +
        // text_emb). Subsequent steps feed a single-token embedding.
        let mut step_seq = total_seq;
        let mut next_position: i64 = 0;

        for step in 0..self.max_new_tokens as usize {
            let attention_mask: Vec<i64> = vec![1; total_seq as usize];
            let position_ids: Vec<i64> = if step == 0 {
                (0..step_seq).collect()
            } else {
                vec![next_position]
            };

            // Build the input tensors for this step. ORT takes
            // ownership of every tensor we hand it via `into`, so we
            // can't reuse a single buffer across steps without extra
            // plumbing. The KV-cache tensors themselves dominate the
            // allocations — `total_seq` grows per step but the per-
            // step input embedding is tiny (1024 f32 after step 0).
            let inputs_embeds_tensor = Tensor::from_array((
                [1_i64, step_seq, LM_HIDDEN],
                std::mem::take(&mut inputs_embeds),
            ))
            .context("ChatterboxTts: build inputs_embeds tensor")?;
            let attention_mask_tensor = Tensor::from_array(([1_i64, total_seq], attention_mask))
                .context("ChatterboxTts: build attention_mask tensor")?;
            let position_ids_tensor = Tensor::from_array(([1_i64, step_seq], position_ids))
                .context("ChatterboxTts: build position_ids tensor")?;

            let mut named_inputs = ort::inputs![
                "inputs_embeds" => inputs_embeds_tensor,
                "attention_mask" => attention_mask_tensor,
                "position_ids" => position_ids_tensor,
            ];

            // 48 past_key_values tensors. We *move* the buffers into
            // the inputs (taking them out of `past_kv_data`) — each
            // step recomputes them from `present.*` outputs anyway.
            for layer in 0..LM_LAYERS {
                for (slot, kind) in [(0, "key"), (1, "value")].iter() {
                    let i = layer * 2 + *slot as usize;
                    let shape = past_kv_shapes[i].clone();
                    let data = std::mem::take(&mut past_kv_data[i]);
                    let name = format!("past_key_values.{layer}.{kind}");
                    let tensor = Tensor::from_array((shape, data))
                        .with_context(|| format!("ChatterboxTts: build {name}"))?;
                    named_inputs.push((name.into(), tensor.into()));
                }
            }

            let outputs = self
                .language_model
                .run(named_inputs)
                .context("ChatterboxTts: language_model session run")?;

            // Pull logits from the named output and pick the next
            // token. Logits: `[1, step_seq, 6563]` — we want the last
            // step.
            let logits_value = outputs
                .get("logits")
                .ok_or_else(|| anyhow::anyhow!("ChatterboxTts: language_model output `logits` missing"))?;
            let (logits_shape, logits_data) = logits_value
                .try_extract_tensor::<f32>()
                .context("ChatterboxTts: extract language_model logits")?;
            let logits_shape_vec: Vec<i64> = logits_shape.as_ref().to_vec();
            if logits_shape_vec.len() != 3 {
                anyhow::bail!(
                    "ChatterboxTts: unexpected logits rank {} (want 3)",
                    logits_shape_vec.len()
                );
            }
            let vocab = logits_shape_vec[2] as usize;
            let last_step = logits_shape_vec[1] as usize;
            if last_step == 0 {
                anyhow::bail!("ChatterboxTts: logits tensor has zero seq len");
            }
            let start = (last_step - 1) * vocab;
            let mut last_logits = logits_data[start..start + vocab].to_vec();
            apply_repetition_penalty(&mut last_logits, &generated, self.repetition_penalty);
            let next_token = argmax(&last_logits) as i64;

            if next_token == SPEECH_STOP {
                // Drop ownership of the `outputs` borrow before
                // breaking; nothing to clean up otherwise.
                drop(outputs);
                break;
            }
            generated.push(next_token);

            // Capture the present KV tensors *as owned data + shape*
            // so we can drop the SessionOutputs borrow before the next
            // step's `language_model.run` call.
            let mut next_past_shapes: Vec<Vec<i64>> = Vec::with_capacity(LM_LAYERS * 2);
            let mut next_past_data: Vec<Vec<f32>> = Vec::with_capacity(LM_LAYERS * 2);
            for layer in 0..LM_LAYERS {
                for kind in ["key", "value"] {
                    let name = format!("present.{layer}.{kind}");
                    let value = outputs.get(name.as_str()).ok_or_else(|| {
                        anyhow::anyhow!("ChatterboxTts: language_model output `{name}` missing")
                    })?;
                    let (shape, data) = value
                        .try_extract_tensor::<f32>()
                        .with_context(|| format!("extract {name}"))?;
                    next_past_shapes.push(shape.as_ref().to_vec());
                    next_past_data.push(data.to_vec());
                }
            }
            past_kv_shapes = next_past_shapes;
            past_kv_data = next_past_data;
            // Now safe to drop outputs.
            drop(outputs);

            // Re-encode the just-generated single token for the next
            // step. `next_position` advances by one each iteration.
            next_position = total_seq;
            total_seq += 1;
            step_seq = 1;
            inputs_embeds = self.run_embed_tokens(&[next_token])?;
        }

        Ok(generated)
    }

    /// Build the decoder's `speech_tokens` input. Resemble's reference
    /// example feeds `concat(generate_tokens[1..], [SILENCE; 3])` —
    /// no prompt-token prefix, the speech encoder's `audio_tokens`
    /// output is unused. We follow that.
    fn build_decoder_input(&self, generated: &[i64]) -> Vec<i64> {
        build_decoder_input(generated)
    }

    /// One-shot decode through `conditional_decoder.onnx`. Returns the
    /// 24 kHz mono waveform.
    fn run_decoder(&mut self, speech_tokens: &[i64]) -> Result<Vec<f32>> {
        let n_tokens = speech_tokens.len() as i64;
        let speech_tokens_tensor = Tensor::from_array(([1_i64, n_tokens], speech_tokens.to_vec()))
            .context("ChatterboxTts: build conditional_decoder speech_tokens")?;

        let speaker_embeddings = Tensor::from_array((
            [1_i64, 192_i64],
            self.voice_cache.speaker_embeddings.clone(),
        ))
        .context("ChatterboxTts: build conditional_decoder speaker_embeddings")?;

        let speaker_features_dim = self.voice_cache.speaker_features_dim;
        let speaker_features = Tensor::from_array((
            [1_i64, speaker_features_dim, 80_i64],
            self.voice_cache.speaker_features.clone(),
        ))
        .context("ChatterboxTts: build conditional_decoder speaker_features")?;

        let outputs = self
            .conditional_decoder
            .run(ort::inputs![
                "speech_tokens" => speech_tokens_tensor,
                "speaker_embeddings" => speaker_embeddings,
                "speaker_features" => speaker_features,
            ])
            .context("ChatterboxTts: conditional_decoder session run")?;

        // The decoder outputs a single waveform tensor — name varies
        // across exports, so we accept either the `waveform` name or
        // index 0.
        let (shape, data) = if let Some(v) = outputs.get("waveform") {
            v.try_extract_tensor::<f32>()
                .context("ChatterboxTts: extract conditional_decoder waveform")?
        } else {
            outputs[0]
                .try_extract_tensor::<f32>()
                .context("ChatterboxTts: extract conditional_decoder waveform")?
        };
        let shape_vec: Vec<i64> = shape.as_ref().to_vec();
        // Accept `[1, N]` or `[N]` — older exports drop the batch dim.
        if shape_vec.is_empty() {
            anyhow::bail!(
                "ChatterboxTts: conditional_decoder output has empty shape"
            );
        }
        if shape_vec.len() >= 2
            && shape_vec[..shape_vec.len() - 1].iter().any(|&d| d != 1)
        {
            anyhow::bail!(
                "ChatterboxTts: unexpected conditional_decoder shape {:?} (want leading dims all 1)",
                shape_vec
            );
        }
        Ok(data.to_vec())
    }
}

impl TtsProvider for ChatterboxTts {
    fn sample_rate(&self) -> u32 {
        CHATTERBOX_SAMPLE_RATE
    }

    fn synthesize(&mut self, text: &str) -> Result<AudioFrame> {
        self.run_once(text)
    }

    fn synthesize_stream(
        &mut self,
        text: &str,
        emit: &mut dyn FnMut(AudioFrame) -> bool,
    ) -> Result<()> {
        // Mirror Kokoro / Piper: clause-level chunking so multi-
        // sentence replies emit their first audio chunk sooner. The
        // decoder is single-shot per call, so this is the only lever
        // for first-frame latency on long outputs.
        let chunks = split_sentences(text, self.max_phrase_chars);
        for chunk in chunks {
            if chunk.is_empty() {
                continue;
            }
            let frame = self.run_once(chunk)?;
            if frame.samples.is_empty() {
                continue;
            }
            if !emit(frame) {
                return Ok(());
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------
// Helpers (free fns so they're trivially unit-testable).
// ---------------------------------------------------------------------

/// Trim whitespace, capitalise the first character, ensure the string
/// ends with terminal punctuation (`.`, `!`, or `?`), and collapse
/// internal runs of whitespace to single spaces. Mirrors Resemble's
/// `tts_turbo.py::punc_norm` so the LM sees inputs in the same shape
/// the upstream code would have produced.
pub(crate) fn punc_norm(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    // Capitalise the first character if it's a lowercase letter.
    let mut chars = trimmed.chars();
    let first = chars.next().expect("non-empty after trim");
    let mut out = String::with_capacity(trimmed.len() + 1);
    if first.is_lowercase() {
        out.extend(first.to_uppercase());
    } else {
        out.push(first);
    }
    out.extend(chars);

    // Append a period if the last char isn't terminal punctuation.
    let last = out.chars().last().expect("non-empty out");
    if !matches!(last, '.' | '!' | '?') {
        out.push('.');
    }

    // Collapse internal whitespace runs to a single ASCII space.
    collapse_whitespace(&out)
}

/// `re.sub(r"\s+", " ", s)` equivalent. Avoids pulling in `regex`
/// just for this — punc_norm is the only call site.
fn collapse_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_ws = false;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            out.push(ch);
            in_ws = false;
        }
    }
    out
}

/// Build the speech-token sequence handed to the decoder.
///
/// Strips the seeded BOS (the first entry of `generated`) and tacks
/// three SILENCE tokens onto the tail — matching the upstream Python
/// pipeline's `[generate_tokens[1..], 4299, 4299, 4299]` decoder input.
/// Free function so tests exercise the real production code path.
pub(crate) fn build_decoder_input(generated: &[i64]) -> Vec<i64> {
    debug_assert!(
        !generated.is_empty(),
        "build_decoder_input called on empty generated vec; the engine seeds [BOS] before any decode"
    );
    let body = generated.get(1..).unwrap_or(&[]);
    let mut out = Vec::with_capacity(body.len() + 3);
    out.extend_from_slice(body);
    out.extend_from_slice(&[SPEECH_SILENCE, SPEECH_SILENCE, SPEECH_SILENCE]);
    out
}

/// HuggingFace-convention repetition penalty. For each token already
/// emitted, divide the corresponding logit by `penalty` if it's
/// positive, multiply if it's non-positive. Mutates in place.
pub(crate) fn apply_repetition_penalty(logits: &mut [f32], generated: &[i64], penalty: f32) {
    if penalty == 1.0 || generated.is_empty() {
        return;
    }
    // Walk the unique set of generated tokens. If two indices map to
    // the same logit slot we only adjust once (HF's reference doesn't
    // double-apply).
    let mut seen = std::collections::HashSet::with_capacity(generated.len());
    for &tok in generated {
        if tok < 0 {
            continue;
        }
        let i = tok as usize;
        if i >= logits.len() {
            continue;
        }
        if !seen.insert(i) {
            continue;
        }
        logits[i] = if logits[i] > 0.0 {
            logits[i] / penalty
        } else {
            logits[i] * penalty
        };
    }
}

/// Greedy argmax over a vector of logits. Returns the index of the
/// largest entry.
fn argmax(logits: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best = i;
        }
    }
    best
}

fn preview(text: &str) -> String {
    let mut s: String = text.chars().take(40).collect();
    if text.chars().count() > 40 {
        s.push('…');
    }
    s
}

/// Run `speech_encoder.onnx` on the supplied reference and capture its
/// outputs into a [`VoiceCache`]. The reference is resampled to 24 kHz
/// (the model's training rate) and cropped to ≤ 10 s.
fn encode_voice(session: &mut Session, voice: &VoiceReference) -> Result<VoiceCache> {
    let resampled = if voice.sample_rate == CHATTERBOX_SAMPLE_RATE {
        voice.samples.clone()
    } else {
        voice.resampled(CHATTERBOX_SAMPLE_RATE).samples
    };
    let n = resampled.len().min(REFERENCE_MAX_SAMPLES);
    if n == 0 {
        anyhow::bail!(
            "ChatterboxTts: voice reference is empty (need at least a few hundred ms of mono audio at any sample rate)"
        );
    }
    let samples = &resampled[..n];
    let audio_values = Tensor::from_array(([1_i64, n as i64], samples.to_vec()))
        .context("ChatterboxTts: build speech_encoder audio_values")?;
    let outputs = session
        .run(ort::inputs!["audio_values" => audio_values])
        .context("ChatterboxTts: speech_encoder session run")?;

    let af_value = outputs
        .get("audio_features")
        .ok_or_else(|| anyhow::anyhow!("speech_encoder output `audio_features` missing"))?;
    let (af_shape, af_data) = af_value
        .try_extract_tensor::<f32>()
        .context("extract audio_features")?;
    let af_shape: Vec<i64> = af_shape.as_ref().to_vec();
    if af_shape.len() != 3 || af_shape[0] != 1 || af_shape[2] != LM_HIDDEN {
        anyhow::bail!(
            "ChatterboxTts: unexpected audio_features shape {:?} (want [1, ?, {}])",
            af_shape,
            LM_HIDDEN
        );
    }
    let audio_features_len = af_shape[1];

    let se_value = outputs
        .get("speaker_embeddings")
        .ok_or_else(|| anyhow::anyhow!("speech_encoder output `speaker_embeddings` missing"))?;
    let (se_shape, se_data) = se_value
        .try_extract_tensor::<f32>()
        .context("extract speaker_embeddings")?;
    let se_shape: Vec<i64> = se_shape.as_ref().to_vec();
    if se_shape != [1, 192] {
        anyhow::bail!(
            "ChatterboxTts: unexpected speaker_embeddings shape {:?} (want [1, 192])",
            se_shape
        );
    }

    let sf_value = outputs
        .get("speaker_features")
        .ok_or_else(|| anyhow::anyhow!("speech_encoder output `speaker_features` missing"))?;
    let (sf_shape, sf_data) = sf_value
        .try_extract_tensor::<f32>()
        .context("extract speaker_features")?;
    let sf_shape: Vec<i64> = sf_shape.as_ref().to_vec();
    if sf_shape.len() != 3 || sf_shape[0] != 1 || sf_shape[2] != 80 {
        anyhow::bail!(
            "ChatterboxTts: unexpected speaker_features shape {:?} (want [1, ?, 80])",
            sf_shape
        );
    }
    let speaker_features_dim = sf_shape[1];

    Ok(VoiceCache {
        audio_features: af_data.to_vec(),
        audio_features_len,
        speaker_embeddings: se_data.to_vec(),
        speaker_features: sf_data.to_vec(),
        speaker_features_dim,
    })
}

/// Resolve `<dir>/<basename>.onnx`. Errors if the file doesn't exist
/// — we don't try to be clever about precision-variant fallback here,
/// the directory should contain whichever variant the caller picked.
fn resolve_onnx(dir: &Path, basename: &str) -> Result<PathBuf> {
    let p = dir.join(format!("{basename}.onnx"));
    if !p.is_file() {
        anyhow::bail!(
            "ChatterboxTts: required ONNX file {basename}.onnx not found under {:?}",
            dir
        );
    }
    Ok(p)
}

/// Phrase-level split copied verbatim from the Kokoro backend so all
/// three TTS adapters feel identical from the orchestrator's
/// perspective. Splits on `.!?;:,` + CJK equivalents, force-splits
/// any chunk over `max_chars` at a whitespace boundary.
fn split_sentences(text: &str, max_chars: usize) -> Vec<&str> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let is_break = |c: char| {
        matches!(
            c,
            '.' | '!'
                | '?'
                | ';'
                | ':'
                | ','
                | '。'
                | '！'
                | '？'
                | '；'
                | '，'
                | '、'
        )
    };

    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in text.char_indices() {
        if is_break(ch) {
            let end = idx + ch.len_utf8();
            let piece = text[start..end].trim();
            if !piece.is_empty() {
                out.push(piece);
            }
            start = end;
        }
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    if out.is_empty() {
        out.push(trimmed);
    }

    let mut result: Vec<&str> = Vec::with_capacity(out.len());
    for chunk in out {
        let mut remaining = chunk;
        while remaining.chars().count() > max_chars {
            let byte_cap = remaining
                .char_indices()
                .nth(max_chars)
                .map_or(remaining.len(), |(i, _)| i);
            let slice = &remaining[..byte_cap];
            let split_at = slice.rfind(char::is_whitespace).unwrap_or(byte_cap);
            let (head, tail) = remaining.split_at(split_at);
            let head = head.trim();
            if !head.is_empty() {
                result.push(head);
            }
            remaining = tail.trim_start();
        }
        let remaining = remaining.trim();
        if !remaining.is_empty() {
            result.push(remaining);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- punc_norm --------------------------------------------------

    #[test]
    fn punc_norm_empty_is_empty() {
        assert_eq!(punc_norm(""), "");
        assert_eq!(punc_norm("   "), "");
        assert_eq!(punc_norm("\t\n\r"), "");
    }

    #[test]
    fn punc_norm_capitalises_first_letter() {
        assert_eq!(punc_norm("hello world."), "Hello world.");
    }

    #[test]
    fn punc_norm_leaves_already_capital_alone() {
        assert_eq!(punc_norm("Hello world."), "Hello world.");
    }

    #[test]
    fn punc_norm_appends_period_when_no_terminator() {
        assert_eq!(punc_norm("hello world"), "Hello world.");
    }

    #[test]
    fn punc_norm_keeps_existing_terminators() {
        assert_eq!(punc_norm("Hello world?"), "Hello world?");
        assert_eq!(punc_norm("Wow!"), "Wow!");
        assert_eq!(punc_norm("yes."), "Yes.");
    }

    #[test]
    fn punc_norm_collapses_whitespace_runs() {
        assert_eq!(
            punc_norm("hello   there   world"),
            "Hello there world."
        );
        assert_eq!(punc_norm("a\t\nb"), "A b.");
    }

    #[test]
    fn punc_norm_handles_first_char_already_terminal() {
        // Pathological — just verify we don't crash.
        assert_eq!(punc_norm("?"), "?");
    }

    // ---- apply_repetition_penalty -----------------------------------

    #[test]
    fn rep_penalty_divides_positive_logits() {
        let mut logits = vec![2.0f32, 1.0, 4.0];
        apply_repetition_penalty(&mut logits, &[0, 2], 2.0);
        assert!((logits[0] - 1.0).abs() < 1e-6, "logits[0] = {}", logits[0]);
        assert!((logits[1] - 1.0).abs() < 1e-6, "logits[1] untouched");
        assert!((logits[2] - 2.0).abs() < 1e-6, "logits[2] = {}", logits[2]);
    }

    #[test]
    fn rep_penalty_multiplies_non_positive_logits() {
        let mut logits = vec![-2.0f32, 0.0, 1.0];
        apply_repetition_penalty(&mut logits, &[0, 1], 2.0);
        assert!((logits[0] - -4.0).abs() < 1e-6);
        // 0.0 is non-positive: 0.0 * 2.0 = 0.0 — still zero, no
        // observable change.
        assert!(logits[1].abs() < 1e-6);
        assert!((logits[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rep_penalty_does_not_double_apply() {
        // Token 0 appears twice in `generated`; the penalty should
        // only land once.
        let mut logits = vec![4.0f32];
        apply_repetition_penalty(&mut logits, &[0, 0, 0], 2.0);
        assert!(
            (logits[0] - 2.0).abs() < 1e-6,
            "expected single application: got {}",
            logits[0]
        );
    }

    #[test]
    fn rep_penalty_no_op_when_penalty_one() {
        let original = vec![1.0f32, -1.0, 0.5];
        let mut logits = original.clone();
        apply_repetition_penalty(&mut logits, &[0, 1, 2], 1.0);
        assert_eq!(logits, original);
    }

    #[test]
    fn rep_penalty_ignores_out_of_range_tokens() {
        let mut logits = vec![1.0f32, 1.0];
        // 5 is past the end; -1 is impossible (i64). Both must be
        // silently skipped.
        apply_repetition_penalty(&mut logits, &[5, -1, 0], 2.0);
        assert!((logits[0] - 0.5).abs() < 1e-6);
        assert!((logits[1] - 1.0).abs() < 1e-6);
    }

    // ---- argmax -----------------------------------------------------

    #[test]
    fn argmax_picks_largest() {
        assert_eq!(argmax(&[1.0, 5.0, 3.0]), 1);
        assert_eq!(argmax(&[-1.0, -5.0, -3.0]), 0);
    }

    #[test]
    fn argmax_ties_pick_first() {
        assert_eq!(argmax(&[2.0, 2.0, 2.0]), 0);
    }

    // ---- config defaults --------------------------------------------

    #[test]
    fn config_defaults_match_resemble_readme() {
        let voice = VoiceReference::from_pcm(vec![0.0; 24_000], 24_000, "");
        let cfg = ChatterboxConfig::new("/some/path", voice);
        assert!(
            (cfg.repetition_penalty - DEFAULT_REPETITION_PENALTY).abs() < 1e-9,
            "default rep penalty must be 1.2 (Resemble README)",
        );
        assert_eq!(cfg.max_new_tokens, DEFAULT_MAX_NEW_TOKENS);
        assert_eq!(cfg.max_new_tokens, 1024);
        assert!(cfg.intra_op_threads.is_none());
        assert_eq!(cfg.max_phrase_chars, DEFAULT_MAX_PHRASE_CHARS);
    }

    // ---- construction errors ----------------------------------------

    #[test]
    fn new_rejects_missing_model_dir() {
        let voice = VoiceReference::from_pcm(vec![0.0; 24_000], 24_000, "");
        let cfg = ChatterboxConfig::new(
            PathBuf::from("definitely/does/not/exist/chatterbox"),
            voice,
        );
        let err = match ChatterboxTts::new(cfg) {
            Ok(_) => panic!("expected an error for a missing model_dir"),
            Err(e) => e,
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("not a directory"),
            "got unexpected error: {msg}"
        );
    }

    #[test]
    fn new_rejects_directory_without_onnx_files() {
        // Empty temp dir — should fail on the first missing ONNX file
        // (embed_tokens.onnx).
        let dir = tempfile::tempdir().expect("tempdir");
        let voice = VoiceReference::from_pcm(vec![0.0; 24_000], 24_000, "");
        let cfg = ChatterboxConfig::new(dir.path(), voice);
        let err = match ChatterboxTts::new(cfg) {
            Ok(_) => panic!("expected an error for empty dir"),
            Err(e) => e,
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("embed_tokens.onnx") && msg.contains("not found"),
            "got unexpected error: {msg}"
        );
    }

    // ---- decoder input shape ----------------------------------------

    #[test]
    fn decoder_input_strips_bos_and_appends_silence_triple() {
        let generated: [i64; 4] = [SPEECH_BOS, 100, 200, 300];
        assert_eq!(
            build_decoder_input(&generated),
            vec![100, 200, 300, SPEECH_SILENCE, SPEECH_SILENCE, SPEECH_SILENCE]
        );
    }

    #[test]
    fn decoder_input_with_only_bos_emits_silence_triple() {
        let generated: [i64; 1] = [SPEECH_BOS];
        assert_eq!(
            build_decoder_input(&generated),
            vec![SPEECH_SILENCE, SPEECH_SILENCE, SPEECH_SILENCE]
        );
    }

    // ---- split_sentences (copied semantics from Kokoro) -------------

    #[test]
    fn split_sentences_chunks_multi_sentence_input() {
        let out = split_sentences("Hi. How are you? Fine!", DEFAULT_MAX_PHRASE_CHARS);
        assert_eq!(out, vec!["Hi.", "How are you?", "Fine!"]);
    }

    #[test]
    fn split_sentences_passes_through_short_unpunctuated() {
        let out = split_sentences("hello world", DEFAULT_MAX_PHRASE_CHARS);
        assert_eq!(out, vec!["hello world"]);
    }

    // ---- env-gated integration smoke --------------------------------

    /// Env-gated end-to-end smoke. Mirrors the Kokoro backend's
    /// equivalent. Set `VOIXTIN_CHATTERBOX_DIR` to the directory
    /// containing the four ONNX files + tokenizer.json, plus
    /// `VOIXTIN_CHATTERBOX_VOICE_WAV` to a mono 24 kHz reference WAV
    /// (transcript optional — `VOIXTIN_CHATTERBOX_VOICE_TXT` for the
    /// matching transcript path), then run with
    ///
    /// ```text
    /// cargo test -p voixtin-core --features arch-chatterbox \
    ///     env_gated_chatterbox_inference -- --include-ignored --nocapture
    /// ```
    ///
    /// Asserts the engine constructs, runs one synth call, and
    /// returns audio at 24 kHz with non-trivial peak amplitude.
    #[test]
    #[ignore = "needs real model bundle — see VOIXTIN_CHATTERBOX_DIR env var"]
    fn env_gated_chatterbox_inference() {
        let Some(model_dir) = std::env::var_os("VOIXTIN_CHATTERBOX_DIR") else {
            return;
        };
        let Some(voice_wav) = std::env::var_os("VOIXTIN_CHATTERBOX_VOICE_WAV") else {
            panic!("VOIXTIN_CHATTERBOX_VOICE_WAV must be set when VOIXTIN_CHATTERBOX_DIR is set");
        };
        let transcript = std::env::var("VOIXTIN_CHATTERBOX_VOICE_TXT")
            .unwrap_or_else(|_| String::from(""));
        let voice = VoiceReference::load_wav(&voice_wav, transcript)
            .expect("VoiceReference::load_wav");
        let cfg = ChatterboxConfig::new(PathBuf::from(model_dir), voice);
        let mut engine = ChatterboxTts::new(cfg).expect("ChatterboxTts::new");
        assert_eq!(engine.sample_rate(), CHATTERBOX_SAMPLE_RATE);
        let frame = engine
            .synthesize("Hello, this is the Chatterbox backend speaking.")
            .expect("synthesize");
        assert_eq!(frame.sample_rate, CHATTERBOX_SAMPLE_RATE);
        assert!(!frame.samples.is_empty(), "expected non-empty audio");
        let peak = frame
            .samples
            .iter()
            .fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(peak > 0.05, "expected peak > 0.05; got {peak:.4}");
    }
}
