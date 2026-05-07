//! Chatterbox-Turbo TTS engine — English-only, four-ONNX-file split.
//!
//! Carved out of the old `chatterbox/mod.rs` so the parent module can
//! double as a roof for both the Turbo engine here and the multilingual
//! sibling that lives under `arch-chatterbox-mtl`. Behaviour is
//! unchanged from the previous monolithic file — the only structural
//! tweak is that the pure-Rust helpers now live in
//! [`super::common`] so both engines can share them.
//!
//! See the parent `chatterbox/mod.rs` doc comment for the full Turbo
//! synthesis flow + model layout.

#![cfg(feature = "arch-chatterbox")]

use super::common::{apply_repetition_penalty, argmax, preview, punc_norm, split_sentences};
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

/// Paralinguistic tags supported by Chatterbox-Turbo's learned
/// vocabulary. Each is registered as a `special: true` added token
/// in the upstream `tokenizer.json` with its own id, so the BPE
/// tokenizer treats it as one unit and the model produces the
/// matching non-verbal vocalisation. Multilingual does **not**
/// support these — this list is Turbo-specific.
///
/// Synced against the canonical 19 entries in
/// `tokenizer.json::added_tokens` minus `<|endoftext|>` (which is
/// the EOS, not a paralinguistic tag). If upstream adds more in a
/// future model release, extend this list and add a normalisation
/// rule below if the convenient name differs from the on-disk one.
pub(crate) const CANONICAL_PARALINGUISTIC_TAGS: &[&str] = &[
    "[angry]",
    "[fear]",
    "[surprised]",
    "[whispering]",
    "[advertisement]",
    "[dramatic]",
    "[narration]",
    "[crying]",
    "[happy]",
    "[sarcastic]",
    "[clear throat]",
    "[sigh]",
    "[shush]",
    "[cough]",
    "[groan]",
    "[sniff]",
    "[gasp]",
    "[chuckle]",
    "[laugh]",
];

/// Common LLM-output synonyms for canonical tags. Each `(synonym,
/// canonical)` pair lets us catch the most-likely names a system
/// prompt or a system-prompt-following LLM would invent —
/// `[whisper]` (singular) for `[whispering]`, `[clear_throat]`
/// (underscore) for `[clear throat]`, etc. Without this remap, the
/// non-canonical name BPE-fragments back into letters and the model
/// pronounces it literally ("whisper hi" instead of a whispered
/// "hi"). Inner string is lowercased + underscore→space normalised
/// before lookup so `[Whisper]` and `[whisper]` both match.
const PARALINGUISTIC_SYNONYMS: &[(&str, &str)] = &[
    ("whisper", "whispering"),
    ("whispers", "whispering"),
    ("clear throat", "clear throat"), // identity — appears as "clear_throat" before normalisation
    ("shhh", "shush"),
    ("cry", "crying"),
    ("laughs", "laugh"),
    ("chuckles", "chuckle"),
    ("coughs", "cough"),
    ("sighs", "sigh"),
    ("sniffs", "sniff"),
    ("groans", "groan"),
    ("gasps", "gasp"),
];

/// Rewrite bracketed paralinguistic-tag synonyms to the canonical
/// form the upstream tokenizer recognises. Brackets that don't
/// match any synonym OR canonical tag are left alone — the model
/// will BPE-fragment them as text, which is the right behaviour
/// (silently dropping unknown bracketed user content would be
/// surprising). Case-insensitive; `_` in the inner is treated as
/// a space so `[clear_throat]` maps to `[clear throat]`.
pub(crate) fn normalize_paralinguistic_tags(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'[' {
            // UTF-8 safe: copy the next char from the &str view.
            // `text[i..].chars().next()` is well-defined because i is
            // either 0 or one past the previous char's last byte.
            let ch = text[i..].chars().next().expect("not at end");
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        // Find the matching `]` on the same line. We deliberately
        // stop at `\n` so a stray unmatched `[` in multi-line text
        // doesn't swallow the rest of the input.
        let mut j = i + 1;
        while j < bytes.len() && bytes[j] != b']' && bytes[j] != b'\n' {
            j += 1;
        }
        if j >= bytes.len() || bytes[j] != b']' {
            out.push('[');
            i += 1;
            continue;
        }
        let inner = &text[i + 1..j];
        let inner_norm = inner.to_lowercase().replace('_', " ");
        let inner_trim = inner_norm.trim();
        // Canonical match wins over synonym match — avoids a
        // silly identity remap loop if both lists name the same
        // string. `&t[1..t.len()-1]` strips the surrounding `[]`
        // from the canonical entry to compare against the inner.
        let canonical_inner: Option<&str> = CANONICAL_PARALINGUISTIC_TAGS
            .iter()
            .find(|t| &t[1..t.len() - 1] == inner_trim)
            .map(|t| &t[1..t.len() - 1])
            .or_else(|| {
                PARALINGUISTIC_SYNONYMS
                    .iter()
                    .find(|(syn, _)| *syn == inner_trim)
                    .map(|(_, canon)| *canon)
            });
        if let Some(canon) = canonical_inner {
            out.push('[');
            out.push_str(canon);
            out.push(']');
            i = j + 1;
        } else {
            out.push('[');
            i += 1;
        }
    }
    out
}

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
    /// the text embedding before the LM forward pass. Named
    /// `cond_emb` in the upstream Python reference.
    audio_features: Vec<f32>,
    audio_features_len: i64,
    /// `[1, T_prompt]` — discrete speech tokens corresponding to
    /// the reference clip. Prepended to the LM-generated tokens
    /// before they're handed to the conditional decoder. The
    /// decoder's f0_predictor slices off `T_speaker` frames from
    /// the encoded speech axis (the prompt-token region) before
    /// the first Conv; without these prefix tokens the slice runs
    /// negative and the Conv fails with an opaque
    /// "Invalid input shape: {0}". See the upstream HF README
    /// usage example, which constructs the decoder input as
    /// `concat([prompt_token, generate_tokens[:, 1:-1], silence_tokens], axis=1)`.
    prompt_tokens: Vec<i64>,
    /// Cached for a future `prompt_tokens` length validator; the
    /// Cached so debug builds can guard against a slicing-bug
    /// silently disagreeing with the data we copied out of the
    /// session output. Sized 1-to-1 with `audio_features_len` /
    /// `speaker_features_dim`.
    prompt_tokens_len: i64,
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
        // Paralinguistic-tag normalisation must happen before
        // `punc_norm` runs its capitalize-and-collapse pass — both
        // helpers preserve bracketed content, but doing the synonym
        // remap upstream guarantees the post-norm text contains only
        // canonical tags the BPE tokenizer's added-tokens table will
        // match as single units. Without this, `[whisper]` survives
        // unchanged into encode_text and gets fragmented into letters.
        let normalised = punc_norm(&normalize_paralinguistic_tags(text));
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
        log::debug!(
            "ChatterboxTts: LM produced {} tokens (incl. BOS); decoder input = {} tokens",
            generated.len(),
            speech_tokens.len(),
        );
        let waveform = self.run_decoder(&speech_tokens)?;

        let audio_ms = (waveform.len() as f64 * 1000.0 / CHATTERBOX_SAMPLE_RATE as f64) as u64;
        tracing::debug!(
            preview = preview(&normalised, 40).as_str(),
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
            //
            // First-step caches are zero-length (shape
            // `[1, 16, 0, 64]`); `Tensor::from_array` rejects those
            // in ort 2.0.0-rc.12 (the `to_shape` validator demands
            // every dim be `>= 1`). The shared
            // `empty_or_filled_f32` helper falls through to the
            // allocator-backed `Tensor::new` for the empty case so
            // the wire-level bytes are identical and the decode
            // loop doesn't have to special-case the first step.
            for layer in 0..LM_LAYERS {
                for (slot, kind) in [(0, "key"), (1, "value")].iter() {
                    let i = layer * 2 + *slot as usize;
                    let shape = past_kv_shapes[i].clone();
                    let data = std::mem::take(&mut past_kv_data[i]);
                    let name = format!("past_key_values.{layer}.{kind}");
                    let tensor = crate::inference::runtimes::onnx::empty_or_filled_f32(
                        shape, data,
                    )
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
                    // HF/Optimum's decoder-export naming convention
                    // for `use_cache=True` LMs is the dotted form
                    // `present.{layer}.{kind}` — that's what
                    // chatterbox-turbo-ONNX ships today. A future
                    // re-export could follow the alternate
                    // convention `present_key_values.{layer}.{kind}`
                    // (matching the input-side `past_key_values.*`
                    // pattern). Look both up so a model bump
                    // doesn't make us fail with an opaque "output
                    // missing".
                    let primary = format!("present.{layer}.{kind}");
                    let alt = format!("present_key_values.{layer}.{kind}");
                    let value = outputs
                        .get(primary.as_str())
                        .or_else(|| outputs.get(alt.as_str()))
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "ChatterboxTts: language_model output \
                                 `{primary}` (or `{alt}`) missing"
                            )
                        })?;
                    let (shape, data) = value
                        .try_extract_tensor::<f32>()
                        .with_context(|| format!("extract {primary}"))?;
                    next_past_shapes.push(shape.as_ref().to_vec());
                    next_past_data.push(data.to_vec());
                }
            }
            past_kv_shapes = next_past_shapes;
            past_kv_data = next_past_data;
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

    /// Build the decoder's `speech_tokens` input. Per the upstream
    /// HF README usage example, the input is
    /// `concat([prompt_token, generate_tokens[1:-1], silence_tokens])`
    /// — the prompt-token prefix is what the f0_predictor's Conv
    /// slices off. We strip the LM's seed BOS (so `generated[1..]`
    /// is the equivalent of Python's `[:, 1:-1]` for the common
    /// stop-token-terminated case) and append three SILENCE
    /// tokens, mirroring the reference exactly.
    fn build_decoder_input(&self, generated: &[i64]) -> Vec<i64> {
        // Sanity in debug: the cached prompt_tokens vec must have
        // the length the speech_encoder reported. A regression in
        // `encode_voice` (e.g. someone slicing `pt_data` on the way
        // into the cache) would silently truncate the prompt and
        // re-introduce the f0_predictor Conv "Invalid input shape"
        // — this assert catches that at the point of use rather
        // than waiting for ORT to fail again.
        debug_assert_eq!(
            self.voice_cache.prompt_tokens.len(),
            self.voice_cache.prompt_tokens_len as usize,
            "voice_cache: prompt_tokens.len() ({}) != prompt_tokens_len ({})",
            self.voice_cache.prompt_tokens.len(),
            self.voice_cache.prompt_tokens_len,
        );
        build_decoder_input(&self.voice_cache.prompt_tokens, generated)
    }

    /// One-shot decode through `conditional_decoder.onnx`. Returns the
    /// 24 kHz mono waveform.
    fn run_decoder(&mut self, speech_tokens: &[i64]) -> Result<Vec<f32>> {
        let n_tokens = speech_tokens.len() as i64;
        let speaker_features_dim = self.voice_cache.speaker_features_dim;

        // Pre-flight every input shape — the upstream conditional
        // decoder happily reaches its f0_predictor's Conv with a
        // zero-anywhere shape and surfaces an opaque
        // "Invalid input shape: {0}" instead of pointing at which
        // input was wrong. Catch the empty cases here so the error
        // names the actual culprit (and tells the user what to do).
        if n_tokens == 0 {
            anyhow::bail!(
                "ChatterboxTts: refusing to decode 0 speech tokens — \
                 the LM loop returned no tokens for this chunk"
            );
        }
        if speaker_features_dim == 0 {
            anyhow::bail!(
                "ChatterboxTts: voice cache has 0 speaker_features frames \
                 ({:?}); the reference recording produced no usable features. \
                 Try a longer / cleaner reference clip.",
                self.voice_cache.speaker_features.len()
            );
        }
        log::debug!(
            "ChatterboxTts: decode inputs — speech_tokens=[1, {}], \
             speaker_embeddings=[1, 192], speaker_features=[1, {}, 80]",
            n_tokens,
            speaker_features_dim
        );

        let speech_tokens_tensor = Tensor::from_array(([1_i64, n_tokens], speech_tokens.to_vec()))
            .context("ChatterboxTts: build conditional_decoder speech_tokens")?;

        let speaker_embeddings = Tensor::from_array((
            [1_i64, 192_i64],
            self.voice_cache.speaker_embeddings.clone(),
        ))
        .context("ChatterboxTts: build conditional_decoder speaker_embeddings")?;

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

    fn set_voice(&mut self, voice: &VoiceReference) -> Result<()> {
        ChatterboxTts::set_voice(self, voice)
    }
}

// ---------------------------------------------------------------------
// Free helpers (engine-specific — pure-Rust shared helpers live in
// `super::common`).
// ---------------------------------------------------------------------

/// Build the speech-token sequence handed to the conditional decoder.
///
/// Mirrors the upstream HF README example exactly:
/// `concat([prompt_token, generate_tokens[:, 1:-1], silence_tokens])`,
/// where `silence_tokens = [4299, 4299, 4299]`. The prompt-token
/// prefix is non-optional — the decoder's f0_predictor slices off
/// `T_speaker` frames from the start of the encoded speech axis,
/// and without `prompt_token` prepended that slice collapses to
/// length 0 and the first Conv fails with "Invalid input shape".
///
/// `generated[1..]` strips the seeded BOS — equivalent to Python's
/// `[1:-1]` when the LM stopped on SPEECH_STOP (which our
/// `run_lm_loop` excludes from `generated` before returning).
/// Free function so tests exercise the real production code path.
pub(crate) fn build_decoder_input(prompt_tokens: &[i64], generated: &[i64]) -> Vec<i64> {
    debug_assert!(
        !generated.is_empty(),
        "build_decoder_input called on empty generated vec; the engine seeds [BOS] before any decode"
    );
    let body = generated.get(1..).unwrap_or(&[]);
    let mut out = Vec::with_capacity(prompt_tokens.len() + body.len() + 3);
    out.extend_from_slice(prompt_tokens);
    out.extend_from_slice(body);
    out.extend_from_slice(&[SPEECH_SILENCE, SPEECH_SILENCE, SPEECH_SILENCE]);
    out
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

    // The speech_encoder.onnx graph emits four tensors. Upstream
    // names them `cond_emb` / `prompt_token` / `speaker_embeddings`
    // / `speaker_features`; the ONNX export renames `cond_emb` →
    // `audio_features`. We need ALL FOUR — the original Rust port
    // dropped `prompt_token` (formerly read as the unused
    // `audio_tokens` output and discarded), which is the cause of
    // the "Invalid input shape: {0}" Conv failure in the f0
    // predictor: that subgraph slices off `T_speaker` frames from
    // the start of the encoded speech axis, and without
    // `prompt_token` prepended in the decoder input the slice
    // collapses to length 0.
    let pt_value = outputs
        .get("prompt_token")
        .or_else(|| outputs.get("audio_tokens")) // back-compat with the older export name
        .ok_or_else(|| anyhow::anyhow!(
            "speech_encoder output `prompt_token` (a.k.a. `audio_tokens`) missing"
        ))?;
    let (pt_shape, pt_data) = pt_value
        .try_extract_tensor::<i64>()
        .context("extract prompt_token")?;
    let pt_shape: Vec<i64> = pt_shape.as_ref().to_vec();
    if pt_shape.len() != 2 || pt_shape[0] != 1 {
        anyhow::bail!(
            "ChatterboxTts: unexpected prompt_token shape {:?} (want [1, ?])",
            pt_shape
        );
    }
    let prompt_tokens_len = pt_shape[1];
    let prompt_tokens: Vec<i64> = pt_data.to_vec();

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

    log::info!(
        "ChatterboxTts: voice cache built — audio_features=[1, {}, {}], \
         prompt_tokens=[1, {}], speaker_embeddings=[1, 192], \
         speaker_features=[1, {}, 80] from {} samples of reference",
        audio_features_len,
        LM_HIDDEN,
        prompt_tokens_len,
        speaker_features_dim,
        n
    );
    if prompt_tokens_len == 0 {
        anyhow::bail!(
            "ChatterboxTts: speech_encoder produced 0 prompt_tokens; \
             reference WAV is too short or silent. The decoder will \
             fail without a prompt-token prefix."
        );
    }
    if audio_features_len == 0 {
        anyhow::bail!(
            "ChatterboxTts: speech_encoder produced 0 audio_features frames; \
             reference WAV is too short or silent. Use a 5+ second reference."
        );
    }
    if speaker_features_dim == 0 {
        anyhow::bail!(
            "ChatterboxTts: speech_encoder produced 0 speaker_features frames \
             from a {}-sample reference. Reference may be silent or below the \
             encoder's minimum length.",
            n
        );
    }

    Ok(VoiceCache {
        audio_features: af_data.to_vec(),
        audio_features_len,
        prompt_tokens,
        prompt_tokens_len,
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn decoder_input_prepends_prompt_strips_bos_and_appends_silence_triple() {
        let prompt: [i64; 3] = [11, 22, 33];
        let generated: [i64; 4] = [SPEECH_BOS, 100, 200, 300];
        assert_eq!(
            build_decoder_input(&prompt, &generated),
            vec![
                11, 22, 33,
                100, 200, 300,
                SPEECH_SILENCE, SPEECH_SILENCE, SPEECH_SILENCE,
            ]
        );
    }

    #[test]
    fn decoder_input_with_only_bos_still_includes_prompt_and_silence() {
        let prompt: [i64; 2] = [7, 8];
        let generated: [i64; 1] = [SPEECH_BOS];
        assert_eq!(
            build_decoder_input(&prompt, &generated),
            vec![7, 8, SPEECH_SILENCE, SPEECH_SILENCE, SPEECH_SILENCE]
        );
    }

    #[test]
    fn decoder_input_with_empty_prompt_is_just_body_plus_silences() {
        // Sanity: passing an empty prompt is what the previous
        // (buggy) code used to do. Keep the asserted shape so
        // regressions where the engine forgets to thread
        // prompt_tokens through are visible.
        let generated: [i64; 4] = [SPEECH_BOS, 100, 200, 300];
        assert_eq!(
            build_decoder_input(&[], &generated),
            vec![100, 200, 300, SPEECH_SILENCE, SPEECH_SILENCE, SPEECH_SILENCE]
        );
    }

    // ---- env-gated integration smoke --------------------------------

    /// Env-gated end-to-end smoke. Mirrors the Kokoro backend's
    /// equivalent. Set `VOXTINE_CHATTERBOX_DIR` to the directory
    /// containing the four ONNX files + tokenizer.json, plus
    /// `VOXTINE_CHATTERBOX_VOICE_WAV` to a mono 24 kHz reference WAV
    /// (transcript optional — `VOXTINE_CHATTERBOX_VOICE_TXT` for the
    /// matching transcript path), then run with
    ///
    /// ```text
    /// cargo test -p voxtine-core --features arch-chatterbox \
    ///     env_gated_chatterbox_inference -- --include-ignored --nocapture
    /// ```
    ///
    /// Asserts the engine constructs, runs one synth call, and
    /// returns audio at 24 kHz with non-trivial peak amplitude.
    #[test]
    #[ignore = "needs real model bundle — see VOXTINE_CHATTERBOX_DIR env var"]
    fn env_gated_chatterbox_inference() {
        let Some(model_dir) = std::env::var_os("VOXTINE_CHATTERBOX_DIR") else {
            return;
        };
        let Some(voice_wav) = std::env::var_os("VOXTINE_CHATTERBOX_VOICE_WAV") else {
            panic!("VOXTINE_CHATTERBOX_VOICE_WAV must be set when VOXTINE_CHATTERBOX_DIR is set");
        };
        let transcript = std::env::var("VOXTINE_CHATTERBOX_VOICE_TXT")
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

    // ---- Paralinguistic-tag normaliser (synonym → canonical) -------

    #[test]
    fn normalize_remaps_known_synonyms() {
        for (input, expected) in [
            ("[whisper] hi", "[whispering] hi"),
            ("[clear_throat] hi", "[clear throat] hi"),
            ("[shhh] hi", "[shush] hi"),
            ("[cry] hi", "[crying] hi"),
            ("[laughs] yeah", "[laugh] yeah"),
            ("[chuckles] mhm", "[chuckle] mhm"),
        ] {
            assert_eq!(
                normalize_paralinguistic_tags(input),
                expected,
                "{input:?} should normalise to {expected:?}",
            );
        }
    }

    #[test]
    fn normalize_preserves_canonical_tags_unchanged() {
        for canon in CANONICAL_PARALINGUISTIC_TAGS {
            let input = format!("{canon} hello");
            assert_eq!(
                normalize_paralinguistic_tags(&input),
                input,
                "canonical {canon} must round-trip unchanged",
            );
        }
    }

    #[test]
    fn normalize_is_case_insensitive() {
        assert_eq!(
            normalize_paralinguistic_tags("[WHISPER] hi"),
            "[whispering] hi",
        );
        assert_eq!(
            normalize_paralinguistic_tags("[Laugh] yeah"),
            "[laugh] yeah",
        );
        // Already-canonical mixed case still routes through the
        // canonical-list branch (lowercase comparison) → returns
        // the lowercase canonical form.
        assert_eq!(
            normalize_paralinguistic_tags("[Whispering] hi"),
            "[whispering] hi",
        );
    }

    #[test]
    fn normalize_leaves_unknown_brackets_alone() {
        // The model will BPE-fragment these (= pronounce them
        // literally) — that's the correct behaviour for content
        // we don't recognise. Silently dropping the bracket would
        // be surprising and lose information.
        for input in [
            "[hello world] hi",
            "[giggle] hi", // not a real Turbo tag
            "[mumble] hi", // not a real Turbo tag
            "[]",
            "[ ]",
        ] {
            assert_eq!(
                normalize_paralinguistic_tags(input),
                input,
                "unknown bracket {input:?} must round-trip unchanged",
            );
        }
    }

    #[test]
    fn normalize_handles_unmatched_brackets_safely() {
        // A stray `[` with no matching `]` on the line just
        // emits the bracket and continues — it shouldn't cause
        // us to swallow the rest of the input.
        assert_eq!(
            normalize_paralinguistic_tags("hello [ world"),
            "hello [ world",
        );
        // `]` on a different line stops the inner-search so
        // multi-line input stays intact.
        assert_eq!(
            normalize_paralinguistic_tags("[whisper\n]"),
            "[whisper\n]",
        );
    }

    #[test]
    fn normalize_handles_multiple_tags_in_one_string() {
        assert_eq!(
            normalize_paralinguistic_tags("[whisper] hi [laugh] yeah"),
            "[whispering] hi [laugh] yeah",
        );
    }

    // ---- Tokenizer integration: canonical tags are 1-token units ----

    /// Verify the upstream tokenizer treats every canonical tag (and
    /// every synonym after our normalisation) as a single id. Skipped
    /// when the model bundle isn't downloaded so CI doesn't gate on
    /// it; runs locally whenever the cache exists.
    #[test]
    fn paralinguistic_tags_tokenize_as_units() {
        let tok_path = std::env::var_os("VOXTINE_CHATTERBOX_TOKENIZER")
            .map(PathBuf::from)
            .or_else(|| {
                let home = std::env::var_os("HOME")?;
                let p = PathBuf::from(home)
                    .join("Library/Caches/voxtine/models/chatterbox-turbo-ONNX/tokenizer.json");
                p.is_file().then_some(p)
            });
        let Some(tok_path) = tok_path else {
            eprintln!(
                "skipping paralinguistic_tags_tokenize_as_units: \
                 tokenizer.json not on disk (set VOXTINE_CHATTERBOX_TOKENIZER \
                 or run after `Models > Download` in the app)"
            );
            return;
        };
        let tok = Tokenizer::from_file(&tok_path).expect("load tokenizer");
        // Use the SAME pre-normalisation `run_once` does. Otherwise
        // the test would just be re-checking what we already proved
        // in normalize_*  — the point here is that the post-norm
        // text actually tokenises as 1 unit per tag.
        let baseline = tok.encode("hi", false).expect("encode baseline");
        let baseline_len = baseline.get_ids().len();

        // 1. Every canonical tag is a single id.
        for canon in CANONICAL_PARALINGUISTIC_TAGS {
            let normalised = normalize_paralinguistic_tags(&format!("{canon} hi"));
            let enc = tok
                .encode(normalised.as_str(), false)
                .expect("encode canonical");
            let extra = enc.get_ids().len() - baseline_len;
            assert_eq!(
                extra, 1,
                "canonical {canon} should tokenise as a single unit (got {extra} extra ids; \
                 raw ids = {:?})",
                enc.get_ids(),
            );
        }

        // 2. Synonyms collapse to 1 id AFTER our normalisation.
        for syn in [
            "[whisper] hi",
            "[clear_throat] hi",
            "[shhh] hi",
            "[cry] hi",
            "[Laughs] hi",
            "[CHUCKLES] hi",
        ] {
            let normalised = normalize_paralinguistic_tags(syn);
            let enc = tok.encode(normalised.as_str(), false).expect("encode syn");
            let extra = enc.get_ids().len() - baseline_len;
            assert_eq!(
                extra, 1,
                "{syn} normalises to {normalised:?}; should be 1 unit, got {extra} extra ids",
            );
        }

        // 3. Unknown bracketed content (pre and post normalisation)
        //    fragments to multiple ids — this is the model
        //    pronouncing it literally, which is the right behaviour
        //    for content we can't match against the learned vocab.
        let unknown = normalize_paralinguistic_tags("[giggle] hi");
        assert_eq!(unknown, "[giggle] hi");
        let enc = tok.encode(unknown.as_str(), false).expect("encode unknown");
        let extra = enc.get_ids().len() - baseline_len;
        assert!(
            extra >= 3,
            "unknown bracket {unknown:?} should fragment into multiple ids; \
             got {extra} extra (raw = {:?})",
            enc.get_ids(),
        );
    }
}
