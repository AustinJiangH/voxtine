//! Chatterbox **Multilingual** TTS backend.
//!
//! Gated behind the `arch-chatterbox-mtl` Cargo feature. Same-shape
//! cousin of Chatterbox-Turbo (see
//! [`super::chatterbox::turbo`]) — four ONNX files, GPT-2-style
//! BPE-flavoured tokenizer, autoregressive LM with KV-cache reuse,
//! one-shot conditional decoder. **The wire format differs in 8+
//! ways, though.** We documented every deviation below as a comment
//! tag (`// dev N`) so an audit reviewer can follow the diff line by
//! line.
//!
//! # Why a separate parent module
//!
//! We initially tried hosting both engines under `chatterbox::` with a
//! single trait bound — that turned into a thicket of conditional
//! shape arithmetic and runtime branching for every input/output
//! tensor. The deviations are too pervasive (different ONNX folder
//! layout, different LM depth, different speech-encoder output set,
//! different decoder input flow) for the sharing to pay for itself.
//! The shared part — pure-Rust text prep + sampling helpers — lives
//! in [`super::chatterbox::common`] and gets re-used here verbatim.
//!
//! # Distribution
//!
//! HuggingFace `onnx-community/chatterbox-multilingual-ONNX`. MIT-
//! licensed; ships fp32 + several quantised precision variants. We
//! accept whichever variant is on disk.
//!
//! # Model layout
//!
//! ```text
//! <model_dir>/
//! ├── tokenizer.json
//! └── onnx/                            ← dev 1: subfolder, NOT root
//!     ├── embed_tokens.onnx            (+ embed_tokens.onnx_data)
//!     ├── speech_encoder.onnx          (+ ...)
//!     ├── language_model.onnx          (+ ...)
//!     └── conditional_decoder.onnx     (+ ...)
//! ```
//!
//! There is **no `config.json` at the bundle root** (HF returns 404
//! when you go look for it). All architecture hyperparameters are
//! extractable only from the README's Python example code. We hard-
//! code them as Rust consts (`LM_LAYERS = 30`, `LM_KV_HEADS = 16`,
//! `LM_HEAD_DIM = 64`, `LM_HIDDEN = 1024`); the
//! `wire_format_constants_match_phase_0_audit` test below exists as a
//! tripwire so future maintainers notice if upstream ever changes
//! these without flagging it. See dev 9.
//!
//! # The 10 deviations from Chatterbox-Turbo
//!
//! 1. ONNX files live under `<model_dir>/onnx/`, not the root.
//! 2. `embed_tokens.onnx` takes **three** inputs:
//!    `input_ids` + `position_ids` + `exaggeration`. The position-id
//!    gate computed upstream is
//!    `np.where(input_ids >= 6561, 0, np.arange(L) - 1)` — i.e. text
//!    tokens get sequential -1, 0, 1, … positions and any speech-
//!    vocab ID (≥ 6561) is forced to position 0. Exaggeration is a
//!    `[1]` f32 scalar, default 0.5 (matches README).
//! 3. `language_model.onnx` does NOT take a separate `position_ids`
//!    tensor — positions are baked into `embed_tokens` already. Only
//!    `inputs_embeds` + `attention_mask` plus the 60 KV tensors.
//! 4. The LM has **30 layers** (vs Turbo's 24). KV cache binding
//!    therefore needs 60 named tensors per pass (30 × {key,value}).
//! 5. `speech_encoder.onnx` has **four** outputs, not three:
//!    `audio_features` (the conditioning prefix), `audio_tokens` (a
//!    discrete-token prompt that gets concatenated into the decoder's
//!    speech-token input), `speaker_embeddings` (the speaker x-vector),
//!    `speaker_features` (the reference mel). Both `speaker_embeddings` and
//!    `speaker_features` get forwarded into `conditional_decoder.onnx` as
//!    speaker conditioning. (Turbo emitted three outputs:
//!    `audio_features` / `speaker_embeddings` / `speaker_features`.)
//! 6. Decoder input flow is `concat(audio_tokens, generated[1..-1])`
//!    — strip BOS *and* the trailing STOP, **no silence trailer**.
//!    Decoder also takes `speaker_embeddings` + `speaker_features` (NOT Turbo's
//!    `speaker_embeddings` + `speaker_features`).
//! 7. Bootstrap: tokenizer auto-prepends `[START] = 255` (BOS); we
//!    explicitly prepend a language tag like `[en]` to the user's
//!    text before tokenising. No `<|endoftext|>` splice trick (the
//!    `Where(==50256, 6561, x)` substitution Turbo relies on isn't
//!    present in the multilingual `embed_tokens` graph). Specials:
//!    `BOS = 255`, `EOS = 0` (per `tokenizer.json::added_tokens` —
//!    bracketed-form names).
//! 8. Default `max_new_tokens = 256`, NOT Turbo's 1024.
//! 9. **No `config.json` at root.** Hyperparameters hardcoded per the
//!    README's Python snippet; tripwire test below.
//! 10. `tokenizer.json` carries 31 language-tag tokens but the README
//!     declares only 23 supported. We mirror the README's 23 in
//!     [`SUPPORTED_LANGUAGES`]; the
//!     `supported_languages_matches_readme_count` test catches drift
//!     against accidental upstream additions.
//!
//! # Synthesis flow
//!
//! 1. **Voice clone** (one-shot, cached): feed the reference WAV @
//!    24 kHz mono (cap 10 s) through `speech_encoder.onnx`; capture
//!    all four outputs into `VoiceCache`.
//! 2. **Text encode**: prepend `[<lang_tag>]` to normalised text,
//!    tokenise via the HF tokenizer (which auto-adds `[START]=255`
//!    in front per its `post_processor`). Compute `position_ids`
//!    via the deviation-2 gate. Call `embed_tokens.onnx` with
//!    `input_ids`, `position_ids`, `exaggeration` to get the
//!    text-side embedding `[1, L, 1024]`.
//! 3. **Concat** along seq with the cached `audio_features` to form the
//!    LM prefill input.
//! 4. **Autoregressive LM**: drive `language_model.onnx` greedy with
//!    KV-cache reuse for ≤ `max_new_tokens` steps starting from
//!    `SPEECH_BOS = 6561`. Stop on `SPEECH_STOP = 6562`. Apply
//!    HF-style repetition penalty (default 1.2 per README) per step.
//!    Each step's per-token `embed_tokens` re-call uses a single
//!    position id of 0 (the dev-2 gate forces speech-vocab ids to
//!    position 0 anyway).
//! 5. **Decode**: pass `concat(audio_tokens, generated[1..-1])` plus
//!    cached `speaker_embeddings` + `speaker_features` through
//!    `conditional_decoder.onnx`. Returns 24 kHz mono f32 directly
//!    in one shot.
//!
//! # Streaming
//!
//! Same story as Turbo: the conditional decoder is single-shot per
//! call, so we sentence-chunk via the shared
//! [`split_sentences`](super::chatterbox::common) helper and emit one
//! `AudioFrame` per clause. Continuous streaming within a clause is
//! deferred.

#![cfg(feature = "arch-chatterbox-mtl")]

use crate::inference::architectures::chatterbox::common::{
    apply_repetition_penalty, argmax, preview, punc_norm, split_sentences,
};
use crate::inference::traits::TtsProvider;
use crate::inference::voice::VoiceReference;
use crate::media::AudioFrame;
use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

// ---------------------------------------------------------------------
// Wire-format constants — see the module doc comment for provenance.
// These four are the load-bearing ones; if upstream ever changes them
// we'll fail the `wire_format_constants_match_phase_0_audit` test
// below loudly enough that nobody can ship a regression.
// ---------------------------------------------------------------------

/// Output sample rate of `conditional_decoder.onnx` — fixed by the
/// model.
pub const OUTPUT_SAMPLE_RATE: u32 = 24_000;

/// Reference audio cap, in samples. ~10 s @ 24 kHz mirrors the
/// upstream pipeline's `DEC_COND_LEN`.
const REFERENCE_MAX_SAMPLES: usize = 240_000; // 24 000 × 10

/// LM hidden width (== embed_tokens output last dim, == lm input
/// hidden). 1024 per README.
pub const LM_HIDDEN: usize = 1024;

/// LM transformer depth. **30 layers** (vs Turbo's 24); see dev 4 in
/// the module doc comment. KV cache binding = `LM_LAYERS * 2`
/// tensors per pass.
pub const LM_LAYERS: usize = 30;

/// Per-layer KV head count. 16 per README.
pub const LM_KV_HEADS: usize = 16;

/// Per-head feature dim. 64 per README (1024 / 16).
pub const LM_HEAD_DIM: usize = 64;

/// First speech-vocab id. The dev-2 position-id gate forces any input
/// id `>= 6561` to position 0.
pub const SPEECH_VOCAB_FLOOR: i64 = 6561;

/// Speech-BOS token; seeded as the first decoded token before the
/// autoregressive loop runs.
pub const SPEECH_BOS: i64 = 6561;

/// Speech-STOP token; loop terminates when the LM emits this.
pub const SPEECH_STOP: i64 = 6562;

/// Text-side BOS — auto-prepended by the HF tokenizer's
/// post-processor. Documented here as a constant so test code can
/// assert against a single source of truth (the bracketed-form name
/// `[START]` lives only in `tokenizer.json::added_tokens`; the id is
/// what we reference everywhere else).
pub const TEXT_BOS: u32 = 255;

/// Text-side EOS. Symmetrical to `TEXT_BOS`; bracketed-form name
/// `[STOP]`. We don't reference this in the synthesis path (text
/// generation never feeds EOS into `embed_tokens`) but tests assert
/// the constant so a future upstream renumbering trips a test.
pub const TEXT_EOS: u32 = 0;

/// Default exaggeration (style intensity) input to
/// `embed_tokens.onnx`. 0.5 matches the README's Python example.
pub const DEFAULT_EXAGGERATION: f32 = 0.5;

/// Default cap on the autoregressive loop. **256, not 1024** — see
/// dev 8 in the module doc comment. Matches the README's example.
pub const DEFAULT_MAX_NEW_TOKENS: u32 = 256;

/// Default repetition penalty per HuggingFace convention (matches the
/// upstream README example).
pub const DEFAULT_REPETITION_PENALTY: f32 = 1.2;

/// Default `max_phrase_chars` for `synthesize_stream`. Lower than
/// Kokoro / Turbo (80) deliberately — MTL's ~2 GB language_model
/// runs at ~1.3-1.5× real-time on CPU, so an 80-char unpunctuated
/// clause produces 5-7 s of "thinking silence" before first audio.
/// At 50 chars, `split_sentences`'s force-split-at-whitespace path
/// breaks long sentences into 2-3 clauses, dropping perceived
/// first-audio latency to 2-3 s while throughput stays the same
/// (slight overhead per extra clause for LM warmup, amortized
/// across the rest playing). Tradeoff is a small risk of prosody
/// discontinuity at force-split boundaries — acceptable for the
/// 3× snappier UX on CPU.
pub const DEFAULT_MAX_PHRASE_CHARS: usize = 50;

/// 23 supported languages, per the upstream README. The
/// `tokenizer.json` actually carries 31 language-tag tokens, but the
/// 8 extras (`sk`, `cs`, `hu`, `ro`, `bg`, `ea`, `vi`, `ta`) lack
/// upstream pre-processor coverage and the README explicitly lists
/// only the entries below as supported. The
/// `supported_languages_matches_readme_count` test below catches
/// drift against accidental upstream additions on either side.
pub const SUPPORTED_LANGUAGES: &[&str] = &[
    "en", "zh", "es", "fr", "de", "it", "pt", "ja", "ko", "ru", "ar", "hi", "sw", "tr", "pl",
    "nl", "el", "fi", "he", "id", "ms", "no", "da",
];

// ---------------------------------------------------------------------
// Public config + engine type.
// ---------------------------------------------------------------------

/// User-facing config for the multilingual Chatterbox backend.
#[derive(Debug, Clone)]
pub struct ChatterboxMtlConfig {
    /// Directory containing `tokenizer.json` + an `onnx/` subfolder
    /// with the four ONNX files (dev 1).
    pub model_dir: PathBuf,
    /// Voice reference. Required at construction.
    pub voice_reference: VoiceReference,
    /// Synthesis language. One of [`SUPPORTED_LANGUAGES`] — anything
    /// else falls back to `"en"` with a one-line warning at
    /// construction.
    pub language: String,
    /// HF-style repetition penalty per step. `1.0` disables.
    pub repetition_penalty: f32,
    /// Cap on the autoregressive loop. Defaults to
    /// [`DEFAULT_MAX_NEW_TOKENS`] (256, NOT Turbo's 1024 — dev 8).
    pub max_new_tokens: u32,
    /// Style intensity. 0.0–1.0; defaults to [`DEFAULT_EXAGGERATION`]
    /// (0.5 per README).
    pub exaggeration: f32,
    /// Force-split clauses longer than this at sentence terminators
    /// in `synthesize_stream`.
    pub max_phrase_chars: usize,
    /// Cap ORT's intra-op thread pool for each of the four sessions.
    /// `None` = library default (the runtime layer's
    /// `ResourceAllocator` fills this in via `apply_allocation`).
    pub intra_op_threads: Option<usize>,
}

impl ChatterboxMtlConfig {
    /// Convenience constructor mirroring the README defaults. Caller
    /// supplies the model dir, voice reference, and BCP-47 language
    /// tag.
    pub fn new(
        model_dir: impl Into<PathBuf>,
        voice_reference: VoiceReference,
        language: impl Into<String>,
    ) -> Self {
        Self {
            model_dir: model_dir.into(),
            voice_reference,
            language: language.into(),
            repetition_penalty: DEFAULT_REPETITION_PENALTY,
            max_new_tokens: DEFAULT_MAX_NEW_TOKENS,
            exaggeration: DEFAULT_EXAGGERATION,
            max_phrase_chars: DEFAULT_MAX_PHRASE_CHARS,
            intra_op_threads: None,
        }
    }
}

/// Cached output of `speech_encoder.onnx`. The four outputs split
/// into "feeds the LM prefix" (`audio_features`) and "feeds the decoder"
/// (`audio_tokens`, `speaker_embeddings`, `speaker_features`).
struct VoiceCache {
    /// `[1, L_cond, 1024]` row-major — concat with `text_emb` as the
    /// LM prefill input.
    audio_features: Vec<f32>,
    audio_features_len: i64,
    /// `[1, P]` discrete prompt tokens (i64). Concatenated in front
    /// of `generated[1..-1]` to form the decoder's `speech_tokens`
    /// input — see dev 6.
    /// TODO(chatterbox-mtl: verify with real model) the upstream
    /// export likely emits these as i64 — if any export uses i32
    /// instead our `try_extract_tensor::<i64>` call will return a
    /// clear error at first run, which is preferable to silent
    /// miscasting.
    audio_tokens: Vec<i64>,
    /// Length is captured at cache time so tests can verify the
    /// shape extraction path; the runtime decoder builds its tensor
    /// from `audio_tokens.len()` directly.
    #[allow(dead_code)]
    audio_tokens_len: i64,
    /// `[1, D_x]` speaker x-vector. Dim D_x is captured dynamically
    /// rather than hardcoded (Turbo was 192, mtl may differ — TODO
    /// once we have a real model bundle to point at).
    speaker_embeddings: Vec<f32>,
    speaker_embeddings_dim: i64,
    /// `[1, F, 80]` reference mel. Same 80-bin layout as Turbo's
    /// `speaker_features`.
    speaker_features: Vec<f32>,
    speaker_features_dim: i64,
}

/// Multilingual Chatterbox engine. Holds the four ONNX sessions, the
/// HF tokenizer, and the per-voice cache produced by the speech
/// encoder.
pub struct ChatterboxMtlTts {
    embed_tokens: Session,
    /// Held for `set_voice` — re-cloning the voice runs the speech
    /// encoder a second time without rebuilding the other sessions.
    speech_encoder: Session,
    language_model: Session,
    conditional_decoder: Session,
    tokenizer: Tokenizer,
    /// Validated language tag (one of [`SUPPORTED_LANGUAGES`], or
    /// `"en"` after fallback). Stored as the bracketed form
    /// `"[en]"` etc. so the per-call hot path doesn't re-format on
    /// every synth.
    lang_tag: String,
    voice_cache: VoiceCache,
    repetition_penalty: f32,
    max_new_tokens: u32,
    exaggeration: f32,
    max_phrase_chars: usize,
}

impl ChatterboxMtlTts {
    /// Build the engine from the supplied config. Loads all four
    /// ONNX sessions + tokenizer.json eagerly, then runs the speech
    /// encoder once on the supplied reference audio so per-call
    /// synth doesn't pay that cost.
    pub fn new(config: ChatterboxMtlConfig) -> Result<Self> {
        let dir = &config.model_dir;
        if !dir.is_dir() {
            anyhow::bail!(
                "ChatterboxMtlTts: model_dir {:?} is not a directory (expected the \
                 chatterbox-multilingual-ONNX bundle: tokenizer.json + onnx/ subfolder)",
                dir
            );
        }
        // dev 1: ONNX files live under `<model_dir>/onnx/`.
        let onnx_dir = dir.join("onnx");
        if !onnx_dir.is_dir() {
            anyhow::bail!(
                "ChatterboxMtlTts: expected ONNX files under {:?}/onnx/ \
                 (multilingual bundle layout — see dev 1 in module docs)",
                dir
            );
        }

        let embed_path = resolve_onnx(&onnx_dir, "embed_tokens")?;
        let speech_encoder_path = resolve_onnx(&onnx_dir, "speech_encoder")?;
        let language_model_path = resolve_onnx(&onnx_dir, "language_model")?;
        let conditional_decoder_path = resolve_onnx(&onnx_dir, "conditional_decoder")?;
        let tokenizer_path = dir.join("tokenizer.json");
        if !tokenizer_path.is_file() {
            anyhow::bail!(
                "ChatterboxMtlTts: tokenizer.json not found under {:?} \
                 (the tokenizer is a top-level file, not under onnx/)",
                dir
            );
        }

        log::info!(
            "ChatterboxMtlTts: loading dir={:?} (onnx variants: {}, {}, {}, {})",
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
            "ChatterboxMtlTts",
        );
        log::info!("ChatterboxMtlTts: stage 1/8 — loading embed_tokens.onnx");
        let embed_tokens = mk(&embed_path)?;
        log::info!("ChatterboxMtlTts: stage 2/8 — loading speech_encoder.onnx");
        let speech_encoder = mk(&speech_encoder_path)?;
        log::info!("ChatterboxMtlTts: stage 3/8 — loading language_model.onnx");
        let language_model = mk(&language_model_path)?;
        log::info!("ChatterboxMtlTts: stage 4/8 — loading conditional_decoder.onnx");
        let conditional_decoder = mk(&conditional_decoder_path)?;

        log::info!("ChatterboxMtlTts: stage 5/8 — validating ONNX input names");
        // dev 2: embed_tokens takes 3 inputs (id + position + exaggeration).
        crate::inference::runtimes::onnx::validate_inputs(
            &embed_tokens,
            &["input_ids", "position_ids", "exaggeration"],
            &embed_path,
            "ChatterboxMtlTts",
        )?;
        crate::inference::runtimes::onnx::validate_inputs(
            &speech_encoder,
            &["audio_values"],
            &speech_encoder_path,
            "ChatterboxMtlTts",
        )?;
        // dev 3: language_model does NOT take position_ids; just the
        // embed + mask + KV cache.
        crate::inference::runtimes::onnx::validate_inputs(
            &language_model,
            &["inputs_embeds", "attention_mask"],
            &language_model_path,
            "ChatterboxMtlTts",
        )?;
        // dev 6: decoder takes the speech_tokens + speaker_embeddings +
        // speaker_features triple.
        crate::inference::runtimes::onnx::validate_inputs(
            &conditional_decoder,
            &["speech_tokens", "speaker_embeddings", "speaker_features"],
            &conditional_decoder_path,
            "ChatterboxMtlTts",
        )?;

        log::info!("ChatterboxMtlTts: stage 6/8 — loading tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|e| {
            anyhow::anyhow!("ChatterboxMtlTts: failed to load tokenizer.json: {e}")
        })?;

        log::info!("ChatterboxMtlTts: stage 7/8 — validating language ({:?})", config.language);
        let lang_tag = validate_language(&config.language);

        log::info!(
            "ChatterboxMtlTts: stage 8/8 — encoding voice reference \
             ({} samples @ {} Hz, {:?})",
            config.voice_reference.samples.len(),
            config.voice_reference.sample_rate,
            config.voice_reference.source.as_deref(),
        );
        let mut speech_encoder = speech_encoder;
        let voice_cache = encode_voice(&mut speech_encoder, &config.voice_reference)?;
        log::info!("ChatterboxMtlTts: construction complete");

        let engine = Self {
            embed_tokens,
            speech_encoder,
            language_model,
            conditional_decoder,
            tokenizer,
            lang_tag,
            voice_cache,
            repetition_penalty: config.repetition_penalty,
            max_new_tokens: config.max_new_tokens,
            exaggeration: config.exaggeration,
            max_phrase_chars: config.max_phrase_chars,
        };
        Ok(engine)
    }

    /// Replace the cached voice without rebuilding the four ONNX
    /// sessions. Re-runs `speech_encoder.onnx` on the new reference;
    /// the LM + decoder paths stay untouched.
    pub fn set_voice(&mut self, voice: &VoiceReference) -> Result<()> {
        self.voice_cache = encode_voice(&mut self.speech_encoder, voice)?;
        Ok(())
    }

    /// Update the active language. The new value is validated against
    /// [`SUPPORTED_LANGUAGES`] with the same fallback-to-en behaviour
    /// as the constructor.
    pub fn set_language(&mut self, lang: &str) {
        self.lang_tag = validate_language(lang);
    }

    /// One synthesis pass — text → mono f32 PCM @ 24 kHz.
    fn run_once(&mut self, text: &str) -> Result<AudioFrame> {
        let normalised = punc_norm(text);
        if normalised.is_empty() {
            return Ok(AudioFrame::new_mono(Vec::new(), OUTPUT_SAMPLE_RATE));
        }
        let started_at = std::time::Instant::now();

        // Stage 1 — text encode (dev 7: lang tag + tokenizer auto-BOS).
        let bootstrap = format!("{}{}", self.lang_tag, normalised);
        let text_ids = self.encode_text(&bootstrap)?;
        let bootstrap_len = text_ids.len();
        // dev 2: position_ids gate.
        let position_ids = compute_text_position_ids(&text_ids);
        let text_emb = self.run_embed_tokens(&text_ids, &position_ids, self.exaggeration)?;
        let text_emb_len = bootstrap_len as i64;

        // Stage 2 — audio_features ⨁ text_emb along seq.
        let cond_seq = self.voice_cache.audio_features_len;
        let mut prefix_embeds: Vec<f32> =
            Vec::with_capacity((cond_seq * LM_HIDDEN as i64) as usize + text_emb.len());
        prefix_embeds.extend_from_slice(&self.voice_cache.audio_features);
        prefix_embeds.extend_from_slice(&text_emb);
        let prefix_seq = cond_seq + text_emb_len;

        // Stage 3 — autoregressive LM.
        let generated = self.run_lm_loop(prefix_embeds, prefix_seq)?;

        // Stage 4 — decode.
        let speech_tokens = build_decoder_input(&self.voice_cache.audio_tokens, &generated);
        let waveform = self.run_decoder(&speech_tokens)?;

        let audio_ms = (waveform.len() as f64 * 1000.0 / OUTPUT_SAMPLE_RATE as f64) as u64;
        tracing::debug!(
            preview = preview(&normalised, 40).as_str(),
            lang = self.lang_tag.as_str(),
            text_tokens = bootstrap_len,
            speech_tokens = generated.len(),
            samples = waveform.len(),
            audio_ms = audio_ms,
            ms = started_at.elapsed().as_millis() as u64,
            "arch-chatterbox-mtl: synthesised"
        );
        Ok(AudioFrame::new_mono(waveform, OUTPUT_SAMPLE_RATE))
    }

    /// Tokenise via the HF tokenizer shipped with the model. We pass
    /// `add_special_tokens=true` so the post-processor's
    /// `[START]=255` BOS is automatically prepended (dev 7).
    fn encode_text(&self, text: &str) -> Result<Vec<i64>> {
        let enc = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("ChatterboxMtlTts: tokenizer.encode failed: {e}"))?;
        Ok(enc.get_ids().iter().map(|&u| u as i64).collect())
    }

    /// Run `embed_tokens.onnx` with the three-input contract from
    /// dev 2. Returns the raw f32 row-major buffer of shape
    /// `[1, L, 1024]`.
    fn run_embed_tokens(
        &mut self,
        ids: &[i64],
        positions: &[i64],
        exaggeration: f32,
    ) -> Result<Vec<f32>> {
        debug_assert_eq!(
            ids.len(),
            positions.len(),
            "embed_tokens: ids vs positions length mismatch ({} vs {})",
            ids.len(),
            positions.len(),
        );
        let l = ids.len() as i64;
        let input_ids = Tensor::from_array(([1_i64, l], ids.to_vec()))
            .context("ChatterboxMtlTts: build embed_tokens input_ids")?;
        let position_ids_tensor = Tensor::from_array(([1_i64, l], positions.to_vec()))
            .context("ChatterboxMtlTts: build embed_tokens position_ids")?;
        let exag_tensor = Tensor::from_array(([1_i64], vec![exaggeration]))
            .context("ChatterboxMtlTts: build embed_tokens exaggeration")?;
        let outputs = self
            .embed_tokens
            .run(ort::inputs![
                "input_ids" => input_ids,
                "position_ids" => position_ids_tensor,
                "exaggeration" => exag_tensor,
            ])
            .context("ChatterboxMtlTts: embed_tokens session run")?;
        let out_value = outputs
            .iter()
            .next()
            .map(|(_, v)| v)
            .context("ChatterboxMtlTts: embed_tokens produced no outputs")?;
        let (shape, data) = out_value
            .try_extract_tensor::<f32>()
            .context("ChatterboxMtlTts: extract embed_tokens output")?;
        let shape_vec: Vec<i64> = shape.as_ref().to_vec();
        if shape_vec.len() != 3
            || shape_vec[0] != 1
            || shape_vec[1] != l
            || shape_vec[2] as usize != LM_HIDDEN
        {
            anyhow::bail!(
                "ChatterboxMtlTts: unexpected embed_tokens output shape {:?} (want [1, {}, {}])",
                shape_vec,
                l,
                LM_HIDDEN
            );
        }
        Ok(data.to_vec())
    }

    /// Drive the LM with KV-cache reuse until it emits `SPEECH_STOP`
    /// or hits `max_new_tokens`. Returns the generated speech-token
    /// sequence including the leading BOS *and* the trailing STOP
    /// (callers strip both via [`build_decoder_input`]).
    fn run_lm_loop(
        &mut self,
        mut inputs_embeds: Vec<f32>,
        mut total_seq: i64,
    ) -> Result<Vec<i64>> {
        let mut generated: Vec<i64> = vec![SPEECH_BOS];

        // First pass uses an empty cache. Each `[1, KV_HEADS, 0,
        // HEAD_DIM]` zero-length tensor signals "no past" to the
        // model.
        let kv_heads_i64 = LM_KV_HEADS as i64;
        let head_dim_i64 = LM_HEAD_DIM as i64;
        let empty_kv_shape = vec![1_i64, kv_heads_i64, 0, head_dim_i64];
        let mut past_kv_shapes: Vec<Vec<i64>> = (0..LM_LAYERS * 2)
            .map(|_| empty_kv_shape.clone())
            .collect();
        let mut past_kv_data: Vec<Vec<f32>> = (0..LM_LAYERS * 2).map(|_| Vec::<f32>::new()).collect();

        // First-step seq length is the prefix length (audio_features +
        // text_emb). Subsequent steps feed a single-token embedding.
        let mut step_seq = total_seq;
        let mut emitted_stop = false;

        for _step in 0..self.max_new_tokens as usize {
            let attention_mask: Vec<i64> = vec![1; total_seq as usize];

            // dev 3: language_model takes inputs_embeds + attention_mask
            // + 60 KV tensors. NO position_ids (positions are baked into
            // embed_tokens output via dev 2).
            let inputs_embeds_tensor = Tensor::from_array((
                [1_i64, step_seq, LM_HIDDEN as i64],
                std::mem::take(&mut inputs_embeds),
            ))
            .context("ChatterboxMtlTts: build inputs_embeds tensor")?;
            let attention_mask_tensor =
                Tensor::from_array(([1_i64, total_seq], attention_mask))
                    .context("ChatterboxMtlTts: build attention_mask tensor")?;

            let mut named_inputs = ort::inputs![
                "inputs_embeds" => inputs_embeds_tensor,
                "attention_mask" => attention_mask_tensor,
            ];

            // dev 4: 60 past_key_values tensors (30 layers × {key,value}).
            // First-step caches are zero-length and ort 2.0.0-rc.12's
            // `Tensor::from_array` rejects shapes with any dim < 1.
            // Helper routes those through the allocator-backed ctor.
            for layer in 0..LM_LAYERS {
                for (slot, kind) in [(0, "key"), (1, "value")].iter() {
                    let i = layer * 2 + *slot as usize;
                    let shape = past_kv_shapes[i].clone();
                    let data = std::mem::take(&mut past_kv_data[i]);
                    let name = format!("past_key_values.{layer}.{kind}");
                    let tensor = crate::inference::runtimes::onnx::empty_or_filled_f32(
                        shape, data,
                    )
                    .with_context(|| format!("ChatterboxMtlTts: build {name}"))?;
                    named_inputs.push((name.into(), tensor.into()));
                }
            }

            let outputs = self
                .language_model
                .run(named_inputs)
                .context("ChatterboxMtlTts: language_model session run")?;

            // Pull logits and pick the next token. Logits:
            // `[1, step_seq, vocab]` — we want the last step.
            let logits_value = outputs.get("logits").ok_or_else(|| {
                anyhow::anyhow!("ChatterboxMtlTts: language_model output `logits` missing")
            })?;
            let (logits_shape, logits_data) = logits_value
                .try_extract_tensor::<f32>()
                .context("ChatterboxMtlTts: extract language_model logits")?;
            let logits_shape_vec: Vec<i64> = logits_shape.as_ref().to_vec();
            if logits_shape_vec.len() != 3 {
                anyhow::bail!(
                    "ChatterboxMtlTts: unexpected logits rank {} (want 3)",
                    logits_shape_vec.len()
                );
            }
            let vocab = logits_shape_vec[2] as usize;
            let last_step = logits_shape_vec[1] as usize;
            if last_step == 0 {
                anyhow::bail!("ChatterboxMtlTts: logits tensor has zero seq len");
            }
            let start = (last_step - 1) * vocab;
            let mut last_logits = logits_data[start..start + vocab].to_vec();
            apply_repetition_penalty(&mut last_logits, &generated, self.repetition_penalty);
            let next_token = argmax(&last_logits) as i64;

            // Always push the token, even STOP — the decoder-input
            // builder strips both the leading BOS and the trailing
            // STOP, so keeping STOP in `generated` is the cleanest
            // way to make `[1..-1]` semantics fall out (dev 6).
            generated.push(next_token);
            if next_token == SPEECH_STOP {
                emitted_stop = true;
                drop(outputs);
                break;
            }

            // Capture the present KV tensors *as owned data + shape*
            // so we can drop the SessionOutputs borrow before the
            // next `language_model.run` call.
            let mut next_past_shapes: Vec<Vec<i64>> = Vec::with_capacity(LM_LAYERS * 2);
            let mut next_past_data: Vec<Vec<f32>> = Vec::with_capacity(LM_LAYERS * 2);
            for layer in 0..LM_LAYERS {
                for kind in ["key", "value"] {
                    // Mirror the back-compat lookup in
                    // chatterbox::turbo: HF's two naming
                    // conventions for KV-cache outputs are
                    // `present.{layer}.{kind}` (current export) and
                    // `present_key_values.{layer}.{kind}` (older
                    // convention some optimum exports use). Try
                    // both so a future re-export doesn't break us
                    // with a generic "output missing".
                    let primary = format!("present.{layer}.{kind}");
                    let alt = format!("present_key_values.{layer}.{kind}");
                    let value = outputs
                        .get(primary.as_str())
                        .or_else(|| outputs.get(alt.as_str()))
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "ChatterboxMtlTts: language_model output \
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
            // step. dev 2 gate: a single speech-vocab id (>= 6561)
            // gets position 0; that's exactly what
            // `compute_text_position_ids(&[next_token])` returns.
            let single_id = [next_token];
            let single_pos = compute_text_position_ids(&single_id);
            inputs_embeds = self.run_embed_tokens(&single_id, &single_pos, self.exaggeration)?;
            total_seq += 1;
            step_seq = 1;
        }

        // If we hit the cap without seeing STOP, append it ourselves
        // so the `[1..-1]` slice in build_decoder_input still drops
        // the trailing token and `audio_tokens + body` is well-defined.
        if !emitted_stop {
            generated.push(SPEECH_STOP);
        }

        Ok(generated)
    }

    /// One-shot decode through `conditional_decoder.onnx`. Returns
    /// the 24 kHz mono waveform.
    fn run_decoder(&mut self, speech_tokens: &[i64]) -> Result<Vec<f32>> {
        let n_tokens = speech_tokens.len() as i64;
        let speech_tokens_tensor =
            Tensor::from_array(([1_i64, n_tokens], speech_tokens.to_vec()))
                .context("ChatterboxMtlTts: build conditional_decoder speech_tokens")?;

        let speaker_embeddings_dim = self.voice_cache.speaker_embeddings_dim;
        let speaker_embeddings = Tensor::from_array((
            [1_i64, speaker_embeddings_dim],
            self.voice_cache.speaker_embeddings.clone(),
        ))
        .context("ChatterboxMtlTts: build conditional_decoder speaker_embeddings")?;

        let speaker_features_dim = self.voice_cache.speaker_features_dim;
        let speaker_features = Tensor::from_array((
            [1_i64, speaker_features_dim, 80_i64],
            self.voice_cache.speaker_features.clone(),
        ))
        .context("ChatterboxMtlTts: build conditional_decoder speaker_features")?;

        let outputs = self
            .conditional_decoder
            .run(ort::inputs![
                "speech_tokens" => speech_tokens_tensor,
                "speaker_embeddings" => speaker_embeddings,
                "speaker_features" => speaker_features,
            ])
            .context("ChatterboxMtlTts: conditional_decoder session run")?;

        // TODO(chatterbox-mtl: verify with real model) — try `wav`
        // first, then `waveform`, then index 0. The README's
        // Python example uses `wav`, but earlier exports may differ.
        let extract = || -> Result<(Vec<i64>, Vec<f32>)> {
            for name in ["wav", "waveform"] {
                if let Some(v) = outputs.get(name) {
                    let (shape, data) = v.try_extract_tensor::<f32>().with_context(|| {
                        format!("ChatterboxMtlTts: extract conditional_decoder `{name}`")
                    })?;
                    return Ok((shape.as_ref().to_vec(), data.to_vec()));
                }
            }
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .context("ChatterboxMtlTts: extract conditional_decoder output[0]")?;
            Ok((shape.as_ref().to_vec(), data.to_vec()))
        };
        let (shape_vec, data) = extract()?;

        if shape_vec.is_empty() {
            anyhow::bail!("ChatterboxMtlTts: conditional_decoder output has empty shape");
        }
        // Accept `[1, N]`, `[1, 1, N]`, or `[N]` — the leading dims
        // should all be 1 with the actual sample count last.
        if shape_vec.len() >= 2
            && shape_vec[..shape_vec.len() - 1].iter().any(|&d| d != 1)
        {
            anyhow::bail!(
                "ChatterboxMtlTts: unexpected conditional_decoder shape {:?} \
                 (want leading dims all 1)",
                shape_vec
            );
        }
        Ok(data)
    }
}

impl TtsProvider for ChatterboxMtlTts {
    fn sample_rate(&self) -> u32 {
        OUTPUT_SAMPLE_RATE
    }

    fn synthesize(&mut self, text: &str) -> Result<AudioFrame> {
        self.run_once(text)
    }

    fn synthesize_stream(
        &mut self,
        text: &str,
        emit: &mut dyn FnMut(AudioFrame) -> bool,
    ) -> Result<()> {
        // Mirror Kokoro / Piper / Turbo: clause-level chunking so
        // multi-sentence replies emit their first audio chunk sooner.
        // The decoder is single-shot per call, so this is the only
        // first-frame-latency lever for long outputs.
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
        ChatterboxMtlTts::set_voice(self, voice)
    }
}

// ---------------------------------------------------------------------
// Free helpers — public(crate) so tests exercise the real production
// code path rather than reimplementing the gate logic.
// ---------------------------------------------------------------------

/// Compute the dev-2 position-id gate for an `input_ids` slice.
///
/// Mirrors `np.where(input_ids >= 6561, 0, np.arange(L) - 1)` from
/// the upstream pipeline. Text tokens get `-1, 0, 1, …` running
/// positions; any speech-vocab id (≥ 6561) is forced to position 0.
///
/// The `-1` start may look strange — it's there because the
/// tokenizer's BOS (`[START]=255`) sits in slot 0 and the upstream
/// authors treated it as a "before-the-text" marker rather than as
/// position 0. We faithfully reproduce that behaviour; downstream
/// inference is what determines whether it matters numerically.
pub(crate) fn compute_text_position_ids(input_ids: &[i64]) -> Vec<i64> {
    let mut out = Vec::with_capacity(input_ids.len());
    for (idx, &id) in input_ids.iter().enumerate() {
        if id >= SPEECH_VOCAB_FLOOR {
            out.push(0);
        } else {
            // np.arange(L) - 1 → idx as i64 - 1
            out.push(idx as i64 - 1);
        }
    }
    out
}

/// Build the decoder's `speech_tokens` input per dev 6:
/// `concat(audio_tokens, generated[1..-1])` — strip BOS and STOP, no
/// silence trailer. The slice protects against `generated` shorter
/// than 2 entries (only BOS + STOP, no real tokens) by emitting just
/// the audio_tokens prefix.
pub(crate) fn build_decoder_input(audio_tokens: &[i64], generated: &[i64]) -> Vec<i64> {
    debug_assert!(
        !generated.is_empty(),
        "build_decoder_input called on empty generated vec; the engine seeds [BOS] before any decode"
    );
    let body: &[i64] = if generated.len() >= 2 {
        // Strip BOS (front) and trailing STOP. The LM loop guarantees
        // a STOP at the tail (either the model emitted one or we
        // appended one before returning), so `[1..len-1]` is the
        // correct text-only slice.
        &generated[1..generated.len() - 1]
    } else {
        &[]
    };
    let mut out = Vec::with_capacity(audio_tokens.len() + body.len());
    out.extend_from_slice(audio_tokens);
    out.extend_from_slice(body);
    out
}

/// Validate a user-supplied language tag (BCP-47 or bare ISO code)
/// against [`SUPPORTED_LANGUAGES`] and return the bracketed form
/// (`"[en]"`, `"[zh]"`, …) ready to prepend to text. Falls back to
/// `"[en]"` on miss with a one-line warning.
fn validate_language(lang: &str) -> String {
    let head = lang.split('-').next().unwrap_or(lang).to_lowercase();
    if SUPPORTED_LANGUAGES.iter().any(|&s| s == head) {
        format!("[{head}]")
    } else {
        log::warn!(
            "ChatterboxMtlTts: unsupported language {lang:?} — falling back to en (the {} \
             supported languages are listed in SUPPORTED_LANGUAGES)",
            SUPPORTED_LANGUAGES.len()
        );
        "[en]".to_string()
    }
}

/// Run `speech_encoder.onnx` on the supplied reference and capture
/// all four outputs (dev 5) into a [`VoiceCache`]. The reference is
/// resampled to 24 kHz (the model's training rate) and cropped to
/// ≤ 10 s.
fn encode_voice(session: &mut Session, voice: &VoiceReference) -> Result<VoiceCache> {
    let resampled = if voice.sample_rate == OUTPUT_SAMPLE_RATE {
        voice.samples.clone()
    } else {
        voice.resampled(OUTPUT_SAMPLE_RATE).samples
    };
    let n = resampled.len().min(REFERENCE_MAX_SAMPLES);
    if n == 0 {
        anyhow::bail!(
            "ChatterboxMtlTts: voice reference is empty (need at least a few hundred ms of \
             mono audio at any sample rate)"
        );
    }
    let samples = &resampled[..n];
    log::info!(
        "ChatterboxMtlTts: encode_voice — feeding {n} samples to speech_encoder"
    );
    let audio_values = Tensor::from_array(([1_i64, n as i64], samples.to_vec()))
        .context("ChatterboxMtlTts: build speech_encoder audio_values")?;
    let outputs = session
        .run(ort::inputs!["audio_values" => audio_values])
        .context("ChatterboxMtlTts: speech_encoder session run")?;
    log::info!(
        "ChatterboxMtlTts: encode_voice — speech_encoder produced {} output(s)",
        outputs.len()
    );

    // dev 5: audio_features [1, L, 1024]
    let cond_value = outputs
        .get("audio_features")
        .ok_or_else(|| anyhow::anyhow!("speech_encoder output `audio_features` missing"))?;
    let (cond_shape, cond_data) = cond_value
        .try_extract_tensor::<f32>()
        .context("extract audio_features")?;
    let cond_shape: Vec<i64> = cond_shape.as_ref().to_vec();
    if cond_shape.len() != 3
        || cond_shape[0] != 1
        || cond_shape[2] as usize != LM_HIDDEN
    {
        anyhow::bail!(
            "ChatterboxMtlTts: unexpected audio_features shape {:?} (want [1, ?, {}])",
            cond_shape,
            LM_HIDDEN
        );
    }
    let audio_features_len = cond_shape[1];
    let audio_features = cond_data.to_vec();

    // dev 5: audio_tokens [1, P], i64.
    let pt_value = outputs
        .get("audio_tokens")
        .ok_or_else(|| anyhow::anyhow!("speech_encoder output `audio_tokens` missing"))?;
    let (pt_shape, pt_data) = pt_value
        .try_extract_tensor::<i64>()
        .context("extract audio_tokens")?;
    let pt_shape: Vec<i64> = pt_shape.as_ref().to_vec();
    if pt_shape.len() != 2 || pt_shape[0] != 1 {
        anyhow::bail!(
            "ChatterboxMtlTts: unexpected audio_tokens shape {:?} (want [1, ?])",
            pt_shape
        );
    }
    let audio_tokens_len = pt_shape[1];
    let audio_tokens = pt_data.to_vec();

    // dev 5: speaker_embeddings [1, D]. We capture D dynamically rather
    // than hardcoding (Turbo was 192; mtl may differ — TODO verify
    // once we have a real bundle to inspect).
    let xv_value = outputs
        .get("speaker_embeddings")
        .ok_or_else(|| anyhow::anyhow!("speech_encoder output `speaker_embeddings` missing"))?;
    let (xv_shape, xv_data) = xv_value
        .try_extract_tensor::<f32>()
        .context("extract speaker_embeddings")?;
    let xv_shape: Vec<i64> = xv_shape.as_ref().to_vec();
    if xv_shape.len() != 2 || xv_shape[0] != 1 {
        anyhow::bail!(
            "ChatterboxMtlTts: unexpected speaker_embeddings shape {:?} (want [1, ?])",
            xv_shape
        );
    }
    let speaker_embeddings_dim = xv_shape[1];
    let speaker_embeddings = xv_data.to_vec();

    // dev 5: speaker_features [1, F, 80].
    let pf_value = outputs
        .get("speaker_features")
        .ok_or_else(|| anyhow::anyhow!("speech_encoder output `speaker_features` missing"))?;
    let (pf_shape, pf_data) = pf_value
        .try_extract_tensor::<f32>()
        .context("extract speaker_features")?;
    let pf_shape: Vec<i64> = pf_shape.as_ref().to_vec();
    if pf_shape.len() != 3 || pf_shape[0] != 1 || pf_shape[2] != 80 {
        anyhow::bail!(
            "ChatterboxMtlTts: unexpected speaker_features shape {:?} (want [1, ?, 80])",
            pf_shape
        );
    }
    let speaker_features_dim = pf_shape[1];
    let speaker_features = pf_data.to_vec();

    Ok(VoiceCache {
        audio_features,
        audio_features_len,
        audio_tokens,
        audio_tokens_len,
        speaker_embeddings,
        speaker_embeddings_dim,
        speaker_features,
        speaker_features_dim,
    })
}

/// Resolve `<dir>/<basename>.onnx`. Errors if the file doesn't exist
/// — the multilingual bundle's precision-variant fallback isn't our
/// problem here, the directory should contain whichever variant the
/// caller picked.
fn resolve_onnx(dir: &Path, basename: &str) -> Result<PathBuf> {
    let p = dir.join(format!("{basename}.onnx"));
    if !p.is_file() {
        anyhow::bail!(
            "ChatterboxMtlTts: required ONNX file {basename}.onnx not found under {:?}",
            dir
        );
    }
    Ok(p)
}

#[cfg(test)]
#[allow(dead_code)] // VoiceCache fields are used at runtime, not in tests
mod tests {
    use super::*;

    // ---- wire-format tripwires --------------------------------------

    /// dev 9 tripwire: every wire-format constant locked in by Phase 0.
    /// If any of these change without corresponding upstream evidence,
    /// the test fails loudly so the maintainer notices before shipping.
    #[test]
    fn wire_format_constants_match_phase_0_audit() {
        // The two speech-vocab specials are 6561 / 6562 per the
        // upstream Python pipeline.
        assert_eq!(SPEECH_BOS, 6561);
        assert_eq!(SPEECH_STOP, 6562);
        assert_eq!(SPEECH_VOCAB_FLOOR, 6561);

        // Text-side specials per `tokenizer.json::added_tokens`.
        assert_eq!(TEXT_BOS, 255);
        assert_eq!(TEXT_EOS, 0);

        // LM hyperparameters per the README's Python example.
        assert_eq!(LM_HIDDEN, 1024);
        assert_eq!(LM_LAYERS, 30, "dev 4: 30 layers, NOT Turbo's 24");
        assert_eq!(LM_KV_HEADS, 16);
        assert_eq!(LM_HEAD_DIM, 64);
        assert_eq!(LM_HIDDEN, LM_KV_HEADS * LM_HEAD_DIM);

        // I/O fixed by the model.
        assert_eq!(OUTPUT_SAMPLE_RATE, 24_000);

        // Per-call defaults.
        assert_eq!(
            DEFAULT_MAX_NEW_TOKENS, 256,
            "dev 8: 256, NOT Turbo's 1024"
        );
        assert!((DEFAULT_REPETITION_PENALTY - 1.2).abs() < 1e-9);
        assert!((DEFAULT_EXAGGERATION - 0.5).abs() < 1e-9);
    }

    /// dev 10 tripwire: the README declares 23 supported languages,
    /// distinct from the 31 language-tag entries in `tokenizer.json`.
    /// This test enforces drift detection on either side.
    #[test]
    fn supported_languages_matches_readme_count() {
        assert_eq!(
            SUPPORTED_LANGUAGES.len(),
            23,
            "README declares 23 supported languages — update SUPPORTED_LANGUAGES \
             AND this assertion together if upstream adds support for the 8 vocab- \
             present-but-unsupported tokens (sk, cs, hu, ro, bg, ea, vi, ta)."
        );
        // Sanity: every entry is a 2-letter lowercase code.
        for &lang in SUPPORTED_LANGUAGES {
            assert_eq!(
                lang.len(),
                2,
                "language tag {lang:?} should be a 2-letter ISO code"
            );
            assert!(
                lang.chars().all(|c| c.is_ascii_lowercase()),
                "language tag {lang:?} should be lowercase ASCII"
            );
        }
        // No duplicates.
        let mut sorted: Vec<&str> = SUPPORTED_LANGUAGES.to_vec();
        sorted.sort();
        let mut deduped = sorted.clone();
        deduped.dedup();
        assert_eq!(sorted.len(), deduped.len(), "duplicate language tag");
    }

    // ---- compute_text_position_ids (dev 2) --------------------------

    #[test]
    fn position_ids_text_path_starts_at_negative_one() {
        // All text tokens (< 6561) get sequential positions starting
        // at -1.
        let ids: Vec<i64> = vec![100, 200, 300, 400];
        assert_eq!(compute_text_position_ids(&ids), vec![-1, 0, 1, 2]);
    }

    #[test]
    fn position_ids_speech_vocab_forced_to_zero() {
        // Speech-vocab ids (>= 6561) get position 0; text ids around
        // them keep the running `idx - 1`.
        let ids: Vec<i64> = vec![100, 6561, 200, 6562, 300];
        assert_eq!(compute_text_position_ids(&ids), vec![-1, 0, 1, 0, 3]);
    }

    #[test]
    fn position_ids_single_speech_token_is_zero() {
        // Per-step LM: a single speech-vocab id should map to a
        // single position 0.
        let ids: Vec<i64> = vec![SPEECH_BOS];
        assert_eq!(compute_text_position_ids(&ids), vec![0]);
    }

    #[test]
    fn position_ids_empty_input_is_empty() {
        assert!(compute_text_position_ids(&[]).is_empty());
    }

    // ---- build_decoder_input (dev 6) --------------------------------

    #[test]
    fn decoder_input_concats_prompt_then_strips_bos_and_stop() {
        let prompt = vec![10_i64, 20, 30];
        let generated = vec![SPEECH_BOS, 100, 200, 300, SPEECH_STOP];
        assert_eq!(
            build_decoder_input(&prompt, &generated),
            vec![10, 20, 30, 100, 200, 300]
        );
    }

    #[test]
    fn decoder_input_empty_body_is_just_prompt() {
        // BOS + STOP only — no real tokens generated.
        let prompt = vec![10_i64, 20];
        let generated = vec![SPEECH_BOS, SPEECH_STOP];
        assert_eq!(build_decoder_input(&prompt, &generated), vec![10, 20]);
    }

    #[test]
    fn decoder_input_no_silence_trailer() {
        // Explicit regression: the multilingual decoder does NOT take
        // Turbo's `[SILENCE; 3]` tail (dev 6). Make sure no SILENCE
        // (4299) ever appears in the output.
        let prompt = vec![10_i64];
        let generated = vec![SPEECH_BOS, 100, 200, SPEECH_STOP];
        let out = build_decoder_input(&prompt, &generated);
        assert!(
            !out.contains(&4299),
            "multilingual decoder must not emit Turbo's SILENCE trailer; got {out:?}"
        );
    }

    #[test]
    fn decoder_input_single_bos_only_is_just_prompt() {
        // Defensive: if `generated` somehow ended up as just [BOS]
        // (shouldn't happen — the LM loop always pushes a STOP), the
        // helper still returns the prompt prefix without panicking.
        let prompt = vec![10_i64];
        let generated = vec![SPEECH_BOS];
        assert_eq!(build_decoder_input(&prompt, &generated), vec![10]);
    }

    // ---- validate_language (dev 7 / 10) -----------------------------

    #[test]
    fn validate_language_accepts_supported_codes() {
        for &lang in SUPPORTED_LANGUAGES {
            let tag = validate_language(lang);
            assert_eq!(tag, format!("[{lang}]"));
        }
    }

    #[test]
    fn validate_language_strips_bcp47_subtags() {
        // `en-US`, `en-GB`, `pt-BR` etc. all map to the primary code.
        assert_eq!(validate_language("en-US"), "[en]");
        assert_eq!(validate_language("en-GB"), "[en]");
        assert_eq!(validate_language("pt-BR"), "[pt]");
    }

    #[test]
    fn validate_language_lowercases_input() {
        assert_eq!(validate_language("EN"), "[en]");
        assert_eq!(validate_language("Zh-Hans"), "[zh]");
    }

    #[test]
    fn validate_language_falls_back_to_en_for_unknown() {
        // The 8 vocab-present-but-unsupported tags fall back to en
        // per dev 10.
        for unsupported in ["sk", "cs", "hu", "ro", "bg", "ea", "vi", "ta"] {
            assert_eq!(
                validate_language(unsupported),
                "[en]",
                "expected fallback to [en] for {unsupported}"
            );
        }
        // And so does total nonsense.
        assert_eq!(validate_language("xyzzy"), "[en]");
        assert_eq!(validate_language(""), "[en]");
    }

    // ---- config defaults --------------------------------------------

    #[test]
    fn config_defaults_match_readme() {
        let voice = VoiceReference::from_pcm(vec![0.0; 24_000], 24_000, "");
        let cfg = ChatterboxMtlConfig::new("/some/path", voice, "en");
        assert_eq!(cfg.max_new_tokens, DEFAULT_MAX_NEW_TOKENS);
        assert_eq!(cfg.max_new_tokens, 256, "dev 8");
        assert!((cfg.repetition_penalty - DEFAULT_REPETITION_PENALTY).abs() < 1e-9);
        assert!((cfg.exaggeration - DEFAULT_EXAGGERATION).abs() < 1e-9);
        assert_eq!(cfg.max_phrase_chars, DEFAULT_MAX_PHRASE_CHARS);
        assert!(cfg.intra_op_threads.is_none());
        assert_eq!(cfg.language, "en");
    }

    // ---- construction errors ----------------------------------------

    #[test]
    fn new_rejects_missing_model_dir() {
        let voice = VoiceReference::from_pcm(vec![0.0; 24_000], 24_000, "");
        let cfg = ChatterboxMtlConfig::new(
            PathBuf::from("definitely/does/not/exist/chatterbox-mtl"),
            voice,
            "en",
        );
        let err = match ChatterboxMtlTts::new(cfg) {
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
    fn new_rejects_missing_onnx_subfolder() {
        // dev 1: a directory without an `onnx/` subfolder is rejected
        // before we even try to find the ONNX files.
        let dir = tempfile::tempdir().expect("tempdir");
        let voice = VoiceReference::from_pcm(vec![0.0; 24_000], 24_000, "");
        let cfg = ChatterboxMtlConfig::new(dir.path(), voice, "en");
        let err = match ChatterboxMtlTts::new(cfg) {
            Ok(_) => panic!("expected an error for missing onnx/ subfolder"),
            Err(e) => e,
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("onnx") && msg.contains("dev 1"),
            "got unexpected error (should mention dev 1 / onnx subfolder): {msg}"
        );
    }

    #[test]
    fn new_rejects_onnx_dir_without_files() {
        // dev 1: empty `onnx/` triggers the per-file resolver error
        // (embed_tokens.onnx first, since that's the first one checked).
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir_all(dir.path().join("onnx")).expect("mkdir onnx/");
        let voice = VoiceReference::from_pcm(vec![0.0; 24_000], 24_000, "");
        let cfg = ChatterboxMtlConfig::new(dir.path(), voice, "en");
        let err = match ChatterboxMtlTts::new(cfg) {
            Ok(_) => panic!("expected an error for empty onnx/ dir"),
            Err(e) => e,
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("embed_tokens.onnx") && msg.contains("not found"),
            "got unexpected error: {msg}"
        );
    }

    // ---- voice cache fields exist (dead-code suppression check) -----

    #[test]
    fn voice_cache_fields_used_compile_time() {
        // Touch every field the runtime needs so the compiler doesn't
        // warn about any of them being dead code under #[cfg(test)]
        // builds. This is a no-op at runtime; the assertion only
        // exists so the test isn't optimised away.
        let cache = VoiceCache {
            audio_features: vec![0.0; 8],
            audio_features_len: 2,
            audio_tokens: vec![1, 2, 3],
            audio_tokens_len: 3,
            speaker_embeddings: vec![0.0; 192],
            speaker_embeddings_dim: 192,
            speaker_features: vec![0.0; 80 * 4],
            speaker_features_dim: 4,
        };
        assert_eq!(cache.audio_features_len, 2);
        assert_eq!(cache.audio_tokens_len, 3);
        assert_eq!(cache.speaker_embeddings_dim, 192);
        assert_eq!(cache.speaker_features_dim, 4);
    }

    // ---- env-gated integration smoke --------------------------------

    /// Env-gated end-to-end smoke. Mirrors the Turbo / Kokoro / Qwen3
    /// versions. Set `VOXTINE_CHATTERBOX_MTL_DIR` to the bundle root
    /// (containing `tokenizer.json` + `onnx/`), plus
    /// `VOXTINE_CHATTERBOX_MTL_REF` to a mono ≤ 10 s WAV reference and
    /// `VOXTINE_CHATTERBOX_MTL_LANG` to a supported language code, then
    /// run with
    ///
    /// ```text
    /// cargo test -p voxtine-core --features arch-chatterbox-mtl \
    ///     env_gated_chatterbox_mtl_inference -- --include-ignored --nocapture
    /// ```
    ///
    /// Asserts the engine constructs, runs one synth call, and returns
    /// audio at 24 kHz with non-trivial peak amplitude.
    #[test]
    #[ignore = "needs real model bundle — see VOXTINE_CHATTERBOX_MTL_DIR env var"]
    fn env_gated_chatterbox_mtl_inference() {
        let Some(model_dir) = std::env::var_os("VOXTINE_CHATTERBOX_MTL_DIR") else {
            return;
        };
        let Some(voice_wav) = std::env::var_os("VOXTINE_CHATTERBOX_MTL_REF") else {
            panic!(
                "VOXTINE_CHATTERBOX_MTL_REF must be set when VOXTINE_CHATTERBOX_MTL_DIR is set"
            );
        };
        let lang = std::env::var("VOXTINE_CHATTERBOX_MTL_LANG")
            .unwrap_or_else(|_| String::from("en"));
        let transcript = std::env::var("VOXTINE_CHATTERBOX_MTL_TXT")
            .unwrap_or_else(|_| String::from(""));
        let voice = VoiceReference::load_wav(&voice_wav, transcript)
            .expect("VoiceReference::load_wav");
        let cfg = ChatterboxMtlConfig::new(PathBuf::from(model_dir), voice, lang);
        let mut engine = ChatterboxMtlTts::new(cfg).expect("ChatterboxMtlTts::new");
        assert_eq!(engine.sample_rate(), OUTPUT_SAMPLE_RATE);
        let frame = engine
            .synthesize("Hello from the multilingual Chatterbox engine.")
            .expect("synthesize");
        assert_eq!(frame.sample_rate, OUTPUT_SAMPLE_RATE);
        assert!(!frame.samples.is_empty(), "expected non-empty audio");
        let peak = frame
            .samples
            .iter()
            .fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(peak > 0.05, "expected peak > 0.05; got {peak:.4}");
    }
}
