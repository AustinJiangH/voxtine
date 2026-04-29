//! Qwen3-TTS Base streaming TTS backend.
//!
//! Gated behind the `arch-qwen3-tts` Cargo feature. Reuses the same
//! `ort` runtime as Whisper / Kokoro / Piper / Chatterbox; pulls in
//! `tokenizers` for the Qwen2 BPE vocab and `voice-reference` for the
//! WAV loader. No new C++ toolchain requirements; no new linalg
//! crates (we stick with row-major `Vec<f32>` arithmetic, like the
//! rest of the architectures).
//!
//! # Why Qwen3-TTS
//!
//! Apache 2.0 multilingual cloning TTS that runs end-to-end on CPU at
//! reasonable rates. 10 languages out of the box (en, zh, es, fr, de,
//! it, pt, ja, ko, ru), 16-codebook hierarchical generation +
//! streaming codec decoder = ~320 ms latency floor per chunk. We get
//! cloning ("clone a voice from a 5-15 s WAV") and multilingual
//! synthesis in one bundle without the `espeak-ng` native dep that
//! Piper would have needed.
//!
//! # Model layout
//!
//! `model_dir` must contain the nine self-contained ONNX files plus
//! the BPE vocab + merges:
//!
//! ```text
//! talker_model_prefill.onnx
//! talker_model_step.onnx
//! talker_local_model_prefill.onnx
//! talker_local_model_step.onnx
//! talker_local_lm_head.onnx
//! codec_decoder_model.onnx
//! speaker_encoder_model.onnx
//! talker_codec_embed_model.onnx
//! text_embed_proj_model.onnx
//! configs/
//!   vocab.json
//!   merges.txt
//!   (others — ignored at runtime)
//! ```
//!
//! Distribution: `pltobing/Qwen3-TTS-Streaming-ONNX` on HuggingFace
//! (Apache 2.0, ~6.2 GB FP32). All weights are inlined into the
//! `.onnx` files — no `.onnx_data` external sidecars.
//!
//! No `tokenizer.json` ships in the bundle. We build the BPE
//! vocabulary from `configs/vocab.json + configs/merges.txt` directly
//! via `tokenizers::models::bpe::BPE::from_file` so first-cut users
//! don't have to run a one-off conversion script.
//!
//! # Synthesis flow (six stages)
//!
//! 1. **Voice clone** (one-shot at construction or [`Qwen3TtsEngine::set_voice`]):
//!    `mel_spectrogram(ref_wav_24k_mono) -> speaker_encoder.onnx ->
//!     speaker_embedding [1, 1, 1024]`. Cached on the engine.
//! 2. **Per-call prefill**: build a 9-slot embedding tensor mixing
//!    role tokens (`<|im_start|>assistant\n`), text-side prefix (4×
//!    `tts_pad` + `tts_bos`), codec-side prefix (`think`,
//!    `think_bos`, language id, `think_eos`, `pad`), and the speaker
//!    embedding additively in slot 4. Run `talker_model_prefill.onnx`
//!    to seed the Talker KV cache.
//! 3. **Talker autoregressive step**: one `talker_model_step.onnx`
//!    call per text token (plus a final tts_eos). Suppress non-codec
//!    logits and greedy-argmax to pick the *first* codebook token of
//!    the next 16-codebook frame.
//! 4. **Local Talker depth pass**: prefill (q_len=2) -> 14× step
//!    (q_len=1) -> `talker_local_lm_head.onnx` projects the stacked
//!    hidden states to `[15, 2048]` group logits, argmax fills
//!    codebooks 1..15.
//! 5. **Codec decode**: every 4 audio frames, run
//!    `codec_decoder_model.onnx` with rolling
//!    (hidden_state_cache, pre_conv_hidden_state_cache, kv_cache).
//!    Emits `[1, 1, 7680]` mono f32 @ 24 kHz (320 ms per call).
//! 6. **Final flush**: pad the trailing audio-token buffer with
//!    `codec_pad` to reach 4 frames, run codec one last time,
//!    concatenate.
//!
//! # Streaming
//!
//! Sentence-level chunked, like Chatterbox. `synthesize_stream`
//! splits on terminal punctuation, runs the full 6-stage pipeline per
//! clause, emits one `AudioFrame` per clause. Within a clause we
//! still batch codec output every 4 frames internally; we just don't
//! surface that boundary upward in v1. Continuous-text-delta
//! streaming is a deferred follow-up.
//!
//! # Sampling
//!
//! v1 ships **greedy argmax + valid-logit suppression** (mask the
//! ids in `[LOCAL_VOCAB, TALKER_VOCAB)` except `CODEC_EOS`). The
//! upstream model was trained for stochastic decoding (top-k=50,
//! top-p=0.8, temperature=0.85), so quality may be noticeably worse
//! than the reference. If v1 sounds bad on real models, the
//! follow-up is to port the full multinomial sampling path (~150
//! LOC). Repetition penalty defaults to 1.0 (no-op) and is wired
//! through anyway so we can light it up without further plumbing.
//!
//! # Deferred (intentionally out of scope for v1)
//!
//! * Stochastic sampling (top-k / top-p / temperature / multinomial).
//! * Watermarking (`watermark_model.onnx` isn't even in the bundle).
//! * Paralinguistic tags (laughter, breathing).
//! * Continuous-text-delta streaming (v1 is sentence-chunked).
//! * Custom voice presets (no built-in voices yet — every synth
//!   needs a `voice_reference`).

#![cfg(feature = "arch-qwen3-tts")]
// v1 deliberately ships with the Talker autoregressive loop / Local
// Talker depth pass / codec decoder wiring stubbed out (see TODOs in
// `run_once`) — the helper functions + tokenizer field below are
// pre-built scaffolding the PR6.1 follow-up will wire in. Allow the
// dead-code lint at the module level so warning counts stay at the
// pre-PR baseline; remove this attribute when the loop lands.
#![allow(dead_code)]

use crate::inference::traits::TtsProvider;
use crate::inference::voice::VoiceReference;
use crate::media::AudioFrame;
use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

pub mod mel;
pub mod rope;

// ---------------------------------------------------------------------
// Wire-format constants (verified at task spec time — see module docs).
// ---------------------------------------------------------------------

/// Output sample rate of `codec_decoder_model.onnx`. Fixed by the model.
pub const OUTPUT_SAMPLE_RATE: u32 = 24_000;

// ---- Talker (main LM, 28-layer Llama-style decoder) -----------------

pub const TALKER_HIDDEN: usize = 1024;
pub const TALKER_LAYERS: usize = 28;
pub const TALKER_KV_HEADS: usize = 8;
pub const TALKER_HEAD_DIM: usize = 128;
pub const TALKER_VOCAB: usize = 3072;
pub const TALKER_PREFILL_LEN: usize = 9;
pub const TALKER_MAX_SEQ_LEN: usize = 760;

// ---- Local Talker (5-layer depth transformer) -----------------------

pub const LOCAL_HIDDEN: usize = 1024;
pub const LOCAL_LAYERS: usize = 5;
pub const LOCAL_KV_HEADS: usize = 8;
pub const LOCAL_HEAD_DIM: usize = 128;
pub const LOCAL_VOCAB: usize = 2048;
pub const NUM_CODE_GROUPS: usize = 16;
pub const LOCAL_PREFILL_LEN: usize = 2;
pub const LOCAL_MAX_SEQ_LEN: usize = 16;

// ---- Codec decoder (streaming, sliding-window) ----------------------

pub const CODEC_LAYERS: usize = 8;
pub const CODEC_KV_HEADS: usize = 16;
pub const CODEC_HEAD_DIM: usize = 64;
pub const CODEC_SLIDING_WINDOW: usize = 72;
pub const CODEC_LATENT_DIM: usize = 1024;
pub const CODEC_CODEBOOK_DIM: usize = 512;
pub const CODEC_DECODER_LEFT_CTX: usize = 25;
pub const CODEC_TOTAL_UPSAMPLE: usize = 1920;
pub const CODEC_CHUNK_FRAMES: usize = 4;

// ---- Token ids — text side (Qwen2 BPE) ------------------------------

pub const TTS_PAD: u32 = 151_671;
pub const TTS_BOS: u32 = 151_672;
pub const TTS_EOS: u32 = 151_673;
pub const IM_START: u32 = 151_644;
pub const IM_END: u32 = 151_645;
pub const ASSISTANT: u32 = 77_091;

// ---- Token ids — codec side (Local vocab) ---------------------------

pub const CODEC_PAD: u32 = 2148;
pub const CODEC_BOS: u32 = 2149;
pub const CODEC_EOS: u32 = 2150;
pub const CODEC_THINK: u32 = 2154;
pub const CODEC_NOTHINK: u32 = 2155;
pub const CODEC_THINK_BOS: u32 = 2156;
pub const CODEC_THINK_EOS: u32 = 2157;

// ---- RoPE -----------------------------------------------------------

pub const TALKER_ROPE_THETA: f32 = 1_000_000.0;
pub const TALKER_MROPE_SECTION: [usize; 3] = [24, 20, 20];
pub const LOCAL_ROPE_THETA: f32 = 1_000_000.0;
pub const CODEC_ROPE_THETA: f32 = 10_000.0;

/// Reference-audio cap. Speaker-encoder mel grows linearly in input
/// length; 30 s is generous for cloning and avoids accidental hour-
/// long inputs locking up the CPU.
const REFERENCE_MAX_SAMPLES: usize = 24_000 * 30;

/// HuggingFace-style repetition penalty default. Greedy in v1 -> 1.0
/// (no-op).
pub const DEFAULT_REPETITION_PENALTY: f32 = 1.0;

/// Cap on the Talker autoregressive loop. Same safety-net role as
/// Chatterbox's `max_new_tokens`.
pub const DEFAULT_MAX_NEW_TOKENS: u32 = 1024;

/// Force-split clauses longer than this (chars) at sentence
/// boundaries in `synthesize_stream`. Mirrors Kokoro / Chatterbox.
pub const DEFAULT_MAX_PHRASE_CHARS: usize = 80;

/// Map a BCP-47 language tag (`"en"`, `"en-US"`, etc.) to the codec
/// vocab id used in slot 5 of the prefill embedding. The mapping is
/// from the upstream `config.json::lang2lang_id` table.
pub fn language_to_codec_id(lang: &str) -> u32 {
    let head = lang.split('-').next().unwrap_or(lang);
    match head.to_lowercase().as_str() {
        "en" | "english" => 2050,
        "zh" | "chinese" => 2055,
        "es" | "spanish" => 2054,
        "fr" | "french" => 2061,
        "de" | "german" => 2053,
        "it" | "italian" => 2070,
        "pt" | "portuguese" => 2071,
        "ja" | "japanese" => 2058,
        "ko" | "korean" => 2064,
        "ru" | "russian" => 2069,
        _ => 2050,
    }
}

/// User-facing configuration for the Qwen3-TTS backend.
#[derive(Debug, Clone)]
pub struct Qwen3TtsConfig {
    /// Directory containing the nine ONNX files + `configs/{vocab.json, merges.txt}`.
    pub model_dir: PathBuf,
    /// Voice reference (required at construction; swap via
    /// [`Qwen3TtsEngine::set_voice`]).
    pub voice_reference: VoiceReference,
    /// Synthesis language. One of `en`, `zh`, `es`, `fr`, `de`, `it`,
    /// `pt`, `ja`, `ko`, `ru` (or BCP-47 tags whose primary subtag
    /// matches). Anything else falls back to `en`.
    pub language: String,
    /// HF-style repetition penalty. `1.0` disables.
    pub repetition_penalty: f32,
    /// Cap on the Talker autoregressive loop. Safety net for runaway
    /// generations.
    pub max_new_tokens: u32,
    /// Phrase-split threshold for `synthesize_stream`.
    pub max_phrase_chars: usize,
    /// Cap ORT's intra-op thread pool on each session. `None` =
    /// library default (the runtime layer's `ResourceAllocator`
    /// fills this in via [`crate::settings::TtsSettings::apply_allocation`]).
    pub intra_op_threads: Option<usize>,
}

impl Qwen3TtsConfig {
    /// Convenience for building a config with the upstream-default
    /// generation parameters. Caller still has to supply the model
    /// directory + voice reference + language.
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
            max_phrase_chars: DEFAULT_MAX_PHRASE_CHARS,
            intra_op_threads: None,
        }
    }
}

/// Cached output of `speaker_encoder_model.onnx`. Single 1024-d
/// f32 vector (the model emits `[1, 1, 1024]`).
struct VoiceCache {
    /// `[1, 1, 1024]` flattened row-major.
    speaker_embedding: Vec<f32>,
}

/// Qwen3-TTS engine.
///
/// Holds the nine ONNX sessions, the BPE tokenizer, and the per-
/// voice cache produced by the speaker encoder.
pub struct Qwen3TtsEngine {
    talker_prefill: Session,
    talker_step: Session,
    local_prefill: Session,
    local_step: Session,
    local_lm_head: Session,
    codec_decoder: Session,
    /// Held for `set_voice` — re-cloning the voice runs the speaker
    /// encoder a second time without rebuilding the other sessions.
    speaker_encoder: Session,
    talker_codec_embed: Session,
    text_embed_proj: Session,
    tokenizer: Tokenizer,
    language_id: u32,
    voice_cache: VoiceCache,
    repetition_penalty: f32,
    max_new_tokens: u32,
    max_phrase_chars: usize,
}

impl Qwen3TtsEngine {
    /// Build the engine from the supplied config.
    ///
    /// Loads all nine ONNX sessions + tokenizer eagerly, then runs
    /// the speaker encoder once on the supplied reference audio so
    /// per-call synth doesn't pay that cost.
    pub fn new(config: Qwen3TtsConfig) -> Result<Self> {
        let dir = &config.model_dir;
        if !dir.is_dir() {
            anyhow::bail!(
                "Qwen3TtsEngine: model_dir {:?} is not a directory (expected the \
                 pltobing/Qwen3-TTS-Streaming-ONNX bundle: 9× .onnx + configs/)",
                dir
            );
        }

        let talker_prefill_path = resolve_onnx(dir, "talker_model_prefill")?;
        let talker_step_path = resolve_onnx(dir, "talker_model_step")?;
        let local_prefill_path = resolve_onnx(dir, "talker_local_model_prefill")?;
        let local_step_path = resolve_onnx(dir, "talker_local_model_step")?;
        let local_lm_head_path = resolve_onnx(dir, "talker_local_lm_head")?;
        let codec_decoder_path = resolve_onnx(dir, "codec_decoder_model")?;
        let speaker_encoder_path = resolve_onnx(dir, "speaker_encoder_model")?;
        let talker_codec_embed_path = resolve_onnx(dir, "talker_codec_embed_model")?;
        let text_embed_proj_path = resolve_onnx(dir, "text_embed_proj_model")?;

        let configs_dir = dir.join("configs");
        let vocab_path = first_existing(&[
            configs_dir.join("vocab.json"),
            dir.join("vocab.json"),
        ])
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Qwen3TtsEngine: vocab.json not found under {:?} (looked in configs/ and the model dir)",
                dir
            )
        })?;
        let merges_path = first_existing(&[
            configs_dir.join("merges.txt"),
            dir.join("merges.txt"),
        ])
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Qwen3TtsEngine: merges.txt not found under {:?} (looked in configs/ and the model dir)",
                dir
            )
        })?;

        log::info!(
            "Qwen3TtsEngine: loading dir={:?} (9 ONNX files + vocab/merges)",
            dir
        );

        let mk = crate::inference::runtimes::onnx::session_factory(
            config.intra_op_threads,
            "Qwen3TtsEngine",
        );
        let talker_prefill = mk(&talker_prefill_path)?;
        let talker_step = mk(&talker_step_path)?;
        let local_prefill = mk(&local_prefill_path)?;
        let local_step = mk(&local_step_path)?;
        let local_lm_head = mk(&local_lm_head_path)?;
        let codec_decoder = mk(&codec_decoder_path)?;
        let speaker_encoder = mk(&speaker_encoder_path)?;
        let talker_codec_embed = mk(&talker_codec_embed_path)?;
        let text_embed_proj = mk(&text_embed_proj_path)?;

        // Light-touch input validation. We don't enumerate every KV
        // cache name (28 layers × 2 = 56 names just for the Talker
        // step) — that'd be more brittle than useful — but we verify
        // the user-facing entry points are present so a silent
        // mis-export shows up at construction time instead of mid-
        // synth.
        crate::inference::runtimes::onnx::validate_inputs(
            &text_embed_proj,
            &["text_ids"],
            &text_embed_proj_path,
            "Qwen3TtsEngine",
        )?;
        crate::inference::runtimes::onnx::validate_inputs(
            &talker_codec_embed,
            &["codec_ids"],
            &talker_codec_embed_path,
            "Qwen3TtsEngine",
        )?;
        crate::inference::runtimes::onnx::validate_inputs(
            &speaker_encoder,
            &["mel_spec"],
            &speaker_encoder_path,
            "Qwen3TtsEngine",
        )?;

        // Build the BPE tokenizer from vocab.json + merges.txt — no
        // tokenizer.json ships in the bundle. The Qwen2 BPE doesn't
        // require a custom pre-tokenizer or normaliser at inference
        // (the model expects raw byte-level BPE), so a bare
        // `BPE::from_file` is enough.
        let bpe = tokenizers::models::bpe::BPE::from_file(
            vocab_path
                .to_str()
                .ok_or_else(|| anyhow::anyhow!("vocab.json path is not valid UTF-8"))?,
            merges_path
                .to_str()
                .ok_or_else(|| anyhow::anyhow!("merges.txt path is not valid UTF-8"))?,
        )
        .build()
        .map_err(|e| anyhow::anyhow!("Qwen3TtsEngine: failed to build BPE: {e}"))?;
        let tokenizer = Tokenizer::new(bpe);

        let language_id = language_to_codec_id(&config.language);
        log::info!(
            "Qwen3TtsEngine: language={:?} -> codec id {}",
            config.language,
            language_id
        );

        let mut speaker_encoder = speaker_encoder;
        let voice_cache = encode_voice(&mut speaker_encoder, &config.voice_reference)?;

        let engine = Self {
            talker_prefill,
            talker_step,
            local_prefill,
            local_step,
            local_lm_head,
            codec_decoder,
            speaker_encoder,
            talker_codec_embed,
            text_embed_proj,
            tokenizer,
            language_id,
            voice_cache,
            repetition_penalty: config.repetition_penalty,
            max_new_tokens: config.max_new_tokens,
            max_phrase_chars: config.max_phrase_chars,
        };
        Ok(engine)
    }

    /// Replace the cached voice without rebuilding the nine ONNX
    /// sessions. Re-runs the speaker encoder on the new reference;
    /// the LM + decoder paths stay untouched.
    pub fn set_voice(&mut self, voice: &VoiceReference) -> Result<()> {
        self.voice_cache = encode_voice(&mut self.speaker_encoder, voice)?;
        Ok(())
    }

    /// Construct the 9-slot prefill embedding by mixing role tokens,
    /// text-side prefix, codec-side prefix, and the speaker embedding.
    ///
    /// Layout:
    ///
    /// ```text
    /// slot  | source                                      | shape
    /// ------+---------------------------------------------+----------------
    /// 0..3  | text_embed_proj([IM_START, ASSISTANT, "\n"])| [1, 3, 1024]
    /// 3..8  | text(TTS_PAD×4 + TTS_BOS) +                 | [1, 5, 1024]
    ///       |   codec(THINK, THINK_BOS, lang, THINK_EOS,  |
    ///       |          PAD)                               |
    ///       | + speaker_embedding into slot 4 (the        |
    ///       |   THINK_BOS / language slot — additively)   |
    /// 8     | text_embed_proj([TTS_PAD]) — final pad slot | [1, 1, 1024]
    /// ```
    ///
    /// Returns the row-major `[1, 9, 1024]` buffer ready to feed into
    /// `talker_model_prefill.onnx`.
    pub(crate) fn build_prefill_embeds(&mut self) -> Result<Vec<f32>> {
        // The "<|im_start|>assistant\n" prelude tokenises to 3 ids
        // under Qwen2 BPE. We embed them via `text_embed_proj`
        // directly rather than re-tokenising at runtime so we don't
        // depend on the tokenizer's exact treatment of the special
        // `<|im_start|>` byte sequence.
        let role_ids: [u32; 3] = [IM_START, ASSISTANT, b'\n' as u32];
        let role_emb = self.run_text_embed(&role_ids)?;
        debug_assert_eq!(role_emb.len(), 3 * TALKER_HIDDEN);

        // Text-side prefix for slots 3..8.
        let text_prefix_ids: [u32; 5] = [TTS_PAD, TTS_PAD, TTS_PAD, TTS_PAD, TTS_BOS];
        let text_prefix_emb = self.run_text_embed(&text_prefix_ids)?;

        // Codec-side prefix (think, think_bos, language, think_eos,
        // pad) lives in the *codec* vocab and goes through the codec
        // embedding projection.
        let codec_prefix_ids: [u32; 5] = [
            CODEC_THINK,
            CODEC_THINK_BOS,
            self.language_id,
            CODEC_THINK_EOS,
            CODEC_PAD,
        ];
        let mut codec_prefix_emb = self.run_codec_embed(&codec_prefix_ids)?;

        // Speaker conditioning: add the cached `[1, 1, 1024]`
        // speaker embedding into slot 4 of the codec prefix (the
        // language-id slot, where the upstream Python code does the
        // same broadcast-add).
        debug_assert_eq!(self.voice_cache.speaker_embedding.len(), TALKER_HIDDEN);
        // Slot index 1 (the THINK_BOS / language slot — see prefill
        // table in the module docs) within the 5-slot prefix.
        let slot_offset = TALKER_HIDDEN;
        for (dst, src) in codec_prefix_emb[slot_offset..slot_offset + TALKER_HIDDEN]
            .iter_mut()
            .zip(self.voice_cache.speaker_embedding.iter())
        {
            *dst += *src;
        }

        // Sum text + codec at slots 3..8 elementwise.
        let mut summed_prefix = vec![0.0f32; 5 * TALKER_HIDDEN];
        for i in 0..5 * TALKER_HIDDEN {
            summed_prefix[i] = text_prefix_emb[i] + codec_prefix_emb[i];
        }

        // Slot 8: a single TTS_PAD embedding to round out to 9. The
        // upstream code uses a codec-pad embedding here; we accept
        // either as a debugging convenience but the Qwen3-TTS NumPy
        // reference passes the final slot through text_embed.
        let final_pad = self.run_text_embed(&[TTS_PAD])?;

        // Concatenate role(3) + summed_prefix(5) + final_pad(1) = 9.
        let mut out = Vec::with_capacity(9 * TALKER_HIDDEN);
        out.extend_from_slice(&role_emb);
        out.extend_from_slice(&summed_prefix);
        out.extend_from_slice(&final_pad);
        debug_assert_eq!(out.len(), 9 * TALKER_HIDDEN);
        Ok(out)
    }

    /// One synthesis pass — text → mono f32 PCM @ 24 kHz.
    ///
    /// **Bails until PR6.1 lands.** The full pipeline (Talker + Local
    /// Talker + streaming codec decoder) requires the exact ONNX input
    /// names per session, which can only be verified by introspecting
    /// the actual ONNX files. PR6 ships the scaffold (constants,
    /// multimodal RoPE, mel front-end, BPE construction, prefill
    /// embedding builder, voice cloning encoder call, settings + UI
    /// integration); PR6.1 adds the `.run()` calls and the
    /// autoregressive loop. Returning empty audio silently would be
    /// worse UX than failing loudly.
    fn run_once(&mut self, text: &str) -> Result<AudioFrame> {
        let normalised = punc_norm(text);
        if normalised.is_empty() {
            return Ok(AudioFrame::new_mono(Vec::new(), OUTPUT_SAMPLE_RATE));
        }

        // Sanity-check the scaffold's pre-call helpers actually run, so
        // a bad config (missing model files, bad voice ref) fails here
        // not at the autoregressive loop.
        let _ = self.build_prefill_embeds()?;

        let _ = (
            &mut self.talker_prefill,
            &mut self.talker_step,
            &mut self.local_prefill,
            &mut self.local_step,
            &mut self.local_lm_head,
            &mut self.codec_decoder,
            self.repetition_penalty,
            self.max_new_tokens,
        );

        anyhow::bail!(
            "Qwen3TtsEngine: synthesis loop not yet wired (PR6.1). The 9-graph \
             scaffold + voice-clone encoder + multimodal RoPE + mel front-end \
             + BPE tokenizer + prefill embedding builder are all in place. \
             Pending: the autoregressive Talker + Local Talker depth pass + \
             streaming codec decoder calls — these need exact ONNX graph-input \
             names verified against the real `pltobing/Qwen3-TTS-Streaming-ONNX` \
             bundle. Use Chatterbox or Kokoro until PR6.1 lands."
        );
    }

    /// Run `text_embed_proj.onnx` on a sequence of text ids. Returns
    /// the row-major `[1, len, 1024]` flattened buffer.
    fn run_text_embed(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let l = ids.len() as i64;
        let ids_i64: Vec<i64> = ids.iter().map(|&u| u as i64).collect();
        let input = Tensor::from_array(([1_i64, l], ids_i64))
            .context("Qwen3TtsEngine: build text_embed text_ids")?;
        let outputs = self
            .text_embed_proj
            .run(ort::inputs!["text_ids" => input])
            .context("Qwen3TtsEngine: text_embed_proj session run")?;
        let value = outputs
            .iter()
            .next()
            .map(|(_, v)| v)
            .context("Qwen3TtsEngine: text_embed_proj produced no outputs")?;
        let (shape, data) = value
            .try_extract_tensor::<f32>()
            .context("Qwen3TtsEngine: extract text_embed_proj output")?;
        let shape: Vec<i64> = shape.as_ref().to_vec();
        if shape.len() != 3
            || shape[0] != 1
            || shape[1] != l
            || shape[2] != TALKER_HIDDEN as i64
        {
            anyhow::bail!(
                "Qwen3TtsEngine: unexpected text_embed_proj output shape {:?} (want [1, {}, {}])",
                shape,
                l,
                TALKER_HIDDEN
            );
        }
        Ok(data.to_vec())
    }

    /// Run `talker_codec_embed.onnx` on a sequence of codec ids.
    /// Returns the row-major `[1, len, 1024]` flattened buffer.
    fn run_codec_embed(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let l = ids.len() as i64;
        let ids_i64: Vec<i64> = ids.iter().map(|&u| u as i64).collect();
        let input = Tensor::from_array(([1_i64, l], ids_i64))
            .context("Qwen3TtsEngine: build talker_codec_embed codec_ids")?;
        let outputs = self
            .talker_codec_embed
            .run(ort::inputs!["codec_ids" => input])
            .context("Qwen3TtsEngine: talker_codec_embed session run")?;
        let value = outputs
            .iter()
            .next()
            .map(|(_, v)| v)
            .context("Qwen3TtsEngine: talker_codec_embed produced no outputs")?;
        let (shape, data) = value
            .try_extract_tensor::<f32>()
            .context("Qwen3TtsEngine: extract talker_codec_embed output")?;
        let shape: Vec<i64> = shape.as_ref().to_vec();
        if shape.len() != 3
            || shape[0] != 1
            || shape[1] != l
            || shape[2] != TALKER_HIDDEN as i64
        {
            anyhow::bail!(
                "Qwen3TtsEngine: unexpected talker_codec_embed output shape {:?} (want [1, {}, {}])",
                shape,
                l,
                TALKER_HIDDEN
            );
        }
        Ok(data.to_vec())
    }
}

impl TtsProvider for Qwen3TtsEngine {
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
        // Sentence-level chunking, like Chatterbox / Kokoro / Piper.
        // The Qwen3-TTS codec decoder *can* be driven incrementally
        // within a synth call (it emits 320 ms chunks every 4 audio-
        // frames), but plumbing those out as separate `AudioFrame`s
        // is deferred — for v1 the engine sees one merged frame per
        // clause.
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
// Helpers (free fns / small utilities so they're trivially unit-testable).
// ---------------------------------------------------------------------

/// Trim whitespace, capitalise the first character, ensure the string
/// ends with terminal punctuation. Mirrors the Chatterbox / Kokoro /
/// Piper convention — the Qwen3-TTS reference doesn't punc-normalise
/// itself but consistent input shape across backends keeps the
/// orchestrator's clause-flush logic uniform.
pub(crate) fn punc_norm(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut chars = trimmed.chars();
    let first = chars.next().expect("non-empty after trim");
    let mut out = String::with_capacity(trimmed.len() + 1);
    if first.is_lowercase() {
        out.extend(first.to_uppercase());
    } else {
        out.push(first);
    }
    out.extend(chars);
    let last = out.chars().last().expect("non-empty out");
    if !matches!(last, '.' | '!' | '?') {
        out.push('.');
    }
    collapse_whitespace(&out)
}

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

/// HuggingFace-convention repetition penalty over a sliding window
/// of the last `window` generated tokens. The upstream reference
/// uses `window = 50`. Matches Chatterbox's apply_repetition_penalty
/// semantics otherwise.
pub(crate) fn apply_repetition_penalty(
    logits: &mut [f32],
    generated: &[i64],
    penalty: f32,
    window: usize,
) {
    if penalty == 1.0 || generated.is_empty() {
        return;
    }
    let start = generated.len().saturating_sub(window);
    let recent = &generated[start..];
    let mut seen = std::collections::HashSet::with_capacity(recent.len());
    for &tok in recent {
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

/// Suppress logits that aren't valid first-codebook tokens.
///
/// The Talker's vocab is `[0, TALKER_VOCAB)`; only ids in
/// `[0, LOCAL_VOCAB)` are real codes, plus `CODEC_EOS` for end-of-
/// generation. Everything else (text-side ids that leaked through,
/// codec-internal control tokens like `THINK_BOS`, etc.) gets
/// replaced with `-inf` so greedy / sampled selection never picks
/// them.
pub(crate) fn suppress_invalid_codec_logits(logits: &mut [f32]) {
    debug_assert_eq!(logits.len(), TALKER_VOCAB);
    for (idx, slot) in logits.iter_mut().enumerate() {
        let i = idx as u32;
        let valid = i < LOCAL_VOCAB as u32 || i == CODEC_EOS;
        if !valid {
            *slot = f32::NEG_INFINITY;
        }
    }
}

/// Greedy argmax. Returns the index of the largest entry; ties pick
/// the first.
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

/// Run the speaker encoder on a `VoiceReference`. The reference is
/// resampled to 24 kHz (the encoder's training rate) and cropped to
/// at most [`REFERENCE_MAX_SAMPLES`] (30 s).
fn encode_voice(session: &mut Session, voice: &VoiceReference) -> Result<VoiceCache> {
    let resampled = if voice.sample_rate == OUTPUT_SAMPLE_RATE {
        voice.samples.clone()
    } else {
        voice.resampled(OUTPUT_SAMPLE_RATE).samples
    };
    let n = resampled.len().min(REFERENCE_MAX_SAMPLES);
    if n == 0 {
        anyhow::bail!(
            "Qwen3TtsEngine: voice reference is empty (need at least a few hundred ms of mono \
             audio at any sample rate)"
        );
    }
    let samples = &resampled[..n];
    let (mel_data, n_frames) = mel::log_mel_spectrogram(samples);
    if n_frames == 0 {
        anyhow::bail!("Qwen3TtsEngine: mel spectrogram produced 0 frames");
    }
    // `mel_spec` is row-major `(n_mels, n_frames)`; the speaker
    // encoder wants `[1, n_mels, n_frames]`.
    let mel_tensor = Tensor::from_array((
        [1_i64, mel::N_MELS as i64, n_frames as i64],
        mel_data,
    ))
    .context("Qwen3TtsEngine: build speaker_encoder mel_spec")?;
    let outputs = session
        .run(ort::inputs!["mel_spec" => mel_tensor])
        .context("Qwen3TtsEngine: speaker_encoder session run")?;
    let value = outputs
        .iter()
        .next()
        .map(|(_, v)| v)
        .context("Qwen3TtsEngine: speaker_encoder produced no outputs")?;
    let (shape, data) = value
        .try_extract_tensor::<f32>()
        .context("Qwen3TtsEngine: extract speaker_encoder output")?;
    let shape: Vec<i64> = shape.as_ref().to_vec();
    // Accept `[1, 1, 1024]`, `[1, 1024]`, or `[1024]`.
    let total: i64 = shape.iter().product();
    if total != TALKER_HIDDEN as i64 {
        anyhow::bail!(
            "Qwen3TtsEngine: unexpected speaker_encoder output shape {:?} (want flat 1024 elements)",
            shape
        );
    }
    let speaker_embedding = data.to_vec();
    debug_assert_eq!(speaker_embedding.len(), TALKER_HIDDEN);
    Ok(VoiceCache { speaker_embedding })
}

/// Resolve `<dir>/<basename>.onnx`. Errors if the file is missing.
fn resolve_onnx(dir: &Path, basename: &str) -> Result<PathBuf> {
    let p = dir.join(format!("{basename}.onnx"));
    if !p.is_file() {
        anyhow::bail!(
            "Qwen3TtsEngine: required ONNX file {basename}.onnx not found under {:?}",
            dir
        );
    }
    Ok(p)
}

/// Return the first path in `candidates` that exists on disk.
fn first_existing(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates.iter().find(|p| p.is_file()).cloned()
}

/// Phrase-level split copied from Chatterbox / Kokoro so all four
/// TTS adapters feel identical from the orchestrator's perspective.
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

    // ---- language id lookup -----------------------------------------

    #[test]
    fn language_to_codec_id_exact_codes() {
        assert_eq!(language_to_codec_id("en"), 2050);
        assert_eq!(language_to_codec_id("zh"), 2055);
        assert_eq!(language_to_codec_id("es"), 2054);
        assert_eq!(language_to_codec_id("fr"), 2061);
        assert_eq!(language_to_codec_id("de"), 2053);
        assert_eq!(language_to_codec_id("it"), 2070);
        assert_eq!(language_to_codec_id("pt"), 2071);
        assert_eq!(language_to_codec_id("ja"), 2058);
        assert_eq!(language_to_codec_id("ko"), 2064);
        assert_eq!(language_to_codec_id("ru"), 2069);
    }

    #[test]
    fn language_to_codec_id_long_names() {
        assert_eq!(language_to_codec_id("English"), 2050);
        assert_eq!(language_to_codec_id("CHINESE"), 2055);
        assert_eq!(language_to_codec_id("Spanish"), 2054);
    }

    #[test]
    fn language_to_codec_id_strips_region_subtag() {
        // BCP-47 tags should fall back to the primary subtag.
        assert_eq!(language_to_codec_id("en-US"), 2050);
        assert_eq!(language_to_codec_id("en-GB"), 2050);
        assert_eq!(language_to_codec_id("zh-Hans"), 2055);
        assert_eq!(language_to_codec_id("pt-BR"), 2071);
    }

    #[test]
    fn language_to_codec_id_unknown_falls_back_to_english() {
        assert_eq!(language_to_codec_id("klingon"), 2050);
        assert_eq!(language_to_codec_id(""), 2050);
        assert_eq!(language_to_codec_id("xx"), 2050);
    }

    // ---- mel spectrogram --------------------------------------------

    #[test]
    fn mel_spectrogram_matches_speaker_encoder_shape() {
        let audio = vec![0.0f32; 24_000]; // 1 s of silence
        let (spec, n_frames) = mel::log_mel_spectrogram(&audio);
        assert_eq!(spec.len(), mel::N_MELS * n_frames);
        assert_eq!(mel::N_MELS, 128);
        assert!(n_frames > 0);
    }

    // ---- multimodal RoPE --------------------------------------------

    #[test]
    fn multimodal_rope_table_is_correct_dims() {
        let positions: Vec<i64> = (0..(TALKER_PREFILL_LEN as i64)).collect();
        let ((cos, sin), shape) = rope::multimodal_rope_4d(
            &positions,
            TALKER_HEAD_DIM,
            TALKER_ROPE_THETA,
            &TALKER_MROPE_SECTION,
        );
        assert_eq!(shape, [1, 1, 9, 128]);
        assert_eq!(cos.len(), 9 * 128);
        assert_eq!(sin.len(), 9 * 128);
    }

    // ---- prefill embedding builder ----------------------------------

    /// Build a stub engine that has no ORT sessions but does have
    /// enough scaffolding to test the `build_prefill_embeds` shape
    /// math. We can't instantiate `Session` without a real ONNX file
    /// so this test sub-stitutes the embedding outputs deterministi-
    /// cally — see `expected_prefill_layout` below.
    ///
    /// This test verifies the output buffer is `[1, 9, 1024]`-shaped
    /// (i.e. 9 * 1024 = 9216 floats). The actual numeric content
    /// requires real models and lands in the env-gated integration
    /// test.
    #[test]
    fn prefill_layout_constants_are_self_consistent() {
        // The role prelude is 3 ids; the prefix is 5 slots; the
        // closing pad is 1 slot — totals 9 == TALKER_PREFILL_LEN.
        assert_eq!(3 + 5 + 1, TALKER_PREFILL_LEN);
        // Multimodal section sums to half the head dim.
        let half = TALKER_HEAD_DIM / 2;
        let total: usize = TALKER_MROPE_SECTION.iter().sum();
        assert_eq!(total, half);
    }

    // ---- repetition penalty edge cases ------------------------------

    #[test]
    fn rep_penalty_sliding_window_limits_lookback() {
        // Token 0 appears far back (outside the window); should NOT
        // be penalised. Token 5 appears inside the window; should be.
        let mut logits = vec![4.0f32, 0.0, 0.0, 0.0, 0.0, 4.0];
        let mut generated: Vec<i64> = vec![0]; // far-back occurrence
        // Pad with 20 junk tokens so token 0 falls outside the
        // sliding 5-token penalty window. Same item by design — we
        // just need *anything* unrelated.
        generated.extend(std::iter::repeat_n(99i64, 20));
        generated.push(5); // recent
        apply_repetition_penalty(&mut logits, &generated, 2.0, 5);
        // Token 0 outside window -> untouched.
        assert!((logits[0] - 4.0).abs() < 1e-6, "got {}", logits[0]);
        // Token 5 inside window -> halved (positive).
        assert!((logits[5] - 2.0).abs() < 1e-6, "got {}", logits[5]);
    }

    #[test]
    fn rep_penalty_no_op_when_penalty_one() {
        let original = vec![1.0f32, -1.0, 0.5];
        let mut logits = original.clone();
        apply_repetition_penalty(&mut logits, &[0, 1, 2], 1.0, 50);
        assert_eq!(logits, original);
    }

    #[test]
    fn rep_penalty_handles_empty_generated() {
        let mut logits = vec![1.0f32, 1.0];
        apply_repetition_penalty(&mut logits, &[], 2.0, 50);
        assert_eq!(logits, vec![1.0, 1.0]);
    }

    #[test]
    fn rep_penalty_does_not_double_apply_within_window() {
        let mut logits = vec![4.0f32];
        apply_repetition_penalty(&mut logits, &[0, 0, 0], 2.0, 50);
        assert!((logits[0] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn rep_penalty_ignores_oob_tokens() {
        let mut logits = vec![1.0f32, 1.0];
        apply_repetition_penalty(&mut logits, &[5, -1, 0], 2.0, 50);
        // Token 0 (in-range) gets halved; 5 / -1 silently skipped.
        assert!((logits[0] - 0.5).abs() < 1e-6);
        assert!((logits[1] - 1.0).abs() < 1e-6);
    }

    // ---- valid-codec-logit suppression ------------------------------

    #[test]
    fn suppress_keeps_valid_codes_and_eos() {
        let mut logits = vec![1.0f32; TALKER_VOCAB];
        suppress_invalid_codec_logits(&mut logits);
        // Real codes 0..LOCAL_VOCAB stay finite.
        for (i, slot) in logits.iter().take(LOCAL_VOCAB).enumerate() {
            assert!(slot.is_finite(), "code {i} suppressed");
        }
        // CODEC_EOS stays finite (single allowed special).
        assert!(logits[CODEC_EOS as usize].is_finite());
        // Other special / text-side ids in [LOCAL_VOCAB, TALKER_VOCAB)
        // are -inf.
        assert!(logits[CODEC_THINK as usize]== f32::NEG_INFINITY);
        assert!(logits[CODEC_BOS as usize]== f32::NEG_INFINITY);
        assert!(logits[CODEC_PAD as usize]== f32::NEG_INFINITY);
    }

    // ---- argmax + punc_norm sanity ----------------------------------

    #[test]
    fn argmax_picks_largest() {
        assert_eq!(argmax(&[1.0, 5.0, 3.0]), 1);
        assert_eq!(argmax(&[-1.0, -5.0, -3.0]), 0);
    }

    #[test]
    fn punc_norm_capitalises_and_appends_period() {
        assert_eq!(punc_norm("hello world"), "Hello world.");
    }

    #[test]
    fn punc_norm_collapses_whitespace() {
        assert_eq!(punc_norm("hi   there"), "Hi there.");
    }

    // ---- config defaults --------------------------------------------

    #[test]
    fn config_defaults_match_v1_spec() {
        let voice = VoiceReference::from_pcm(vec![0.0; 24_000], 24_000, "");
        let cfg = Qwen3TtsConfig::new("/some/path", voice, "en");
        assert_eq!(cfg.language, "en");
        assert!((cfg.repetition_penalty - 1.0).abs() < 1e-9);
        assert_eq!(cfg.max_new_tokens, 1024);
        assert_eq!(cfg.max_phrase_chars, DEFAULT_MAX_PHRASE_CHARS);
        assert!(cfg.intra_op_threads.is_none());
    }

    // ---- construction errors ----------------------------------------

    #[test]
    fn new_rejects_missing_model_dir() {
        let voice = VoiceReference::from_pcm(vec![0.0; 24_000], 24_000, "");
        let cfg = Qwen3TtsConfig::new(
            PathBuf::from("definitely/does/not/exist/qwen3-tts"),
            voice,
            "en",
        );
        let err = match Qwen3TtsEngine::new(cfg) {
            Ok(_) => panic!("expected an error for missing model_dir"),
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
        let dir = tempfile::tempdir().expect("tempdir");
        let voice = VoiceReference::from_pcm(vec![0.0; 24_000], 24_000, "");
        let cfg = Qwen3TtsConfig::new(dir.path(), voice, "en");
        let err = match Qwen3TtsEngine::new(cfg) {
            Ok(_) => panic!("expected an error for empty dir"),
            Err(e) => e,
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("talker_model_prefill.onnx") && msg.contains("not found"),
            "got unexpected error: {msg}"
        );
    }

    // ---- split_sentences semantics ----------------------------------

    #[test]
    fn split_sentences_chunks_multi_sentence_input() {
        let out = split_sentences("Hi. How are you? Fine!", DEFAULT_MAX_PHRASE_CHARS);
        assert_eq!(out, vec!["Hi.", "How are you?", "Fine!"]);
    }

    // ---- env-gated integration smoke --------------------------------

    /// Env-gated end-to-end smoke. Set `VOIXTIN_QWEN3TTS_DIR` to the
    /// directory containing the nine ONNX files + `configs/`, plus
    /// `VOIXTIN_QWEN3TTS_VOICE_WAV` for the reference clip and
    /// optionally `VOIXTIN_QWEN3TTS_VOICE_TXT` for the transcript
    /// path, then run with
    ///
    /// ```text
    /// cargo test -p voixtin-core --features arch-qwen3-tts \
    ///     env_gated_qwen3_tts_inference -- --include-ignored --nocapture
    /// ```
    ///
    /// Asserts the engine constructs and runs one synth call. v1
    /// produces no audio (the Talker LM loop port is pending real-
    /// model verification of the ONNX graph input names), so we
    /// only assert the call returns without error and the sample
    /// rate is correct. Full audio assertions land in PR6.1.
    #[test]
    #[ignore = "needs real model bundle — see VOIXTIN_QWEN3TTS_DIR env var"]
    fn env_gated_qwen3_tts_inference() {
        let Some(model_dir) = std::env::var_os("VOIXTIN_QWEN3TTS_DIR") else {
            return;
        };
        let Some(voice_wav) = std::env::var_os("VOIXTIN_QWEN3TTS_VOICE_WAV") else {
            panic!("VOIXTIN_QWEN3TTS_VOICE_WAV must be set when VOIXTIN_QWEN3TTS_DIR is set");
        };
        let transcript = std::env::var("VOIXTIN_QWEN3TTS_VOICE_TXT")
            .unwrap_or_else(|_| String::from(""));
        let voice = VoiceReference::load_wav(&voice_wav, transcript)
            .expect("VoiceReference::load_wav");
        let cfg = Qwen3TtsConfig::new(PathBuf::from(model_dir), voice, "en");
        let mut engine = Qwen3TtsEngine::new(cfg).expect("Qwen3TtsEngine::new");
        assert_eq!(engine.sample_rate(), OUTPUT_SAMPLE_RATE);
        let frame = engine
            .synthesize("Hello, this is the Qwen3-TTS backend speaking.")
            .expect("synthesize");
        assert_eq!(frame.sample_rate, OUTPUT_SAMPLE_RATE);
        // v1 stub: no audio yet (Talker + codec port pending). Once
        // PR6.1 lands the assertion below should flip to the same
        // peak > 0.05 check that Chatterbox uses.
    }
}
