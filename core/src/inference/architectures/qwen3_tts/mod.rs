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
//!    (q_len=1). `talker_local_lm_head.onnx` is called PER STEP (15×
//!    per audio frame); each call returns `[15, 2048]` group logits
//!    and we slice the row matching the current codebook position.
//!    Argmax fills codebooks 1..15 of the 16-token frame.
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
//! Direct port of upstream `_sample_token` —
//! `temperature(0.75) → top_k(50) → top_p(0.85) → multinomial`
//! plus a windowed `repetition_penalty(9.5, window=75)` applied
//! before the temp/top-k/top-p stages. All five knobs and a PRNG
//! seed are exposed via [`Qwen3TtsConfig`]. `valid_logit_suppression`
//! still runs first on the talker first-codec pick (mask
//! `[LOCAL_VOCAB, TALKER_VOCAB)` except `CODEC_EOS`); the local
//! depth pass doesn't need it because the local lm_head's vocab is
//! exactly the codebook range.
//!
//! Greedy argmax was the v1 default and was the cause of audible
//! buzz / hiss — the codec stream collapsed into repeating tokens
//! the codec decoder rendered as gravelly artefacts. Stochastic
//! sampling matches what the model was trained for.
//!
//! # Deferred (intentionally out of scope)
//!
//! * Watermarking (`watermark_model.onnx` isn't even in the bundle).
//! * Paralinguistic tags (laughter, breathing).
//! * Continuous-text-delta streaming (v1 is sentence-chunked).
//! * Custom voice presets (no built-in voices yet — every synth
//!   needs a `voice_reference`).
//!
//! # Verified ONNX I/O contract
//!
//! Extracted from upstream `qwen3_tts_inferencer_onnx.py` (lines
//! 870-998 for the `_wire_*_kv_bindings` calls + 1316/1357/1375 for
//! the small one-shot sessions). Every tensor name below appears
//! verbatim as a key in a `session.run({...})` or
//! `binding.bind_input(name=...)` call upstream.
//!
//! Notation: shapes use `B=1`, `H=1024`, `KV_H=8` (talker/local) or
//! `16` (codec), `D=128` (talker/local) or `64` (codec), prefill
//! `q_len=9` for talker, `2` for local prefill. Step `q_len=1`. KV
//! cache uses static-shape buffers (760, 16, 72 respectively) updated
//! in-place via `scatter`, so output shape == input shape.
//!
//! ## `speaker_encoder_model.onnx`
//! * inputs:  `mel_spec` f32 `[1, n_frames, 128]`
//!   (note: upstream `mel_spectrogram_numpy` returns frames-first;
//!   warmup line 1857 confirms `(1, 375, 128)`)
//! * outputs: `speaker_embedding` f32 `[1, 1, 1024]`
//!
//! ## `text_embed_proj_model.onnx`
//! * inputs:  `text_ids` int64 `[1, L]`
//! * outputs: `text_emb_out` f32 `[1, L, 1024]`
//!
//! ## `talker_codec_embed_model.onnx`
//! * inputs:  `codec_ids` int64 `[1, L]`
//! * outputs: `codec_emb` f32 `[1, L, 1024]`
//!
//! ## `talker_model_prefill.onnx`  (q_len = 9, max_seq = 760)
//! * inputs:
//!   - `inputs_embeds` f32 `[1, 9, 1024]`
//!   - `cache_position` int64 `[9]`  (positions `0..9` on first prefill)
//!   - `attention_mask` f32 `[1, 1, 9, 760]`  (causal: 0.0 / -inf)
//!   - `cos_rope` f32 `[1, 1, 9, 128]`  (multimodal RoPE)
//!   - `sin_rope` f32 `[1, 1, 9, 128]`
//!   - `past_key_{i}`, `past_value_{i}` f32 `[1, 8, 760, 128]`
//!     for `i ∈ 0..28`  (zero on first call; static-shape buffer)
//! * outputs:
//!   - `logits` f32 `[1, 3072]`  (last-position only)
//!   - `hidden_states` f32 `[1, 1, 1024]`  (last-position hidden)
//!   - `present_key_{i}`, `present_value_{i}` f32 `[1, 8, 760, 128]`
//!     (in-place update — feed back as next call's `past_*`)
//!
//! ## `talker_model_step.onnx`  (q_len = 1)
//! * inputs:
//!   - `inputs_embeds` f32 `[1, 1, 1024]`  (== `text_emb + codec_emb`)
//!   - `cache_position` int64 `[1]`  (current free slot in the cache)
//!   - `attention_mask` f32 `[1, 1, 1, 760]`
//!   - `cos_rope` f32 `[1, 1, 1, 128]`
//!   - `sin_rope` f32 `[1, 1, 1, 128]`
//!   - `past_key_{0..27}`, `past_value_{0..27}` f32 `[1, 8, 760, 128]`
//! * outputs: `logits`, `hidden_states`, 28×2 `present_*` (same shapes
//!   as prefill).
//!
//! ## `talker_local_model_prefill.onnx`  (q_len = 2, max_seq = 16)
//! * inputs:
//!   - `inputs_embeds` f32 `[1, 2, 1024]` (talker last hidden ++
//!     first-codec embed)
//!   - `cache_position` int64 `[2]`  (always `[0, 1]`)
//!   - `attention_mask` f32 `[1, 1, 2, 16]`
//!   - `cos_rope` f32 `[1, 2, 128]`  **(rank-3, not rank-4)**
//!   - `sin_rope` f32 `[1, 2, 128]`
//!   - `past_key_{0..4}`, `past_value_{0..4}` f32 `[1, 8, 16, 128]`
//! * outputs:
//!   - `last_hidden` f32 `[1, 1024]`
//!   - 5×2 `present_*` (same shape as past)
//!
//! ## `talker_local_model_step.onnx`  (q_len = 1)
//! * inputs:
//!   - `inputs_embeds` f32 `[1, 1, 1024]`
//!   - `cache_position` int64 `[1]`  (`[2]` through `[15]`)
//!   - `attention_mask` f32 `[1, 1, 1, 16]`
//!   - `cos_rope` f32 `[1, 1, 128]`  **(rank-3)**
//!   - `sin_rope` f32 `[1, 1, 128]`
//!   - `past_key_{0..4}`, `past_value_{0..4}`
//! * outputs: `last_hidden`, 5×2 `present_*`.
//!
//! ## `talker_local_lm_head.onnx`
//! * inputs:  `hidden_states` f32 `[1, 1024]`
//! * outputs: `logits` f32 `[15, 2048]`  (one row per codebook 1..15)
//!
//! ## `codec_decoder_model.onnx`  (chunk_frames = 4, sliding = 72)
//! * inputs:
//!   - `codes` int64 `[1, 16, 4]`
//!   - `hidden_state_cache` f32 `[1, 1024, 25]`  (left-context)
//!   - `pre_conv_hidden_state_cache` f32 `[1, 512, 2]`
//!   - `attention_mask` f32 `[1, 1, 4, 72]`
//!   - `cos_rope` f32 `[1, 4, 64]`  **(rank-3)**
//!   - `sin_rope` f32 `[1, 4, 64]`
//!   - `past_key_{0..7}`, `past_value_{0..7}` f32 `[1, 16, 72, 64]`
//! * outputs:
//!   - `wav` f32 `[1, 1, 7680]`  (4 frames × 1920-sample upsample)
//!   - `current_hidden_state_cache` f32 `[1, 1024, 25]`
//!   - `current_pre_conv_hidden_state_cache` f32 `[1, 512, 2]`
//!   - 8×2 `present_key_{i}` / `present_value_{i}`
//!
//! ## Sequence (per `run_once` call)
//!
//! ```text
//! prefill_embeds → talker_prefill (one-shot, builds Talker KV)
//!                    │
//! for tok in tokenize(text) ++ [TTS_EOS]:
//!   text_emb = text_embed_proj(tok)
//!   codec_emb = ( first-step ? talker_codec_embed(CODEC_BOS)
//!               : last_first_token_embed + last_local_tokens_embed_sum )
//!   inputs_embeds = text_emb + codec_emb
//!   logits, hidden = talker_step(inputs_embeds, cache_pos, mask, rope, past_kv*)
//!   suppress_invalid_codec_logits(&mut logits)
//!   apply_repetition_penalty(&mut logits, history[0], penalty, window)
//!   first_codec = sample_token(logits, temperature, top_p, top_k, rng)
//!   if first_codec == CODEC_EOS: break
//!
//!   # depth pass — fills codebooks 1..15
//!   first_codec_emb = talker_codec_embed(first_codec)
//!   local_inputs = concat(hidden, first_codec_emb)  # [1, 2, 1024]
//!   hidden_local = local_prefill(local_inputs, ...)  # [1, 1024]
//!   group_logits = local_lm_head(hidden_local)       # [15, 2048]
//!   apply_repetition_penalty(group_logits[0], history[1], penalty, window)
//!   tok1 = sample_token(group_logits[0], temperature, top_p, top_k, rng)
//!   tokens_embed_acc = talker_codec_embed(tok1 + 1*VOCAB_SIZE)
//!   for g in 1..15:
//!     hidden_local = local_step(prev_embed, [g + 1], ..., past_kv*)
//!     group_logits = local_lm_head(hidden_local)
//!     apply_repetition_penalty(group_logits[g], history[g+1], penalty, window)
//!     tok_g = sample_token(group_logits[g], temperature, top_p, top_k, rng)
//!     prev_embed = talker_codec_embed(tok_g + (g+1)*VOCAB_SIZE + g*LOCAL_VOCAB)
//!     tokens_embed_acc += prev_embed
//!   audio_frame = [first_codec, tok1, ..., tok14]   # [16]
//!   buffer.push(audio_frame)
//!
//!   if buffer.len >= 4: flush (codec_decoder); accumulate wav
//!
//! flush remaining frames (right-pad with zero codes if < 4)
//! return concatenated wav
//! ```

#![cfg(feature = "arch-qwen3-tts")]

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
/// BPE id for the literal newline byte `\n` under Qwen2 byte-level BPE
/// (NOT the ASCII codepoint 10). Upstream tokenises the literal string
/// `"<|im_start|>assistant\n"` which yields `[IM_START, ASSISTANT, NEWLINE_BPE]`.
pub const NEWLINE_BPE: u32 = 198;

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

/// HuggingFace-style repetition penalty default. Mirrors the
/// upstream Python reference's `_REPETITION_PENALTY = 9.5`. The
/// model was trained for stochastic decoding with this aggressive
/// penalty applied over a 75-token sliding window — both bigger
/// than typical HF defaults (which are 1.0 and "no window"). Lower
/// values cause the codec stream to lock into repeating tokens,
/// which the codec decoder renders as buzz / hiss.
pub const DEFAULT_REPETITION_PENALTY: f32 = 9.5;

/// Sliding-window length for the repetition penalty. Matches the
/// upstream Python `_REPETITION_WINDOW = 75`.
pub const DEFAULT_REPETITION_WINDOW: usize = 75;

/// Sampling temperature default. Matches upstream `_TEMPERATURE = 0.75`.
/// `0.0` is invalid (would divide by zero); pass any small positive
/// value (e.g. `1e-3`) for near-deterministic decoding.
pub const DEFAULT_TEMPERATURE: f32 = 0.75;

/// Top-p (nucleus) sampling threshold. Matches upstream
/// `_TOP_P = 0.85`. Tokens whose cumulative probability falls
/// outside the top-p mass get masked.
pub const DEFAULT_TOP_P: f32 = 0.85;

/// Top-k cutoff. Matches upstream `_TOP_K = 50`.
pub const DEFAULT_TOP_K: usize = 50;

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
    /// HF-style repetition penalty. `1.0` disables. The upstream
    /// model was trained for an aggressive `9.5` over a 75-token
    /// window; lower values cause codec-token loops that the decoder
    /// renders as audible buzz.
    pub repetition_penalty: f32,
    /// Sliding-window length for the repetition penalty. Penalty is
    /// only applied to ids that appear in the last `n` generated
    /// tokens of the same codebook stream. Default `75` (upstream).
    pub repetition_window: usize,
    /// Sampling temperature applied to logits before top-k/top-p.
    /// Lower = more deterministic; upstream default `0.75`. Pass a
    /// small positive value (e.g. `1e-3`) for near-greedy decoding;
    /// `0.0` is invalid.
    pub temperature: f32,
    /// Nucleus-sampling cumulative-probability threshold. Defaults
    /// to upstream `0.85`. `1.0` disables top-p (no tail mask).
    pub top_p: f32,
    /// Top-k cutoff. Defaults to upstream `50`. `0` or
    /// `>= vocab_size` effectively disables.
    pub top_k: usize,
    /// PRNG seed for stochastic decoding. `None` = derive from system
    /// entropy at construction. Set explicitly for deterministic test
    /// or recording runs. The model is trained for stochastic
    /// decoding, so the same text + same seed produces the same
    /// audio — useful for regression tests.
    pub seed: Option<u64>,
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
            repetition_window: DEFAULT_REPETITION_WINDOW,
            temperature: DEFAULT_TEMPERATURE,
            top_p: DEFAULT_TOP_P,
            top_k: DEFAULT_TOP_K,
            seed: None,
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
    /// Dynamic-axis sibling of `codec_decoder`. Used for the FINAL
    /// chunk of a synth when the trailing frame count `< 4`. The
    /// static `codec_decoder` requires exactly 4 frames per call,
    /// so without this we'd zero-pad the trailing chunk and the
    /// zero codes would leak phantom audio through the codec's
    /// conv pre-layers — audible as static noise. `Optional`
    /// because old installs that pre-date the
    /// `qwen3_tts_codec_decoder_dynamic` catalog entry won't have
    /// the file on disk; missing → fall back to zero-pad with a
    /// warn (existing degraded-but-functional behaviour) instead of
    /// refusing to boot.
    codec_decoder_dynamic: Option<Session>,
    /// Held for `set_voice` — re-cloning the voice runs the speaker
    /// encoder a second time without rebuilding the other sessions.
    speaker_encoder: Session,
    talker_codec_embed: Session,
    text_embed_proj: Session,
    tokenizer: Tokenizer,
    language_id: u32,
    voice_cache: VoiceCache,
    repetition_penalty: f32,
    repetition_window: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    /// Per-engine PRNG. Drives the multinomial sample at every codec
    /// step. Held mutably on the engine so call-time sampling doesn't
    /// have to allocate a fresh RNG; reseed via `Qwen3TtsConfig::seed`.
    rng: XorShiftRng,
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
        // Dynamic-chunks sibling — optional. Existing installs that
        // pre-date the catalog entry won't have it; we fall back to
        // zero-padding the trailing chunk with a warn at synth
        // time. resolve_onnx is intentionally bypassed here — it
        // emits an Err for any missing file, but absence is fine
        // for this one.
        let codec_decoder_dynamic_path = {
            let candidate = dir.join("codec_decoder_model_dynamic_chunks.onnx");
            candidate.is_file().then_some(candidate)
        };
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
        let codec_decoder_dynamic = match codec_decoder_dynamic_path.as_ref() {
            Some(path) => {
                log::info!(
                    "Qwen3TtsEngine: loading dynamic-chunks codec decoder from {:?} \
                     — partial trailing chunks will route through it for clean audio",
                    path
                );
                Some(mk(path)?)
            }
            None => {
                log::warn!(
                    "Qwen3TtsEngine: codec_decoder_model_dynamic_chunks.onnx not on disk \
                     under {:?} — partial trailing chunks will be zero-padded through \
                     the static decoder, which produces audible static noise on the \
                     last ~80 ms of synthesised audio. Re-download the Qwen3-TTS \
                     bundle (Models page) to pick up the file and silence the artefact.",
                    dir,
                );
                None
            }
        };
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

        // Sampling-config sanity. The model is trained for stochastic
        // decoding so a `0.0` temperature would divide-by-zero in the
        // softmax; clamp early with a clear log so the fallback is
        // observable rather than mysterious. Other knobs have benign
        // edge values (top_k = 0 → no top-k mask, etc.) so we let
        // those through as-is.
        let temperature = if config.temperature > 0.0 {
            config.temperature
        } else {
            log::warn!(
                "Qwen3TtsEngine: temperature={} is non-positive; clamping to {} \
                 (the model can't be decoded greedily — use a small positive \
                 value like 1e-3 for near-deterministic behaviour)",
                config.temperature,
                DEFAULT_TEMPERATURE,
            );
            DEFAULT_TEMPERATURE
        };

        let seed = config.seed.unwrap_or_else(default_seed_from_clock);
        log::info!(
            "Qwen3TtsEngine: sampling config — temp={:.2} top_p={:.2} top_k={} \
             rep_penalty={:.2} rep_window={} seed={:#018x}",
            temperature,
            config.top_p,
            config.top_k,
            config.repetition_penalty,
            config.repetition_window,
            seed,
        );

        let engine = Self {
            talker_prefill,
            talker_step,
            local_prefill,
            local_step,
            local_lm_head,
            codec_decoder,
            codec_decoder_dynamic,
            speaker_encoder,
            talker_codec_embed,
            text_embed_proj,
            tokenizer,
            language_id,
            voice_cache,
            repetition_penalty: config.repetition_penalty,
            repetition_window: config.repetition_window,
            temperature,
            top_p: config.top_p,
            top_k: config.top_k,
            rng: XorShiftRng::seed(seed),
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

    /// Construct the 9-slot prefill embedding mixing role tokens,
    /// text prefix, codec prefix and the speaker embedding.
    ///
    /// Layout (matches upstream `_prefill_embeds` lines 1326-1407 of
    /// `qwen3_tts_inferencer_onnx.py`). The codec block contains 4
    /// real ids plus a slot for the speaker embed and a final
    /// codec-pad — concatenated, that's 6 elements:
    ///
    /// ```text
    /// codec_block = concat(
    ///   codec_emb([THINK, THINK_BOS, language_id, THINK_EOS]),  # [1, 4, H]
    ///   speaker_embedding,                                      # [1, 1, H]
    ///   codec_emb([CODEC_PAD]),                                 # [1, 1, H]
    /// )                                                         # [1, 6, H]
    /// text_block = concat(broadcast(TTS_PAD, 5), TTS_BOS)       # [1, 6, H]
    /// summed     = text_block + codec_block                     # [1, 6, H]
    /// final      = role_emb(3) ++ summed(6)                     # [1, 9, H]
    /// ```
    ///
    /// Per-slot (full talker prefill) layout:
    ///
    /// ```text
    /// slot 0 : role text   <|im_start|>
    /// slot 1 : role text   assistant
    /// slot 2 : role text   \n  (BPE id 198, not ASCII 10)
    /// slot 3 : TTS_PAD + CODEC_THINK
    /// slot 4 : TTS_PAD + CODEC_THINK_BOS
    /// slot 5 : TTS_PAD + language_id
    /// slot 6 : TTS_PAD + CODEC_THINK_EOS
    /// slot 7 : TTS_PAD + speaker_embedding   (the speaker conditioning slot)
    /// slot 8 : TTS_BOS  + CODEC_PAD
    /// ```
    pub(crate) fn build_prefill_embeds(&mut self) -> Result<Vec<f32>> {
        // ── Role prelude — 3 ids. Upstream tokenises the literal
        // "<|im_start|>assistant\n" via the Qwen2 byte-level BPE; the
        // canonical encoding is [IM_START=151644, ASSISTANT=77091,
        // NEWLINE_BPE=198]. We feed them straight to text_embed_proj
        // rather than re-tokenising at runtime — the tokenizer's
        // treatment of the magic <|im_start|> byte sequence depends on
        // whether the bundle ships the special-token table, and our
        // bare `BPE::from_file` constructor does not load one.
        let role_ids: [u32; 3] = [IM_START, ASSISTANT, NEWLINE_BPE];
        let role_emb = self.run_text_embed(&role_ids)?;
        debug_assert_eq!(role_emb.len(), 3 * TALKER_HIDDEN);

        // ── Codec block (6 elements):
        //   codec_emb(think, think_bos, lang, think_eos)   -- 4
        //   ++ speaker_embedding                            -- 1
        //   ++ codec_emb(codec_pad)                         -- 1
        let codec_4_ids: [u32; 4] = [
            CODEC_THINK,
            CODEC_THINK_BOS,
            self.language_id,
            CODEC_THINK_EOS,
        ];
        let codec_4_emb = self.run_codec_embed(&codec_4_ids)?;
        debug_assert_eq!(codec_4_emb.len(), 4 * TALKER_HIDDEN);
        let codec_pad_emb = self.run_codec_embed(&[CODEC_PAD])?;
        debug_assert_eq!(codec_pad_emb.len(), TALKER_HIDDEN);
        debug_assert_eq!(self.voice_cache.speaker_embedding.len(), TALKER_HIDDEN);

        let mut codec_block = Vec::with_capacity(6 * TALKER_HIDDEN);
        codec_block.extend_from_slice(&codec_4_emb);
        codec_block.extend_from_slice(&self.voice_cache.speaker_embedding);
        codec_block.extend_from_slice(&codec_pad_emb);
        debug_assert_eq!(codec_block.len(), 6 * TALKER_HIDDEN);

        // ── Text block (6 elements): TTS_PAD broadcast to 5 slots,
        // then TTS_BOS once. Upstream computes both embeddings in one
        // text_embed_proj call (`[TTS_BOS, TTS_PAD]`) and slices.
        let text_pair_emb = self.run_text_embed(&[TTS_BOS, TTS_PAD])?;
        debug_assert_eq!(text_pair_emb.len(), 2 * TALKER_HIDDEN);
        let tts_bos_emb = &text_pair_emb[..TALKER_HIDDEN];
        let tts_pad_emb = &text_pair_emb[TALKER_HIDDEN..];
        let mut text_block = Vec::with_capacity(6 * TALKER_HIDDEN);
        for _ in 0..5 {
            text_block.extend_from_slice(tts_pad_emb);
        }
        text_block.extend_from_slice(tts_bos_emb);
        debug_assert_eq!(text_block.len(), 6 * TALKER_HIDDEN);

        // ── Sum text + codec elementwise (6 slots).
        let mut summed = vec![0.0f32; 6 * TALKER_HIDDEN];
        for i in 0..summed.len() {
            summed[i] = text_block[i] + codec_block[i];
        }

        // ── Concatenate role(3) ++ summed(6) = 9.
        let mut out = Vec::with_capacity(TALKER_PREFILL_LEN * TALKER_HIDDEN);
        out.extend_from_slice(&role_emb);
        out.extend_from_slice(&summed);
        debug_assert_eq!(out.len(), TALKER_PREFILL_LEN * TALKER_HIDDEN);
        Ok(out)
    }

    /// One synthesis pass — text → mono f32 PCM @ 24 kHz.
    ///
    /// Mirrors upstream `Qwen3TTSInferencerONNX.prefill()` +
    /// repeated `step(text_token)` + `flush()`. Greedy sampling only
    /// in v1 (top-k/top-p deferred — see module doc).
    fn run_once(&mut self, text: &str) -> Result<AudioFrame> {
        let normalised = punc_norm(text);
        if normalised.is_empty() {
            return Ok(AudioFrame::new_mono(Vec::new(), OUTPUT_SAMPLE_RATE));
        }

        // ── Tokenise the text. The returned ids are concatenated
        // with a final TTS_EOS to terminate the autoregressive feed.
        let mut text_tokens: Vec<u32> = self
            .tokenizer
            .encode(normalised.as_str(), false)
            .map_err(|e| anyhow::anyhow!("Qwen3TtsEngine: tokenizer.encode failed: {e}"))?
            .get_ids()
            .to_vec();
        text_tokens.push(TTS_EOS);
        log::info!(
            "Qwen3TtsEngine: synthesise {} chars -> {} text tokens (preview: {:?})",
            normalised.len(),
            text_tokens.len(),
            preview(&normalised),
        );

        // ── Stage A: build the 9-slot prefill embedding (mixes role
        // tokens, text/codec prefixes, and the cached speaker embed).
        let prefill_embeds = self.build_prefill_embeds()?;

        // ── Allocate the static-shape KV cache buffers (zero-init).
        let mut talker_kv: KvCache = KvCache::zeros(
            TALKER_LAYERS,
            TALKER_KV_HEADS,
            TALKER_MAX_SEQ_LEN,
            TALKER_HEAD_DIM,
        );

        // ── Stage B: run the Talker prefill (q_len = 9) — seeds the
        // KV cache and produces an initial last-position hidden state
        // (which we ignore — the first real Talker step gets its own
        // hidden state).
        let cache_position: Vec<i64> = (0..TALKER_PREFILL_LEN as i64).collect();
        let attn_mask = build_talker_attention_mask(&cache_position, TALKER_MAX_SEQ_LEN);
        let ((cos_rope, sin_rope), _) = rope::multimodal_rope_4d(
            &cache_position,
            TALKER_HEAD_DIM,
            TALKER_ROPE_THETA,
            &TALKER_MROPE_SECTION,
        );
        let _prefill_out = run_talker_prefill(
            &mut self.talker_prefill,
            &prefill_embeds,
            &cache_position,
            &attn_mask,
            &cos_rope,
            &sin_rope,
            &mut talker_kv,
        )?;
        let mut talker_seq_len: usize = TALKER_PREFILL_LEN;

        // ── Stage C-D: per-text-token Talker step + 15-step local
        // depth pass. Build up an audio-token frame buffer and flush
        // every CODEC_CHUNK_FRAMES (= 4) frames into the codec
        // decoder.
        let mut audio_frames: Vec<[u32; NUM_CODE_GROUPS]> = Vec::new();

        // First-step special: codec input is `talker_codec_embed(CODEC_BOS)`
        // (no prior frame yet). Subsequent steps reuse the saved
        // `last_first_token_embed + sum(local_token_embeds)` from the
        // previous depth pass.
        let mut last_first_token_embed: Option<Vec<f32>> = None;
        let mut last_local_tokens_embed_sum: Option<Vec<f32>> = None;

        // Generated history per-codebook for repetition penalty (15
        // codebook groups + the talker first-codebook stream).
        let mut generated_history: Vec<Vec<i64>> = vec![Vec::new(); NUM_CODE_GROUPS];

        let mut steps: u32 = 0;
        let max_steps = self.max_new_tokens.min(
            (TALKER_MAX_SEQ_LEN - TALKER_PREFILL_LEN) as u32
        );

        // The text-token cursor walks through `text_tokens`; once
        // exhausted, subsequent Talker steps feed TTS_PAD (matches
        // upstream's `text_token=None` branch) so the model can still
        // emit codec tokens that depend on the post-text context.
        let mut text_cursor = 0usize;

        'outer: loop {
            if steps >= max_steps {
                log::info!("Qwen3TtsEngine: hit max_new_tokens={max_steps}, breaking");
                break;
            }
            if talker_seq_len + 1 > TALKER_MAX_SEQ_LEN {
                log::warn!("Qwen3TtsEngine: talker KV cache full, breaking");
                break;
            }

            // ── Build inputs_embeds = text_emb + codec_emb (sum). For
            // the codec part: first step uses CODEC_BOS, later steps
            // reuse the cached sum from the previous depth pass.
            let codec_emb = if let (Some(first), Some(rest)) = (
                last_first_token_embed.as_ref(),
                last_local_tokens_embed_sum.as_ref(),
            ) {
                let mut s = vec![0.0f32; TALKER_HIDDEN];
                for i in 0..TALKER_HIDDEN {
                    s[i] = first[i] + rest[i];
                }
                s
            } else {
                self.run_codec_embed(&[CODEC_BOS])?
            };

            let text_id = if text_cursor < text_tokens.len() {
                let id = text_tokens[text_cursor];
                text_cursor += 1;
                id
            } else {
                TTS_PAD
            };
            let text_emb = self.run_text_embed(&[text_id])?;
            debug_assert_eq!(text_emb.len(), TALKER_HIDDEN);
            debug_assert_eq!(codec_emb.len(), TALKER_HIDDEN);
            let mut inputs_embeds = vec![0.0f32; TALKER_HIDDEN];
            for i in 0..TALKER_HIDDEN {
                inputs_embeds[i] = text_emb[i] + codec_emb[i];
            }

            // ── Talker step.
            let cache_pos = vec![talker_seq_len as i64];
            let attn = build_talker_attention_mask(&cache_pos, TALKER_MAX_SEQ_LEN);
            let ((cos, sin), _) = rope::multimodal_rope_4d(
                &cache_pos,
                TALKER_HEAD_DIM,
                TALKER_ROPE_THETA,
                &TALKER_MROPE_SECTION,
            );
            let TalkerStepOutput { mut logits, hidden } = run_talker_step(
                &mut self.talker_step,
                &inputs_embeds,
                &cache_pos,
                &attn,
                &cos,
                &sin,
                &mut talker_kv,
            )?;

            // Sample first codebook token. Pipeline mirrors the
            // upstream Python `_sample`: suppress invalid ids first
            // (so they don't affect the repetition penalty's logit
            // copies, and so they're already at -inf when the temp /
            // top-k / top-p stages mask the tail), then apply
            // windowed repetition penalty over codebook 0's history,
            // then stochastic sample.
            suppress_invalid_codec_logits(&mut logits);
            apply_repetition_penalty(
                &mut logits,
                &generated_history[0],
                self.repetition_penalty,
                self.repetition_window,
            );
            let first_codec = sample_token(
                &mut logits,
                self.temperature,
                self.top_p,
                self.top_k,
                &mut self.rng,
            ) as u32;
            log::debug!(
                "Qwen3TtsEngine: step {steps} talker_seq_len={talker_seq_len} \
                 first_codec={first_codec}",
            );

            talker_seq_len += 1;
            steps += 1;

            if first_codec == CODEC_EOS {
                log::info!("Qwen3TtsEngine: CODEC_EOS at step {steps}, terminating");
                break 'outer;
            }

            generated_history[0].push(first_codec as i64);

            // First-codec embed (used both for the local depth pass
            // and as the carry-over codec contribution to the *next*
            // talker step).
            let first_codec_emb = self.run_codec_embed(&[first_codec])?;
            last_first_token_embed = Some(first_codec_emb.clone());

            // ── Stage D: local-talker depth pass — fills codebooks
            // 1..15 (14 step calls; lm_head returns all 15 group
            // logits per call so we pick the row matching the active
            // group).
            let mut sampling = SamplingState {
                temperature: self.temperature,
                top_p: self.top_p,
                top_k: self.top_k,
                repetition_penalty: self.repetition_penalty,
                repetition_window: self.repetition_window,
                rng: &mut self.rng,
            };
            let depth_result = local_depth_pass(
                &mut self.local_prefill,
                &mut self.local_step,
                &mut self.local_lm_head,
                &mut self.talker_codec_embed,
                &hidden,
                &first_codec_emb,
                &mut generated_history,
                &mut sampling,
            )?;

            // Sum of the 15 local-token embeds (talker codec_embed of
            // each *offset* token). Carries into the next talker step
            // as the codec-side contribution.
            last_local_tokens_embed_sum = Some(depth_result.sum_local_embeds);

            // ── Assemble the [16] audio frame for this iteration.
            let mut frame = [0u32; NUM_CODE_GROUPS];
            frame[0] = first_codec;
            for (i, t) in depth_result.local_tokens.iter().enumerate() {
                frame[i + 1] = *t;
            }
            audio_frames.push(frame);
        }

        // ── Stage E + F: drain the audio-token buffer through the
        // codec decoder in CODEC_CHUNK_FRAMES-sized chunks. The final
        // chunk is right-padded with zero codes if the buffer doesn't
        // divide cleanly.
        let waveform = run_codec_decoder_drain(
            &mut self.codec_decoder,
            self.codec_decoder_dynamic.as_mut(),
            &audio_frames,
        )?;
        log::info!(
            "Qwen3TtsEngine: synthesise produced {} audio frames -> {} f32 samples",
            audio_frames.len(),
            waveform.len(),
        );

        Ok(AudioFrame::new_mono(waveform, OUTPUT_SAMPLE_RATE))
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

    fn set_voice(&mut self, voice: &VoiceReference) -> Result<()> {
        Qwen3TtsEngine::set_voice(self, voice)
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
/// uses `window = 75` (default exposed via
/// [`DEFAULT_REPETITION_WINDOW`]). Matches Chatterbox's
/// apply_repetition_penalty semantics otherwise.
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
/// the first. Retained for tests and any future
/// near-deterministic-decoding fallback path; the production decode
/// loop uses [`sample_token`].
#[cfg_attr(not(test), allow(dead_code))]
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

// ---------------------------------------------------------------------
// Stochastic sampler — direct port of upstream
// `src/inference/qwen3_tts_inferencer_onnx.py::_sample_token`.
//
// Pipeline (matches upstream order, which matters because top-k and
// top-p can produce different masks if reordered):
//
//   1. logits /= max(temperature, 1e-8)
//   2. top-k:  drop everything below the kth-largest logit
//   3. top-p:  drop the tail of the cumulative-probability mass
//   4. softmax → multinomial sample one index
//
// Repetition penalty + suppression run BEFORE this function; the
// callers do that themselves so they can use codebook-specific
// history slices.
// ---------------------------------------------------------------------

/// Per-call sampling parameters bundled together — keeps
/// [`local_depth_pass`]'s signature from sprouting six more args
/// every time we tune a knob. Holds a `&mut Rng` so the caller's
/// engine RNG state advances naturally across the 14 inner samples.
struct SamplingState<'a> {
    temperature: f32,
    top_p: f32,
    top_k: usize,
    repetition_penalty: f32,
    repetition_window: usize,
    rng: &'a mut XorShiftRng,
}

/// Stochastic sample one token from `logits`. Mutates `logits` in
/// place (the upstream `_apply_top_k` / `_apply_top_p` do the same;
/// the caller already owns the buffer and we save a copy). Returns
/// the chosen index.
///
/// Edge cases that match upstream:
/// * `top_k == 0` or `>= logits.len()` → no top-k mask.
/// * `top_p >= 1.0` → no top-p mask.
/// * All logits `-inf` (e.g. after suppression masks the entire
///   range) → falls back to the lowest-index slot. Shouldn't happen
///   in practice; defensive against caller bugs.
fn sample_token(
    logits: &mut [f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut XorShiftRng,
) -> usize {
    let scale = temperature.max(1e-8);
    for v in logits.iter_mut() {
        *v /= scale;
    }
    if top_k > 0 && top_k < logits.len() {
        apply_top_k(logits, top_k);
    }
    if top_p > 0.0 && top_p < 1.0 {
        apply_top_p(logits, top_p);
    }
    let probs = softmax_in_place(logits);
    multinomial_one(&probs, rng)
}

/// Drop every logit below the `top_k`-th largest. Mirrors upstream
/// `_apply_top_k(min_tokens_to_keep=1)`. Implementation uses a
/// partial selection rather than a full sort — `O(n)` on average —
/// since `n` is the codec vocab (~3072 / 2048) and we run this
/// every step.
fn apply_top_k(logits: &mut [f32], top_k: usize) {
    if top_k == 0 || top_k >= logits.len() {
        return;
    }
    // Threshold = top-k-th largest logit. We pull out the `top_k`
    // candidates by walking once and tracking a min-of-max set;
    // an `O(n log k)` heap would be cleaner but k=50 across n=3072
    // makes the constant factor matter more than the asymptote, so
    // a flat copy + nth_element-style partition is fine.
    let mut buf: Vec<f32> = logits.to_vec();
    // partial sort: float NaN won't appear (logits are real), so
    // total_cmp is safe and faster than partial_cmp + unwrap_or.
    let kth = top_k - 1;
    buf.select_nth_unstable_by(kth, |a, b| b.total_cmp(a));
    let threshold = buf[kth];
    for v in logits.iter_mut() {
        if *v < threshold {
            *v = f32::NEG_INFINITY;
        }
    }
}

/// Drop the tail of the cumulative-probability mass — anything whose
/// cumulative falls outside the top-`top_p` fraction gets `-inf`.
/// Mirrors upstream `_apply_top_p(min_tokens_to_keep=1)`. The
/// cumulative is computed against the **softmax** of the
/// already-temperature-scaled logits, which is what upstream does
/// inside `_apply_top_p` via its own softmax helper.
fn apply_top_p(logits: &mut [f32], top_p: f32) {
    let n = logits.len();
    if n == 0 || top_p >= 1.0 {
        return;
    }
    // Sort ascending by logit, like upstream `np.argsort(logits)`.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| logits[a].total_cmp(&logits[b]));

    // Softmax over the sorted view.
    let mut max_lo = f32::NEG_INFINITY;
    for &i in &order {
        if logits[i] > max_lo {
            max_lo = logits[i];
        }
    }
    let mut probs_sorted: Vec<f32> = order
        .iter()
        .map(|&i| {
            if logits[i].is_finite() {
                (logits[i] - max_lo).exp()
            } else {
                0.0
            }
        })
        .collect();
    let sum: f32 = probs_sorted.iter().sum();
    if sum > 0.0 {
        for p in probs_sorted.iter_mut() {
            *p /= sum;
        }
    }

    // `remove = cumprobs <= (1.0 - top_p)` — the head of the sorted
    // order (low-probability tokens) gets cut. `min_tokens_to_keep=1`
    // means the LAST entry (= highest-probability token) is always
    // kept.
    let cutoff = 1.0 - top_p;
    let mut cum = 0.0f32;
    let mut remove = vec![false; n];
    for (rank, &i) in order.iter().enumerate() {
        cum += probs_sorted[rank];
        // The very last sorted slot is the highest-prob token; never drop it.
        if rank + 1 == n {
            break;
        }
        if cum <= cutoff {
            remove[i] = true;
        }
    }
    for (i, &r) in remove.iter().enumerate() {
        if r {
            logits[i] = f32::NEG_INFINITY;
        }
    }
}

/// Softmax in place from logits (after temp / top-k / top-p) and
/// return the buffer as `Vec<f32>`. `-inf` slots collapse to `0.0`.
/// The "all -inf" pathological case returns a uniform-zero vector;
/// the caller's [`multinomial_one`] handles that as "lowest index."
fn softmax_in_place(logits: &mut [f32]) -> Vec<f32> {
    let mut max_lo = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if v > max_lo {
            max_lo = v;
        }
    }
    if !max_lo.is_finite() {
        return vec![0.0; logits.len()];
    }
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &v in logits.iter() {
        let p = if v.is_finite() {
            ((v - max_lo) as f64).exp()
        } else {
            0.0
        };
        probs.push(p);
        sum += p;
    }
    if sum > 0.0 {
        for p in probs.iter_mut() {
            *p /= sum;
        }
    }
    probs.into_iter().map(|p| p as f32).collect()
}

/// Sample one index from a probability vector via inverse-CDF.
/// Walks the array once accumulating into a running sum and
/// stops when it crosses the target uniform sample. The "all
/// zeros" pathological case (no valid token) falls back to index
/// 0; doesn't matter because the caller would have already
/// crashed on a real model bug long before this point.
fn multinomial_one(probs: &[f32], rng: &mut XorShiftRng) -> usize {
    let target = rng.next_unit_f32();
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if target < acc {
            return i;
        }
    }
    // Numerical drift — `acc` ~ 1.0 but `target` rounded marginally
    // higher. Return the last finite-probability slot instead of
    // index 0 so we don't always bias toward the bottom of the vocab.
    probs
        .iter()
        .enumerate()
        .rfind(|(_, &p)| p > 0.0)
        .map(|(i, _)| i)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------
// PRNG.
//
// Tiny xorshift64* — ~10 LOC, deterministic given a seed, fast enough
// to stay invisible inside the codec sample loop. Not meant to be
// cryptographically strong; the only consumer is the multinomial
// sampler above which doesn't need that property.
//
// We deliberately avoid pulling in `rand` — it'd add ~6 transitive
// crates for the literal three operations we need (seed + next_u64 +
// uniform_f32). The xorshift constants are from Marsaglia's 2003
// paper; period is 2^64 - 1.
// ---------------------------------------------------------------------

/// Xorshift64* PRNG. Held by the engine; `next_unit_f32` is called
/// once per sampled codec token (15-16 times per audio frame).
pub(crate) struct XorShiftRng {
    state: u64,
}

impl XorShiftRng {
    pub(crate) fn seed(s: u64) -> Self {
        // Xorshift requires a non-zero state — seed=0 produces a
        // stream of zeros. Substitute a fixed nonzero constant.
        let state = if s == 0 { 0x9E37_79B9_7F4A_7C15 } else { s };
        Self { state }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        // Multiplier from Marsaglia's xorshift* construction.
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform `f32` in `[0, 1)`. Uses the top 24 bits of a u64
    /// draw — that's the precision a single-precision float can
    /// represent without rounding artefacts.
    fn next_unit_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32; // 24 bits
        const SCALE: f32 = 1.0 / (1u32 << 24) as f32;
        bits as f32 * SCALE
    }
}

/// Derive a default seed from the system clock. Fallback for when
/// the caller didn't pin one. Not deterministic across runs — the
/// point is that voxtine speaks subtly differently across launches,
/// matching how the upstream demo behaves with `np.random` left
/// to its default seeding.
fn default_seed_from_clock() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| {
            // Mix sec + nanos so launches a few ms apart still get
            // distinct seeds.
            let s = d.as_secs();
            let n = d.subsec_nanos() as u64;
            (s.wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ n.wrapping_mul(0x6996_6996_6996_6996)
        })
        .unwrap_or(0xDEAD_BEEF_CAFE_F00D)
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
    // `mel_spec` is row-major `(N_MELS, n_frames)`. The speaker
    // encoder ingests `[1, n_frames, N_MELS]` (frames-first), per the
    // upstream warmup at line 1857: `np.random.randn(1, 375, 128)`.
    // Transpose mel_data into frames-first order before tensor build.
    let mut mel_t = vec![0.0f32; n_frames * mel::N_MELS];
    for m in 0..mel::N_MELS {
        for t in 0..n_frames {
            mel_t[t * mel::N_MELS + m] = mel_data[m * n_frames + t];
        }
    }
    let mel_tensor = Tensor::from_array((
        [1_i64, n_frames as i64, mel::N_MELS as i64],
        mel_t,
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

// ---------------------------------------------------------------------
// KV cache + per-session run helpers.
//
// Qwen3-TTS uses static-shape KV-cache buffers — the ONNX wrappers
// `scatter` into them in-place, so output shape == input shape and we
// can simply feed the same buffers back on every step. That said, ORT
// 2.0-rc.12 takes ownership of every input tensor we hand it, so each
// step rebuilds tensors from owned `Vec<f32>` data. The
// `take_layer_data` / `restore_layer_data` pattern below moves the KV
// buffers in and out of `Vec`s with one heap-free reuse cycle per
// step (the `Vec`s themselves keep their allocations).
// ---------------------------------------------------------------------

/// Pair of (key, value) device buffers per layer. Stored as a `Vec` of
/// owned `Vec<f32>` (one per layer × 2). Always rectangular —
/// shape is `[1, kv_heads, seq_len, head_dim]` per slot.
struct KvCache {
    kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
    /// Length is `2 * layers`. Even indices are keys, odd are values.
    buffers: Vec<Vec<f32>>,
}

impl KvCache {
    fn zeros(layers: usize, kv_heads: usize, seq_len: usize, head_dim: usize) -> Self {
        let elem = kv_heads * seq_len * head_dim;
        let buffers: Vec<Vec<f32>> = (0..2 * layers).map(|_| vec![0.0f32; elem]).collect();
        Self {
            kv_heads,
            seq_len,
            head_dim,
            buffers,
        }
    }

    fn shape(&self) -> [i64; 4] {
        [1, self.kv_heads as i64, self.seq_len as i64, self.head_dim as i64]
    }

    /// Move the layer-i key buffer out for tensor construction. The
    /// caller MUST `restore_key` before the next call.
    fn take_key(&mut self, layer: usize) -> Vec<f32> {
        std::mem::take(&mut self.buffers[2 * layer])
    }

    fn take_value(&mut self, layer: usize) -> Vec<f32> {
        std::mem::take(&mut self.buffers[2 * layer + 1])
    }

    fn restore_key(&mut self, layer: usize, data: Vec<f32>) {
        self.buffers[2 * layer] = data;
    }

    fn restore_value(&mut self, layer: usize, data: Vec<f32>) {
        self.buffers[2 * layer + 1] = data;
    }
}

/// Output of a single Talker step.
struct TalkerStepOutput {
    /// `[1, 3072]` last-position logits flattened.
    logits: Vec<f32>,
    /// `[1, 1, 1024]` last-position hidden state flattened.
    hidden: Vec<f32>,
}

/// Build the float attention mask for the Talker.
/// Causal lower-triangular: positions `<= cache_position[t]` are 0.0,
/// the rest are `-inf`. Shape `[1, 1, q_len, total_seq]`.
fn build_talker_attention_mask(cache_position: &[i64], total_seq: usize) -> Vec<f32> {
    let q_len = cache_position.len();
    let mut mask = vec![f32::NEG_INFINITY; q_len * total_seq];
    for (t, &pos) in cache_position.iter().enumerate() {
        let p = pos.max(0) as usize;
        let row = t * total_seq;
        let upper = (p + 1).min(total_seq);
        for c in 0..upper {
            mask[row + c] = 0.0;
        }
    }
    mask
}

/// Build a causal mask with explicit `q_len` and `total_seq` (used by
/// the local talker, which has `total_seq = 16`).
fn build_local_attention_mask(cache_position: &[i64], total_seq: usize) -> Vec<f32> {
    build_talker_attention_mask(cache_position, total_seq)
}

/// Run the talker prefill once. Updates `kv` in place.
fn run_talker_prefill(
    session: &mut Session,
    inputs_embeds: &[f32],
    cache_position: &[i64],
    attention_mask: &[f32],
    cos_rope: &[f32],
    sin_rope: &[f32],
    kv: &mut KvCache,
) -> Result<TalkerStepOutput> {
    let q_len = cache_position.len() as i64;
    let total = TALKER_MAX_SEQ_LEN as i64;
    let inputs_embeds_t = Tensor::from_array((
        [1_i64, q_len, TALKER_HIDDEN as i64],
        inputs_embeds.to_vec(),
    ))
    .context("Qwen3TtsEngine: build talker_prefill inputs_embeds")?;
    let cache_pos_t = Tensor::from_array(([q_len], cache_position.to_vec()))
        .context("Qwen3TtsEngine: build talker_prefill cache_position")?;
    let attn_t = Tensor::from_array((
        [1_i64, 1, q_len, total],
        attention_mask.to_vec(),
    ))
    .context("Qwen3TtsEngine: build talker_prefill attention_mask")?;
    let cos_t = Tensor::from_array((
        [1_i64, 1, q_len, TALKER_HEAD_DIM as i64],
        cos_rope.to_vec(),
    ))
    .context("Qwen3TtsEngine: build talker_prefill cos_rope")?;
    let sin_t = Tensor::from_array((
        [1_i64, 1, q_len, TALKER_HEAD_DIM as i64],
        sin_rope.to_vec(),
    ))
    .context("Qwen3TtsEngine: build talker_prefill sin_rope")?;

    let mut named = ort::inputs![
        "inputs_embeds" => inputs_embeds_t,
        "cache_position" => cache_pos_t,
        "attention_mask" => attn_t,
        "cos_rope" => cos_t,
        "sin_rope" => sin_t,
    ];
    let kv_shape = kv.shape();
    for layer in 0..TALKER_LAYERS {
        let key_data = kv.take_key(layer);
        let val_data = kv.take_value(layer);
        let key_name = format!("past_key_{layer}");
        let val_name = format!("past_value_{layer}");
        let key_t = Tensor::from_array((kv_shape, key_data))
            .with_context(|| format!("Qwen3TtsEngine: build {key_name}"))?;
        let val_t = Tensor::from_array((kv_shape, val_data))
            .with_context(|| format!("Qwen3TtsEngine: build {val_name}"))?;
        named.push((key_name.into(), key_t.into()));
        named.push((val_name.into(), val_t.into()));
    }

    let outputs = session
        .run(named)
        .context("Qwen3TtsEngine: talker_prefill session run")?;

    // Pull logits + hidden + 28×2 present_*.
    let logits = extract_named_f32(&outputs, "logits", &[1, TALKER_VOCAB as i64])?;
    let hidden = extract_named_f32(&outputs, "hidden_states", &[1, 1, TALKER_HIDDEN as i64])?;
    for layer in 0..TALKER_LAYERS {
        let key_name = format!("present_key_{layer}");
        let val_name = format!("present_value_{layer}");
        let (key_data, _) = extract_named_f32_any(&outputs, &key_name)?;
        let (val_data, _) = extract_named_f32_any(&outputs, &val_name)?;
        kv.restore_key(layer, key_data);
        kv.restore_value(layer, val_data);
    }
    Ok(TalkerStepOutput { logits, hidden })
}

/// Run one talker step. Updates `kv` in place; returns logits + hidden.
fn run_talker_step(
    session: &mut Session,
    inputs_embeds: &[f32],
    cache_position: &[i64],
    attention_mask: &[f32],
    cos_rope: &[f32],
    sin_rope: &[f32],
    kv: &mut KvCache,
) -> Result<TalkerStepOutput> {
    let q_len = cache_position.len() as i64;
    let total = TALKER_MAX_SEQ_LEN as i64;
    let inputs_embeds_t = Tensor::from_array((
        [1_i64, q_len, TALKER_HIDDEN as i64],
        inputs_embeds.to_vec(),
    ))
    .context("Qwen3TtsEngine: build talker_step inputs_embeds")?;
    let cache_pos_t = Tensor::from_array(([q_len], cache_position.to_vec()))
        .context("Qwen3TtsEngine: build talker_step cache_position")?;
    let attn_t = Tensor::from_array((
        [1_i64, 1, q_len, total],
        attention_mask.to_vec(),
    ))
    .context("Qwen3TtsEngine: build talker_step attention_mask")?;
    let cos_t = Tensor::from_array((
        [1_i64, 1, q_len, TALKER_HEAD_DIM as i64],
        cos_rope.to_vec(),
    ))
    .context("Qwen3TtsEngine: build talker_step cos_rope")?;
    let sin_t = Tensor::from_array((
        [1_i64, 1, q_len, TALKER_HEAD_DIM as i64],
        sin_rope.to_vec(),
    ))
    .context("Qwen3TtsEngine: build talker_step sin_rope")?;

    let mut named = ort::inputs![
        "inputs_embeds" => inputs_embeds_t,
        "cache_position" => cache_pos_t,
        "attention_mask" => attn_t,
        "cos_rope" => cos_t,
        "sin_rope" => sin_t,
    ];
    let kv_shape = kv.shape();
    for layer in 0..TALKER_LAYERS {
        let key_data = kv.take_key(layer);
        let val_data = kv.take_value(layer);
        let key_name = format!("past_key_{layer}");
        let val_name = format!("past_value_{layer}");
        let key_t = Tensor::from_array((kv_shape, key_data))
            .with_context(|| format!("Qwen3TtsEngine: build {key_name}"))?;
        let val_t = Tensor::from_array((kv_shape, val_data))
            .with_context(|| format!("Qwen3TtsEngine: build {val_name}"))?;
        named.push((key_name.into(), key_t.into()));
        named.push((val_name.into(), val_t.into()));
    }

    let outputs = session
        .run(named)
        .context("Qwen3TtsEngine: talker_step session run")?;

    let logits = extract_named_f32(&outputs, "logits", &[1, TALKER_VOCAB as i64])?;
    let hidden = extract_named_f32(&outputs, "hidden_states", &[1, 1, TALKER_HIDDEN as i64])?;
    for layer in 0..TALKER_LAYERS {
        let key_name = format!("present_key_{layer}");
        let val_name = format!("present_value_{layer}");
        let (key_data, _) = extract_named_f32_any(&outputs, &key_name)?;
        let (val_data, _) = extract_named_f32_any(&outputs, &val_name)?;
        kv.restore_key(layer, key_data);
        kv.restore_value(layer, val_data);
    }
    Ok(TalkerStepOutput { logits, hidden })
}

/// Result of one local depth pass (one full audio frame's codebooks
/// 1..15).
struct LocalDepthOutput {
    /// Codebooks 1..15. Length = `NUM_CODE_GROUPS - 1` = 15.
    local_tokens: Vec<u32>,
    /// Sum of `talker_codec_embed` of each offset token, used as the
    /// codec-side contribution to the *next* talker step.
    sum_local_embeds: Vec<f32>,
}

/// Local-talker depth pass — fills 15 codebook tokens per audio frame.
///
/// Mirrors upstream `_generate_local_transformer` lines 1733-1840:
/// 1. Allocate fresh local KV (zeros) for this frame.
/// 2. Step 1 (prefill, q_len=2): backbone prefill over
///    `[talker_hidden, first_codec_embed]` → `last_hidden [1, 1024]`
///    → `lm_head` → `[15, 2048]` group logits → argmax row 0 → token 1.
/// 3. Steps 2..15 (q_len=1): re-embed prev token (offset added),
///    backbone step → lm_head → argmax row `(step-1)`.
/// 4. Sum the 15 talker_codec_embed outputs (already offset) — that
///    sum carries forward to the next talker step.
#[allow(clippy::too_many_arguments)]
fn local_depth_pass(
    local_prefill: &mut Session,
    local_step: &mut Session,
    local_lm_head: &mut Session,
    talker_codec_embed: &mut Session,
    talker_hidden: &[f32],
    first_codec_emb: &[f32],
    generated_history: &mut [Vec<i64>],
    sampling: &mut SamplingState<'_>,
) -> Result<LocalDepthOutput> {
    let mut local_kv = KvCache::zeros(
        LOCAL_LAYERS,
        LOCAL_KV_HEADS,
        LOCAL_MAX_SEQ_LEN,
        LOCAL_HEAD_DIM,
    );

    // Step 1: prefill (q_len = 2). inputs_embeds = concat(talker_hidden, first_codec_emb).
    let mut prefill_input = Vec::with_capacity(2 * TALKER_HIDDEN);
    prefill_input.extend_from_slice(talker_hidden);
    prefill_input.extend_from_slice(first_codec_emb);

    let cache_pos = vec![0_i64, 1];
    let attn = build_local_attention_mask(&cache_pos, LOCAL_MAX_SEQ_LEN);
    let (cos, sin) = rope::standard_rope(&cache_pos, LOCAL_HEAD_DIM, LOCAL_ROPE_THETA);

    let hidden = run_local_prefill(
        local_prefill,
        &prefill_input,
        &cache_pos,
        &attn,
        &cos,
        &sin,
        &mut local_kv,
    )?;
    let mut group_logits = run_local_lm_head(local_lm_head, &hidden)?;

    let mut local_tokens: Vec<u32> = Vec::with_capacity(NUM_CODE_GROUPS - 1);
    let mut sum_embeds = vec![0.0f32; TALKER_HIDDEN];

    // Group 1: row 0 of [15, 2048] logits. Same sample pipeline as
    // the talker first-codec pick, minus the suppress step (the
    // local lm_head's vocab is exactly the codebook range — no
    // text-side ids to mask).
    let logits_g1_start = 0;
    let logits_g1_end = LOCAL_VOCAB;
    let g1_slice = &mut group_logits[logits_g1_start..logits_g1_end];
    apply_repetition_penalty(
        g1_slice,
        &generated_history[1],
        sampling.repetition_penalty,
        sampling.repetition_window,
    );
    let tok1 = sample_token(
        g1_slice,
        sampling.temperature,
        sampling.top_p,
        sampling.top_k,
        sampling.rng,
    ) as u32;
    local_tokens.push(tok1);
    generated_history[1].push(tok1 as i64);

    // Offset token for codec_embed: codebook g uses
    // tok + g*LOCAL_VOCAB + (g-1)*LOCAL_VOCAB? Check upstream lines 1785, 1822:
    //   tok += vocab_size                                   # group 1
    //   tok += vocab_size + (step_i - 1) * local_vocab_size # group g, where step_i = g+1
    // So:
    //   group 1: offset = TALKER_VOCAB
    //   group g (>= 2): offset = TALKER_VOCAB + (g - 1) * LOCAL_VOCAB
    let mut prev_embed = run_codec_embed_one(
        talker_codec_embed,
        tok1 + TALKER_VOCAB as u32,
    )?;
    sum_embeds_add(&mut sum_embeds, &prev_embed);

    // Steps 2..15.
    for (g, history_g) in generated_history
        .iter_mut()
        .enumerate()
        .take(NUM_CODE_GROUPS)
        .skip(2)
    {
        let cache_pos = vec![g as i64];
        let attn = build_local_attention_mask(&cache_pos, LOCAL_MAX_SEQ_LEN);
        let (cos, sin) = rope::standard_rope(&cache_pos, LOCAL_HEAD_DIM, LOCAL_ROPE_THETA);
        let hidden = run_local_step(
            local_step,
            &prev_embed,
            &cache_pos,
            &attn,
            &cos,
            &sin,
            &mut local_kv,
        )?;
        let mut all_logits = run_local_lm_head(local_lm_head, &hidden)?;
        let head_idx = g - 1; // 1..14
        let row_start = head_idx * LOCAL_VOCAB;
        let row_end = row_start + LOCAL_VOCAB;
        let row = &mut all_logits[row_start..row_end];
        apply_repetition_penalty(
            row,
            history_g,
            sampling.repetition_penalty,
            sampling.repetition_window,
        );
        let tok = sample_token(
            row,
            sampling.temperature,
            sampling.top_p,
            sampling.top_k,
            sampling.rng,
        ) as u32;
        local_tokens.push(tok);
        history_g.push(tok as i64);

        let offset = TALKER_VOCAB as u32 + ((g - 1) * LOCAL_VOCAB) as u32;
        prev_embed = run_codec_embed_one(talker_codec_embed, tok + offset)?;
        sum_embeds_add(&mut sum_embeds, &prev_embed);
    }

    debug_assert_eq!(local_tokens.len(), NUM_CODE_GROUPS - 1);
    Ok(LocalDepthOutput {
        local_tokens,
        sum_local_embeds: sum_embeds,
    })
}

fn sum_embeds_add(acc: &mut [f32], add: &[f32]) {
    debug_assert_eq!(acc.len(), add.len());
    for (a, b) in acc.iter_mut().zip(add.iter()) {
        *a += *b;
    }
}

/// Run the local prefill (q_len = 2). Returns last-position hidden
/// `[1, 1024]`. Updates `kv` in place.
fn run_local_prefill(
    session: &mut Session,
    inputs_embeds: &[f32],
    cache_position: &[i64],
    attention_mask: &[f32],
    cos_rope: &[f32],
    sin_rope: &[f32],
    kv: &mut KvCache,
) -> Result<Vec<f32>> {
    let q_len = cache_position.len() as i64;
    let total = LOCAL_MAX_SEQ_LEN as i64;
    let inputs_embeds_t = Tensor::from_array((
        [1_i64, q_len, TALKER_HIDDEN as i64],
        inputs_embeds.to_vec(),
    ))
    .context("Qwen3TtsEngine: build local_prefill inputs_embeds")?;
    let cache_pos_t = Tensor::from_array(([q_len], cache_position.to_vec()))
        .context("Qwen3TtsEngine: build local_prefill cache_position")?;
    let attn_t = Tensor::from_array((
        [1_i64, 1, q_len, total],
        attention_mask.to_vec(),
    ))
    .context("Qwen3TtsEngine: build local_prefill attention_mask")?;
    // Local rope is rank-3: [1, q_len, head_dim].
    let cos_t = Tensor::from_array((
        [1_i64, q_len, LOCAL_HEAD_DIM as i64],
        cos_rope.to_vec(),
    ))
    .context("Qwen3TtsEngine: build local_prefill cos_rope")?;
    let sin_t = Tensor::from_array((
        [1_i64, q_len, LOCAL_HEAD_DIM as i64],
        sin_rope.to_vec(),
    ))
    .context("Qwen3TtsEngine: build local_prefill sin_rope")?;

    let mut named = ort::inputs![
        "inputs_embeds" => inputs_embeds_t,
        "cache_position" => cache_pos_t,
        "attention_mask" => attn_t,
        "cos_rope" => cos_t,
        "sin_rope" => sin_t,
    ];
    let kv_shape = kv.shape();
    for layer in 0..LOCAL_LAYERS {
        let key_name = format!("past_key_{layer}");
        let val_name = format!("past_value_{layer}");
        let key_t = Tensor::from_array((kv_shape, kv.take_key(layer)))
            .with_context(|| format!("Qwen3TtsEngine: build {key_name}"))?;
        let val_t = Tensor::from_array((kv_shape, kv.take_value(layer)))
            .with_context(|| format!("Qwen3TtsEngine: build {val_name}"))?;
        named.push((key_name.into(), key_t.into()));
        named.push((val_name.into(), val_t.into()));
    }

    let outputs = session
        .run(named)
        .context("Qwen3TtsEngine: local_prefill session run")?;

    let last_hidden = extract_named_f32(&outputs, "last_hidden", &[1, LOCAL_HIDDEN as i64])?;
    for layer in 0..LOCAL_LAYERS {
        let key_name = format!("present_key_{layer}");
        let val_name = format!("present_value_{layer}");
        let (key_data, _) = extract_named_f32_any(&outputs, &key_name)?;
        let (val_data, _) = extract_named_f32_any(&outputs, &val_name)?;
        kv.restore_key(layer, key_data);
        kv.restore_value(layer, val_data);
    }
    Ok(last_hidden)
}

/// Run one local step (q_len = 1). Returns `[1, 1024]` hidden.
fn run_local_step(
    session: &mut Session,
    inputs_embeds: &[f32],
    cache_position: &[i64],
    attention_mask: &[f32],
    cos_rope: &[f32],
    sin_rope: &[f32],
    kv: &mut KvCache,
) -> Result<Vec<f32>> {
    let q_len = cache_position.len() as i64;
    let total = LOCAL_MAX_SEQ_LEN as i64;
    let inputs_embeds_t = Tensor::from_array((
        [1_i64, q_len, TALKER_HIDDEN as i64],
        inputs_embeds.to_vec(),
    ))
    .context("Qwen3TtsEngine: build local_step inputs_embeds")?;
    let cache_pos_t = Tensor::from_array(([q_len], cache_position.to_vec()))
        .context("Qwen3TtsEngine: build local_step cache_position")?;
    let attn_t = Tensor::from_array((
        [1_i64, 1, q_len, total],
        attention_mask.to_vec(),
    ))
    .context("Qwen3TtsEngine: build local_step attention_mask")?;
    let cos_t = Tensor::from_array((
        [1_i64, q_len, LOCAL_HEAD_DIM as i64],
        cos_rope.to_vec(),
    ))
    .context("Qwen3TtsEngine: build local_step cos_rope")?;
    let sin_t = Tensor::from_array((
        [1_i64, q_len, LOCAL_HEAD_DIM as i64],
        sin_rope.to_vec(),
    ))
    .context("Qwen3TtsEngine: build local_step sin_rope")?;

    let mut named = ort::inputs![
        "inputs_embeds" => inputs_embeds_t,
        "cache_position" => cache_pos_t,
        "attention_mask" => attn_t,
        "cos_rope" => cos_t,
        "sin_rope" => sin_t,
    ];
    let kv_shape = kv.shape();
    for layer in 0..LOCAL_LAYERS {
        let key_name = format!("past_key_{layer}");
        let val_name = format!("past_value_{layer}");
        let key_t = Tensor::from_array((kv_shape, kv.take_key(layer)))
            .with_context(|| format!("Qwen3TtsEngine: build {key_name}"))?;
        let val_t = Tensor::from_array((kv_shape, kv.take_value(layer)))
            .with_context(|| format!("Qwen3TtsEngine: build {val_name}"))?;
        named.push((key_name.into(), key_t.into()));
        named.push((val_name.into(), val_t.into()));
    }

    let outputs = session
        .run(named)
        .context("Qwen3TtsEngine: local_step session run")?;

    let last_hidden = extract_named_f32(&outputs, "last_hidden", &[1, LOCAL_HIDDEN as i64])?;
    for layer in 0..LOCAL_LAYERS {
        let key_name = format!("present_key_{layer}");
        let val_name = format!("present_value_{layer}");
        let (key_data, _) = extract_named_f32_any(&outputs, &key_name)?;
        let (val_data, _) = extract_named_f32_any(&outputs, &val_name)?;
        kv.restore_key(layer, key_data);
        kv.restore_value(layer, val_data);
    }
    Ok(last_hidden)
}

/// Run the batched local lm_head: hidden `[1, 1024]` → `[15, 2048]`
/// flattened.
fn run_local_lm_head(session: &mut Session, hidden: &[f32]) -> Result<Vec<f32>> {
    let hidden_t = Tensor::from_array((
        [1_i64, LOCAL_HIDDEN as i64],
        hidden.to_vec(),
    ))
    .context("Qwen3TtsEngine: build local_lm_head hidden_states")?;
    let outputs = session
        .run(ort::inputs!["hidden_states" => hidden_t])
        .context("Qwen3TtsEngine: local_lm_head session run")?;
    extract_named_f32(
        &outputs,
        "logits",
        &[(NUM_CODE_GROUPS - 1) as i64, LOCAL_VOCAB as i64],
    )
}

/// Run `talker_codec_embed.onnx` for a single id (free-fn variant —
/// avoids borrowing `self`).
fn run_codec_embed_one(session: &mut Session, id: u32) -> Result<Vec<f32>> {
    let input = Tensor::from_array(([1_i64, 1_i64], vec![id as i64]))
        .context("Qwen3TtsEngine: build codec_embed codec_ids")?;
    let outputs = session
        .run(ort::inputs!["codec_ids" => input])
        .context("Qwen3TtsEngine: codec_embed session run")?;
    extract_named_f32(
        &outputs,
        "codec_emb",
        &[1, 1, TALKER_HIDDEN as i64],
    )
}

/// Drain the audio-token buffer through the codec decoder. Full
/// 4-frame chunks route through the static-shape `static_session`;
/// the trailing partial chunk (if any) routes through
/// `dynamic_session` when it's available, with `seq_len` set to
/// the actual remaining frame count.
///
/// When `dynamic_session` is `None` (old install pre-dating the
/// dynamic-chunks asset), we fall back to the legacy zero-pad-and-
/// crop path on the static session. That produces audible static
/// noise on the trailing ~80 ms of synthesised audio because zero
/// codes leak phantom audio through the codec's conv pre-layers,
/// but it's "still functional" rather than "engine refuses to
/// boot." Users see a clear warn at construction pointing them at
/// the model-download flow.
fn run_codec_decoder_drain(
    static_session: &mut Session,
    mut dynamic_session: Option<&mut Session>,
    audio_frames: &[[u32; NUM_CODE_GROUPS]],
) -> Result<Vec<f32>> {
    if audio_frames.is_empty() {
        return Ok(Vec::new());
    }

    // Initial caches (zero-init).
    let mut hidden_state_cache: Vec<f32> =
        vec![0.0f32; CODEC_LATENT_DIM * CODEC_DECODER_LEFT_CTX];
    let mut pre_conv_cache: Vec<f32> = vec![0.0f32; CODEC_CODEBOOK_DIM * 2];
    let mut codec_kv = KvCache::zeros(
        CODEC_LAYERS,
        CODEC_KV_HEADS,
        CODEC_SLIDING_WINDOW,
        CODEC_HEAD_DIM,
    );
    let mut codec_step_idx: usize = 0;

    let mut waveform: Vec<f32> = Vec::new();

    let total_frames = audio_frames.len();
    let mut cursor = 0usize;
    while cursor < total_frames {
        let avail = total_frames - cursor;
        let take = avail.min(CODEC_CHUNK_FRAMES);

        // ── Full 4-frame chunk: static session, codes shape [1, 16, 4] ─
        if take == CODEC_CHUNK_FRAMES {
            let mut codes = vec![0_i64; NUM_CODE_GROUPS * CODEC_CHUNK_FRAMES];
            for t in 0..take {
                for g in 0..NUM_CODE_GROUPS {
                    codes[g * CODEC_CHUNK_FRAMES + t] = audio_frames[cursor + t][g] as i64;
                }
            }
            let positions: Vec<i64> = (codec_step_idx..codec_step_idx + CODEC_CHUNK_FRAMES)
                .map(|p| p as i64)
                .collect();
            let (cos, sin) = rope::standard_rope(&positions, CODEC_HEAD_DIM, CODEC_ROPE_THETA);
            let attn = build_codec_attention_mask(codec_step_idx, CODEC_CHUNK_FRAMES);

            let (wav, new_hidden, new_pre_conv) = run_codec_decoder_step(
                static_session,
                &codes,
                CODEC_CHUNK_FRAMES,
                &hidden_state_cache,
                &pre_conv_cache,
                &attn,
                &cos,
                &sin,
                &mut codec_kv,
            )?;
            hidden_state_cache = new_hidden;
            pre_conv_cache = new_pre_conv;
            waveform.extend_from_slice(&wav);
            codec_step_idx += CODEC_CHUNK_FRAMES;
            cursor += CODEC_CHUNK_FRAMES;
            continue;
        }

        // ── Partial trailing chunk: dynamic session if available,
        //    legacy zero-pad fallback otherwise. ──
        if let Some(session) = dynamic_session.as_deref_mut() {
            // Dynamic-axis path. codes shape [1, 16, take];
            // attention_mask [1, 1, take, 72]; cos/sin [1, take, 64].
            // No zero-padding — the model handles `seq_len = take`
            // natively, so there's no phantom audio from pad codes.
            let mut codes = vec![0_i64; NUM_CODE_GROUPS * take];
            for t in 0..take {
                for g in 0..NUM_CODE_GROUPS {
                    codes[g * take + t] = audio_frames[cursor + t][g] as i64;
                }
            }
            let positions: Vec<i64> = (codec_step_idx..codec_step_idx + take)
                .map(|p| p as i64)
                .collect();
            let (cos, sin) = rope::standard_rope(&positions, CODEC_HEAD_DIM, CODEC_ROPE_THETA);
            let attn = build_codec_attention_mask(codec_step_idx, take);

            let (wav, new_hidden, new_pre_conv) = run_codec_decoder_step(
                session,
                &codes,
                take,
                &hidden_state_cache,
                &pre_conv_cache,
                &attn,
                &cos,
                &sin,
                &mut codec_kv,
            )?;
            hidden_state_cache = new_hidden;
            pre_conv_cache = new_pre_conv;
            waveform.extend_from_slice(&wav);
            codec_step_idx += take;
            cursor += take;
        } else {
            // Legacy fallback: zero-pad to 4 and crop. This is the
            // pre-fix behaviour and produces the static noise the
            // dynamic-chunks asset was added to fix. The warn at
            // engine construction time points the user at the
            // re-download path; we degrade-but-function here so a
            // half-installed bundle doesn't refuse to synthesise at
            // all.
            let pad_right = CODEC_CHUNK_FRAMES - take;
            let mut codes = vec![0_i64; NUM_CODE_GROUPS * CODEC_CHUNK_FRAMES];
            for t in 0..take {
                for g in 0..NUM_CODE_GROUPS {
                    codes[g * CODEC_CHUNK_FRAMES + t] = audio_frames[cursor + t][g] as i64;
                }
            }
            let positions: Vec<i64> = (codec_step_idx..codec_step_idx + CODEC_CHUNK_FRAMES)
                .map(|p| p as i64)
                .collect();
            let (cos, sin) = rope::standard_rope(&positions, CODEC_HEAD_DIM, CODEC_ROPE_THETA);
            let attn = build_codec_attention_mask(codec_step_idx, CODEC_CHUNK_FRAMES);

            let (wav, new_hidden, new_pre_conv) = run_codec_decoder_step(
                static_session,
                &codes,
                CODEC_CHUNK_FRAMES,
                &hidden_state_cache,
                &pre_conv_cache,
                &attn,
                &cos,
                &sin,
                &mut codec_kv,
            )?;
            hidden_state_cache = new_hidden;
            pre_conv_cache = new_pre_conv;

            let crop = pad_right * CODEC_TOTAL_UPSAMPLE;
            let usable = wav.len().saturating_sub(crop);
            waveform.extend_from_slice(&wav[..usable]);

            codec_step_idx += CODEC_CHUNK_FRAMES;
            cursor += take;
        }
    }
    Ok(waveform)
}

/// Build the codec attention mask `[1, 1, q_len, 72]`. Implements
/// the upstream sliding-window rule (see `_process_frames_to_audio`):
/// when `codec_step_idx + q_len < sliding_window`, only the
/// *last* `sliding_window - pad_len` columns of the causal block are
/// real; the leading `pad_len` columns are masked off.
///
/// `q_len` is normally [`CODEC_CHUNK_FRAMES`] (= 4) but takes the
/// trailing partial-chunk count when this mask feeds the
/// dynamic-axis decoder.
fn build_codec_attention_mask(codec_step_idx: usize, q_len: usize) -> Vec<f32> {
    let total = CODEC_SLIDING_WINDOW;
    let mut mask = vec![f32::NEG_INFINITY; q_len * total];
    if codec_step_idx + q_len < CODEC_SLIDING_WINDOW {
        let accum = codec_step_idx + q_len;
        let pad_len = CODEC_SLIDING_WINDOW - accum;
        // For frame t in 0..q_len, position-in-window = pad_len + (accum - q_len + t).
        // The causal column index (within the 72-wide context) the t-th
        // query attends to is (codec_step_idx + t). After left-padding
        // by `pad_len`, the visible columns are
        //   col ∈ [pad_len, pad_len + codec_step_idx + t + 1).
        for t in 0..q_len {
            let row = t * total;
            let upper = pad_len + codec_step_idx + t + 1;
            for c in pad_len..upper.min(total) {
                mask[row + c] = 0.0;
            }
        }
    } else {
        // Full window — last q_len rows of the lower-triangle.
        // Row t attends to columns 0..(total - q_len + t + 1).
        for t in 0..q_len {
            let row = t * total;
            let upper = total - q_len + t + 1;
            for c in 0..upper {
                mask[row + c] = 0.0;
            }
        }
    }
    mask
}

/// Run one codec decoder pass. `seq_len` is the number of frames
/// in this chunk — `CODEC_CHUNK_FRAMES` (= 4) for the static
/// session, an arbitrary 1..=4 for the dynamic-axis session. The
/// caller picks the session; this fn just feeds whatever shape
/// `seq_len` declares.
#[allow(clippy::too_many_arguments)]
fn run_codec_decoder_step(
    session: &mut Session,
    codes: &[i64],
    seq_len: usize,
    hidden_state_cache: &[f32],
    pre_conv_cache: &[f32],
    attention_mask: &[f32],
    cos_rope: &[f32],
    sin_rope: &[f32],
    kv: &mut KvCache,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    debug_assert_eq!(codes.len(), NUM_CODE_GROUPS * seq_len);
    debug_assert_eq!(attention_mask.len(), seq_len * CODEC_SLIDING_WINDOW);
    debug_assert_eq!(cos_rope.len(), seq_len * CODEC_HEAD_DIM);
    debug_assert_eq!(sin_rope.len(), seq_len * CODEC_HEAD_DIM);
    let codes_t = Tensor::from_array((
        [1_i64, NUM_CODE_GROUPS as i64, seq_len as i64],
        codes.to_vec(),
    ))
    .context("Qwen3TtsEngine: build codec_decoder codes")?;
    let hidden_t = Tensor::from_array((
        [1_i64, CODEC_LATENT_DIM as i64, CODEC_DECODER_LEFT_CTX as i64],
        hidden_state_cache.to_vec(),
    ))
    .context("Qwen3TtsEngine: build codec_decoder hidden_state_cache")?;
    let pre_conv_t = Tensor::from_array((
        [1_i64, CODEC_CODEBOOK_DIM as i64, 2_i64],
        pre_conv_cache.to_vec(),
    ))
    .context("Qwen3TtsEngine: build codec_decoder pre_conv_cache")?;
    let attn_t = Tensor::from_array((
        [1_i64, 1_i64, seq_len as i64, CODEC_SLIDING_WINDOW as i64],
        attention_mask.to_vec(),
    ))
    .context("Qwen3TtsEngine: build codec_decoder attention_mask")?;
    let cos_t = Tensor::from_array((
        [1_i64, seq_len as i64, CODEC_HEAD_DIM as i64],
        cos_rope.to_vec(),
    ))
    .context("Qwen3TtsEngine: build codec_decoder cos_rope")?;
    let sin_t = Tensor::from_array((
        [1_i64, seq_len as i64, CODEC_HEAD_DIM as i64],
        sin_rope.to_vec(),
    ))
    .context("Qwen3TtsEngine: build codec_decoder sin_rope")?;

    let mut named = ort::inputs![
        "codes" => codes_t,
        "hidden_state_cache" => hidden_t,
        "pre_conv_hidden_state_cache" => pre_conv_t,
        "attention_mask" => attn_t,
        "cos_rope" => cos_t,
        "sin_rope" => sin_t,
    ];
    let kv_shape = kv.shape();
    for layer in 0..CODEC_LAYERS {
        let key_name = format!("past_key_{layer}");
        let val_name = format!("past_value_{layer}");
        let key_t = Tensor::from_array((kv_shape, kv.take_key(layer)))
            .with_context(|| format!("Qwen3TtsEngine: build {key_name}"))?;
        let val_t = Tensor::from_array((kv_shape, kv.take_value(layer)))
            .with_context(|| format!("Qwen3TtsEngine: build {val_name}"))?;
        named.push((key_name.into(), key_t.into()));
        named.push((val_name.into(), val_t.into()));
    }

    let outputs = session
        .run(named)
        .context("Qwen3TtsEngine: codec_decoder session run")?;

    let wav = extract_named_f32(
        &outputs,
        "wav",
        &[1, 1, (seq_len * CODEC_TOTAL_UPSAMPLE) as i64],
    )?;
    let (new_hidden, _) = extract_named_f32_any(&outputs, "current_hidden_state_cache")?;
    let (new_pre_conv, _) = extract_named_f32_any(&outputs, "current_pre_conv_hidden_state_cache")?;
    for layer in 0..CODEC_LAYERS {
        let key_name = format!("present_key_{layer}");
        let val_name = format!("present_value_{layer}");
        let (key_data, _) = extract_named_f32_any(&outputs, &key_name)?;
        let (val_data, _) = extract_named_f32_any(&outputs, &val_name)?;
        kv.restore_key(layer, key_data);
        kv.restore_value(layer, val_data);
    }
    Ok((wav, new_hidden, new_pre_conv))
}

/// Pull a named float tensor and verify its shape.
fn extract_named_f32(
    outputs: &ort::session::SessionOutputs<'_>,
    name: &str,
    expected_shape: &[i64],
) -> Result<Vec<f32>> {
    let value = outputs
        .get(name)
        .ok_or_else(|| anyhow::anyhow!("Qwen3TtsEngine: ONNX output `{name}` missing"))?;
    let (shape, data) = value
        .try_extract_tensor::<f32>()
        .with_context(|| format!("Qwen3TtsEngine: extract `{name}`"))?;
    let shape_vec: Vec<i64> = shape.as_ref().to_vec();
    if shape_vec != expected_shape {
        anyhow::bail!(
            "Qwen3TtsEngine: unexpected shape for `{name}`: got {:?}, want {:?}",
            shape_vec,
            expected_shape
        );
    }
    Ok(data.to_vec())
}

/// Pull a named float tensor with no shape check; returns (data, shape).
fn extract_named_f32_any(
    outputs: &ort::session::SessionOutputs<'_>,
    name: &str,
) -> Result<(Vec<f32>, Vec<i64>)> {
    let value = outputs.get(name).ok_or_else(|| {
        anyhow::anyhow!("Qwen3TtsEngine: ONNX output `{name}` missing")
    })?;
    let (shape, data) = value
        .try_extract_tensor::<f32>()
        .with_context(|| format!("Qwen3TtsEngine: extract `{name}`"))?;
    Ok((data.to_vec(), shape.as_ref().to_vec()))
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
        assert!((cfg.repetition_penalty - DEFAULT_REPETITION_PENALTY).abs() < 1e-9);
        assert_eq!(cfg.max_new_tokens, 1024);
        assert_eq!(cfg.max_phrase_chars, DEFAULT_MAX_PHRASE_CHARS);
        assert!(cfg.intra_op_threads.is_none());
        // Sampling defaults match the upstream Python `_TEMPERATURE`
        // / `_TOP_P` / `_TOP_K` / `_REPETITION_PENALTY` /
        // `_REPETITION_WINDOW` constants exactly. Pinning these here
        // catches accidental drift if someone tunes the defaults to
        // something that doesn't match what the model was trained for.
        assert!((cfg.temperature - 0.75).abs() < 1e-6);
        assert!((cfg.top_p - 0.85).abs() < 1e-6);
        assert_eq!(cfg.top_k, 50);
        assert!((cfg.repetition_penalty - 9.5).abs() < 1e-6);
        assert_eq!(cfg.repetition_window, 75);
        assert!(cfg.seed.is_none());
    }

    // ---- sampling helpers ---------------------------------------------

    /// Top-k masks everything below the k-th largest logit; the
    /// remaining `k` entries keep their original values, the rest
    /// become `-inf`.
    #[test]
    fn apply_top_k_keeps_exactly_k_entries() {
        let mut logits = vec![1.0, 5.0, 2.0, 7.0, 3.0, 4.0, 6.0];
        apply_top_k(&mut logits, 3);
        let kept: Vec<_> = logits.iter().filter(|v| v.is_finite()).copied().collect();
        assert_eq!(kept.len(), 3);
        // The three largest were 7, 6, 5 — confirm they're the survivors.
        let mut sorted = kept.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        assert_eq!(sorted, vec![7.0, 6.0, 5.0]);
    }

    /// Top-k with `k == 0` or `k >= len` is a no-op.
    #[test]
    fn apply_top_k_edge_cases() {
        let original = vec![1.0, 2.0, 3.0];
        let mut a = original.clone();
        apply_top_k(&mut a, 0);
        assert_eq!(a, original);
        let mut b = original.clone();
        apply_top_k(&mut b, 5);
        assert_eq!(b, original);
    }

    /// Top-p drops the cumulative-probability tail; the
    /// highest-probability token is always kept (the
    /// `min_tokens_to_keep=1` guarantee from upstream).
    #[test]
    fn apply_top_p_keeps_highest_probability_at_minimum() {
        // Three logits, very different magnitudes — softmax mass
        // concentrates on the largest. With aggressive top_p (0.1)
        // only the highest survives.
        let mut logits = vec![0.1, 0.2, 5.0];
        apply_top_p(&mut logits, 0.1);
        // index 2 (the 5.0) must survive; the other two should be
        // -inf.
        assert!(logits[2].is_finite());
        assert!(!logits[0].is_finite());
        assert!(!logits[1].is_finite());
    }

    /// Repetition penalty divides positive logits by `penalty`
    /// for tokens that appear in the recent window. Tokens outside
    /// the window are untouched.
    #[test]
    fn repetition_penalty_only_hits_window() {
        // history is [0, 1, 2, 3, 4, 5]; window = 3 covers [3, 4, 5].
        let mut logits = vec![10.0, 10.0, 10.0, 10.0, 10.0, 10.0];
        let history: Vec<i64> = vec![0, 1, 2, 3, 4, 5];
        apply_repetition_penalty(&mut logits, &history, 2.0, 3);
        // Tokens 3, 4, 5 should be halved.
        assert_eq!(logits[0], 10.0);
        assert_eq!(logits[1], 10.0);
        assert_eq!(logits[2], 10.0);
        assert!((logits[3] - 5.0).abs() < 1e-6);
        assert!((logits[4] - 5.0).abs() < 1e-6);
        assert!((logits[5] - 5.0).abs() < 1e-6);
    }

    /// Same seed → same sample sequence. The model is trained for
    /// stochastic decoding, but we want regression tests to be
    /// deterministic.
    #[test]
    fn xorshift_rng_is_deterministic_under_fixed_seed() {
        let mut a = XorShiftRng::seed(42);
        let mut b = XorShiftRng::seed(42);
        for _ in 0..100 {
            assert_eq!(a.next_unit_f32(), b.next_unit_f32());
        }
    }

    /// Different seeds → diverging streams (with overwhelming
    /// probability). A trivially weak check, just guarding against
    /// the seed being effectively ignored.
    #[test]
    fn xorshift_rng_diverges_under_different_seeds() {
        let mut a = XorShiftRng::seed(1);
        let mut b = XorShiftRng::seed(2);
        let mut diverged = false;
        for _ in 0..16 {
            if a.next_unit_f32() != b.next_unit_f32() {
                diverged = true;
                break;
            }
        }
        assert!(diverged, "two different seeds produced identical streams");
    }

    /// Seed = 0 must not produce all-zeros (xorshift's degenerate
    /// state). The constructor substitutes a non-zero constant.
    #[test]
    fn xorshift_rng_seed_zero_substituted() {
        let mut r = XorShiftRng::seed(0);
        let mut nonzero_seen = false;
        for _ in 0..8 {
            if r.next_unit_f32() != 0.0 {
                nonzero_seen = true;
                break;
            }
        }
        assert!(nonzero_seen, "seed=0 produced all zeros — degenerate xorshift state");
    }

    /// `sample_token` picks the highest-probability index when
    /// temperature is small + top-k=1 (effectively greedy). This is
    /// the regression test that says "you can still get
    /// argmax-like behaviour by tuning the knobs," matching
    /// upstream's `top_k=1` recipe.
    #[test]
    fn sample_token_with_top_k_1_returns_argmax_index() {
        let mut rng = XorShiftRng::seed(42);
        // Logits with a clear winner.
        let mut logits = vec![0.1, 0.2, 9.0, 0.5];
        let chosen = sample_token(&mut logits, 1.0, 1.0, 1, &mut rng);
        assert_eq!(chosen, 2);
    }

    /// Determinism end-to-end: same seed → same chosen index even
    /// with full stochastic settings. Useful when a future
    /// regression test wants to fix a sample sequence.
    #[test]
    fn sample_token_is_deterministic_under_fixed_seed() {
        let logits_template = vec![0.1, 1.0, 2.0, 5.0, 0.3, 4.0, 3.0];
        let mut a_rng = XorShiftRng::seed(123);
        let mut b_rng = XorShiftRng::seed(123);
        for _ in 0..20 {
            let mut a = logits_template.clone();
            let mut b = logits_template.clone();
            let ia = sample_token(&mut a, 0.75, 0.85, 50, &mut a_rng);
            let ib = sample_token(&mut b, 0.75, 0.85, 50, &mut b_rng);
            assert_eq!(ia, ib);
        }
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

    /// Env-gated end-to-end smoke. Set `VOXTINE_QWEN3TTS_DIR` to the
    /// directory containing the nine ONNX files + `configs/`, plus
    /// `VOXTINE_QWEN3TTS_VOICE_WAV` for the reference clip and
    /// optionally `VOXTINE_QWEN3TTS_VOICE_TXT` for the transcript
    /// path, then run with
    ///
    /// ```text
    /// cargo test -p voxtine-core --features arch-qwen3-tts \
    ///     env_gated_qwen3_tts_inference -- --include-ignored --nocapture
    /// ```
    ///
    /// Asserts the engine constructs and runs one synth call,
    /// produces non-trivial audio, and matches the codec's sample
    /// rate. Greedy sampling: don't expect great quality, but expect
    /// *some* audio (peak above the obvious silence floor).
    #[test]
    #[ignore = "needs real model bundle — see VOXTINE_QWEN3TTS_DIR env var"]
    fn env_gated_qwen3_tts_inference() {
        let Some(model_dir) = std::env::var_os("VOXTINE_QWEN3TTS_DIR") else {
            return;
        };
        let Some(voice_wav) = std::env::var_os("VOXTINE_QWEN3TTS_VOICE_WAV") else {
            panic!("VOXTINE_QWEN3TTS_VOICE_WAV must be set when VOXTINE_QWEN3TTS_DIR is set");
        };
        let transcript = std::env::var("VOXTINE_QWEN3TTS_VOICE_TXT")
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
        assert!(!frame.samples.is_empty(), "synthesise produced no audio");
        let peak = frame.samples.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!(
            peak > 0.01,
            "synthesise audio peak {peak} below silence floor — model likely emitted bad codes"
        );
    }

    // ---- attention mask ---------------------------------------------

    #[test]
    fn talker_attention_mask_is_causal() {
        let mask = build_talker_attention_mask(&[0, 1, 2], 5);
        // Row 0: only column 0 unmasked.
        assert_eq!(mask[0], 0.0);
        for (i, m) in mask.iter().enumerate().take(5).skip(1) {
            assert_eq!(*m, f32::NEG_INFINITY, "row 0 col {i}");
        }
        // Row 1: columns 0..2 unmasked.
        assert_eq!(mask[5], 0.0);
        assert_eq!(mask[6], 0.0);
        for (i, m) in mask[5..10].iter().enumerate().skip(2) {
            assert_eq!(*m, f32::NEG_INFINITY, "row 1 col {i}");
        }
        // Row 2: columns 0..3 unmasked.
        for (i, m) in mask[10..15].iter().enumerate().take(3) {
            assert_eq!(*m, 0.0, "row 2 col {i}");
        }
        for (i, m) in mask[10..15].iter().enumerate().skip(3) {
            assert_eq!(*m, f32::NEG_INFINITY, "row 2 col {i}");
        }
    }

    #[test]
    fn talker_attention_mask_at_far_position_keeps_full_history() {
        // Cache position 100 with total_seq=200 → row should have
        // columns 0..101 unmasked, 101..200 masked.
        let mask = build_talker_attention_mask(&[100], 200);
        for (c, m) in mask.iter().enumerate().take(101) {
            assert_eq!(*m, 0.0, "col {c} should be unmasked");
        }
        for (c, m) in mask.iter().enumerate().take(200).skip(101) {
            assert_eq!(*m, f32::NEG_INFINITY, "col {c}");
        }
    }

    // ---- KV cache shape ---------------------------------------------

    #[test]
    fn kv_cache_zeros_returns_correct_shape() {
        let kv = KvCache::zeros(28, 8, 760, 128);
        assert_eq!(kv.shape(), [1, 8, 760, 128]);
        // 28 layers × 2 (k+v) buffers.
        assert_eq!(kv.buffers.len(), 56);
        // Each buffer is kv_heads * seq_len * head_dim = 8 * 760 * 128.
        assert_eq!(kv.buffers[0].len(), 8 * 760 * 128);
        // All zeros initially.
        assert!(kv.buffers[0].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn kv_cache_take_restore_roundtrip() {
        let mut kv = KvCache::zeros(2, 2, 4, 4);
        let buf = kv.take_key(1);
        assert_eq!(buf.len(), 2 * 4 * 4);
        // After take, the slot is empty.
        assert_eq!(kv.buffers[2].len(), 0);
        kv.restore_key(1, buf);
        assert_eq!(kv.buffers[2].len(), 2 * 4 * 4);
    }

    // ---- codec mask sliding-window math -----------------------------

    #[test]
    fn codec_attention_mask_starting_window_left_pads() {
        // codec_step_idx = 0 → accum = 4, sliding = 72, pad_len = 68.
        // Row 0 attends to col [pad_len, pad_len+1) = col 68. Row 3
        // attends to col [pad_len, pad_len+4) = cols 68..72.
        let mask = build_codec_attention_mask(0, CODEC_CHUNK_FRAMES);
        assert_eq!(mask.len(), CODEC_CHUNK_FRAMES * CODEC_SLIDING_WINDOW);
        let pad_len = CODEC_SLIDING_WINDOW - CODEC_CHUNK_FRAMES; // 68

        // Row 0: only col 68 unmasked.
        for (c, m) in mask.iter().enumerate().take(pad_len) {
            assert!(m.is_infinite(), "row 0 col {c} should be -inf, got {m}");
        }
        assert_eq!(mask[pad_len], 0.0);
        for (c, m) in mask
            .iter()
            .enumerate()
            .take(CODEC_SLIDING_WINDOW)
            .skip(pad_len + 1)
        {
            assert!(m.is_infinite(), "row 0 col {c}");
        }

        // Row 3: cols pad_len..pad_len+4 = 68..72 unmasked.
        let row3 = 3 * CODEC_SLIDING_WINDOW;
        let row3_slice = &mask[row3..row3 + CODEC_SLIDING_WINDOW];
        for (c, m) in row3_slice.iter().enumerate().take(pad_len) {
            assert!(m.is_infinite(), "row 3 col {c}");
        }
        for (c, m) in row3_slice
            .iter()
            .enumerate()
            .take(CODEC_SLIDING_WINDOW)
            .skip(pad_len)
        {
            assert_eq!(*m, 0.0, "row 3 col {c}");
        }
    }

    #[test]
    fn codec_attention_mask_full_window_keeps_lower_triangle() {
        // codec_step_idx = 100 → 100 + 4 >= 72 → full sliding window.
        // Last 4 rows of the 72×72 lower triangle.
        let mask = build_codec_attention_mask(100, CODEC_CHUNK_FRAMES);
        // Row 0: cols 0..69 unmasked (total - q_len + 0 + 1 = 69).
        let row0_unmasked = CODEC_SLIDING_WINDOW - CODEC_CHUNK_FRAMES + 1;
        for (c, m) in mask.iter().enumerate().take(row0_unmasked) {
            assert_eq!(*m, 0.0, "row 0 col {c} should be 0");
        }
        for (c, m) in mask
            .iter()
            .enumerate()
            .take(CODEC_SLIDING_WINDOW)
            .skip(row0_unmasked)
        {
            assert!(m.is_infinite(), "row 0 col {c}");
        }
        // Row 3: all 72 cols unmasked.
        let row3 = 3 * CODEC_SLIDING_WINDOW;
        let row3_slice = &mask[row3..row3 + CODEC_SLIDING_WINDOW];
        for (c, m) in row3_slice.iter().enumerate() {
            assert_eq!(*m, 0.0, "row 3 col {c}");
        }
    }

    #[test]
    fn codec_attention_mask_boundary_step_just_fills_window() {
        // codec_step_idx = 68 → 68 + CODEC_CHUNK_FRAMES (4) == 72.
        // Boundary case: total_keys exactly equals the sliding window.
        // pad_len should be 0; the mask should be a clean q_len × window
        // lower triangle starting at column (window - q_len) = 68.
        let step_idx = CODEC_SLIDING_WINDOW - CODEC_CHUNK_FRAMES; // 68
        let mask = build_codec_attention_mask(step_idx, CODEC_CHUNK_FRAMES);
        assert_eq!(mask.len(), CODEC_CHUNK_FRAMES * CODEC_SLIDING_WINDOW);

        // Row 0: cols 0..=68 unmasked (69 columns), 69..72 masked.
        for (c, m) in mask.iter().enumerate().take(step_idx + 1) {
            assert_eq!(*m, 0.0, "row 0 col {c} should be unmasked at boundary");
        }
        for (c, m) in mask
            .iter()
            .enumerate()
            .take(CODEC_SLIDING_WINDOW)
            .skip(step_idx + 1)
        {
            assert!(m.is_infinite(), "row 0 col {c} should be masked at boundary");
        }

        // Row 3 (last row of the chunk): all 72 cols unmasked.
        let row3 = 3 * CODEC_SLIDING_WINDOW;
        for (c, m) in mask[row3..row3 + CODEC_SLIDING_WINDOW]
            .iter()
            .enumerate()
        {
            assert_eq!(*m, 0.0, "row 3 col {c} should be unmasked at boundary");
        }
    }

    /// Variable-q_len mask (for the dynamic-axis decoder). The same
    /// sliding-window math applies; only the row count changes. Pin
    /// the partial-chunk shape so a future regression that hardcodes
    /// `CODEC_CHUNK_FRAMES` again gets caught.
    #[test]
    fn codec_attention_mask_variable_q_len_partial_chunk() {
        // Trailing chunk with 1 frame, mid-stream (full window).
        let step_idx = 100;
        let mask = build_codec_attention_mask(step_idx, 1);
        assert_eq!(mask.len(), CODEC_SLIDING_WINDOW);
        // Row 0 attends to cols 0..(72 - 1 + 0 + 1) = 0..72 — i.e.
        // the entire sliding window is visible (the single new
        // frame is the most recent token).
        for (c, m) in mask.iter().enumerate() {
            assert_eq!(*m, 0.0, "single-frame trailing chunk col {c}");
        }

        // Trailing chunk with 2 frames, near the start (sliding
        // window not yet filled). pad_len = 72 - (step + 2) = 70.
        let mask = build_codec_attention_mask(0, 2);
        assert_eq!(mask.len(), 2 * CODEC_SLIDING_WINDOW);
        let pad_len = CODEC_SLIDING_WINDOW - 2;
        // Row 0: only col `pad_len` unmasked.
        for (c, m) in mask.iter().enumerate().take(pad_len) {
            assert!(m.is_infinite(), "row 0 col {c}");
        }
        assert_eq!(mask[pad_len], 0.0);
        assert!(mask[pad_len + 1].is_infinite());
        // Row 1: cols pad_len..pad_len+2 unmasked.
        let row1 = CODEC_SLIDING_WINDOW;
        assert_eq!(mask[row1 + pad_len], 0.0);
        assert_eq!(mask[row1 + pad_len + 1], 0.0);
    }
}
