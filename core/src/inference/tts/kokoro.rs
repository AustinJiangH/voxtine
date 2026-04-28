//! Kokoro-on-ONNX TTS backend.
//!
//! Gated behind the `tts-kokoro` Cargo feature. Uses `ort` (already in
//! the tree for Silero VAD + ONNX Whisper + Piper) + `misaki-rs`
//! (pure-Rust grapheme-to-phoneme; we deliberately disable its optional
//! `espeak` feature so we don't re-introduce the native-C dep the rest
//! of the crate goes out of its way to avoid).
//!
//! # Why Kokoro
//!
//! The existing [`super::tts_piper`] backend only supports Piper voices
//! whose `phoneme_type == "text"` — a single obscure Ukrainian voice at
//! the time of writing. Feeding that voice English produces
//! unrecognisable audio (every ASCII letter is outside its Cyrillic
//! `phoneme_id_map` and silently dropped, per upstream Piper
//! convention). `Kokoro-82M` is a VITS-family ONNX voice with native
//! English support that tokenises via **phoneme IDs** (178-entry vocab
//! drawn from a roughly-IPA alphabet), so we need a G2P front-end but
//! not an external phonemiser.
//!
//! # Model format
//!
//! Three artefacts per voice pack:
//!
//! * `model.onnx` (any quantisation — `model_q8f16.onnx` ships at ~86 MB
//!   and runs in comfortably under 2× realtime on a laptop CPU).
//! * `voices/<name>.bin` — raw packed `f32`, shape `(510, 256)`. One
//!   style vector per *input-token-count* bucket; `voice[n]` is the
//!   256-dim style conditioning to use when the token sequence is
//!   length `n+1` (framed with pad 0 on each end). Despite the HF repo
//!   flagging these as "safe pickle" files, they are literally
//!   `f32.tobytes()` output — no pickle header.
//! * `config.json` (optional, embedded in this module) — the 178-entry
//!   phoneme-to-ID map. We keep a static copy rather than parsing it at
//!   load time because the vocab is part of the model contract, not a
//!   per-voice setting, and shipping it inline lets the backend work
//!   against the onnx + .bin alone.
//!
//! # ONNX I/O
//!
//! Inputs (exactly three — names must match the HF export):
//!
//! * `input_ids` — int64, shape `(1, L)`. Phoneme token IDs, framed
//!   with pad `0` at both ends.
//! * `style` — float32, shape `(1, 256)`. Selected from the voice
//!   `.bin` by input-length bucket.
//! * `speed` — float32, shape `(1,)`. `1.0` = upstream default.
//!
//! Output: a single f32 tensor of shape `(1, samples)` at **24 000 Hz**.

#![cfg(feature = "tts-kokoro")]

use crate::inference::tts::TtsProvider;
use crate::media::AudioFrame;
use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Kokoro-82M v1.0 output sample rate — fixed by the model.
const KOKORO_SAMPLE_RATE: u32 = 24_000;

/// Style-vector file layout. These are part of the Kokoro v1.0 contract
/// and will change (for instance the token-bucket count) only across
/// major model revisions.
const STYLE_BUCKETS: usize = 510;
const STYLE_DIM: usize = 256;

/// Maximum input sequence we submit to the ONNX session, after
/// framing. `input_ids` is declared as `(1, ≤512)` upstream; we stay a
/// touch under that to leave head-room for the two pad tokens and for
/// any single-character overflow between the G2P chunker and the
/// tokeniser.
const MAX_INPUT_TOKENS: usize = 510;

/// User-facing configuration for the Kokoro backend.
#[derive(Debug, Clone)]
pub struct KokoroConfig {
    /// Path to the `model*.onnx` file. Either the file itself, or a
    /// directory containing exactly one `*.onnx` (the loader figures
    /// out which).
    pub model_path: PathBuf,
    /// Directory containing `voices/*.bin` (or the voices directory
    /// itself). If `model_path` is a directory, defaults to
    /// `<model_dir>/voices`.
    pub voices_dir: Option<PathBuf>,
    /// Which voice to use. Matches a file `voices/<voice>.bin`. If
    /// `None`, picks `af_heart` (the HF-default US female voice) when
    /// available, otherwise the first `.bin` alphabetically.
    pub voice: Option<String>,
    /// Playback speed. `1.0` = native rate; `>1.0` = faster.
    pub speed: f32,
    /// British English (`true`) vs American English (`false`).
    pub british_english: bool,
    /// Force-split intra-clause inputs longer than this (chars) at
    /// the nearest word boundary. The only architectural lever for
    /// reducing first-audio latency on Kokoro: the model is non-
    /// autoregressive (StyleTTS2 + iSTFTNet), so the ONNX graph
    /// runs to completion before any frame yields — shorter inputs
    /// = faster first frame. Tuning notes:
    ///   * 60 is the lower cliff: prosody starts to break across
    ///     cuts (Kokoro generates pitch contour from the whole
    ///     input).
    ///   * 80 is the conservative default — typical conversational
    ///     clauses post-Phase-F's clause flush are well under 80,
    ///     so this only force-splits long unpunctuated phrases.
    ///   * 120 was the legacy default; left it as the floor that
    ///     "doesn't really help" for callers porting old configs.
    pub max_phrase_chars: usize,
    /// Cap ORT's intra-op thread pool for this session. `None` =
    /// library default. Wired by the runtime layer's
    /// `ResourceAllocator` so Kokoro and llama.cpp don't both ask
    /// for `num_physical_cores` and thrash the cache.
    /// See [[2026-04-27 Hardware Resource Orchestration]].
    pub intra_op_threads: Option<usize>,
    /// Phase V dynamic shift. When `Some(N)`, build a SECOND ORT
    /// session sized to N intra-op threads alongside the main one.
    /// `KokoroTts` picks between the two at dispatch time based on
    /// `runtime_state.llm_busy()` — the main session when the LLM
    /// is idle (full thread count, fastest), the quiet session
    /// when the LLM is generating (low thread count, doesn't fight
    /// llama.cpp for cache).
    ///
    /// `None` = single-session mode (Phase II behaviour). Memory
    /// cost when set: ~2× Kokoro model footprint (~80 MB for the
    /// int8 model). Boot cost: ~2× warmup time.
    pub intra_op_threads_quiet: Option<usize>,
    /// Live runtime state the dispatch path reads to pick the
    /// session. `None` = fast-only (always main session).
    pub runtime_state: Option<std::sync::Arc<crate::runtime::RuntimeState>>,
}

/// Default for `KokoroConfig::max_phrase_chars`. Mirrored in
/// `TtsSettings::default` so settings-driven and direct-API setups
/// land on the same number.
pub const DEFAULT_MAX_PHRASE_CHARS: usize = 80;

impl Default for KokoroConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            voices_dir: None,
            voice: None,
            speed: 1.0,
            british_english: false,
            max_phrase_chars: DEFAULT_MAX_PHRASE_CHARS,
            intra_op_threads: None,
            intra_op_threads_quiet: None,
            runtime_state: None,
        }
    }
}

/// Phoneme→ID map for Kokoro v1.0. Built from HuggingFace
/// `hexgrad/Kokoro-82M/config.json`'s `vocab` entry. Held as a static
/// so the backend can be re-instantiated cheaply. Any phoneme not in
/// this map (e.g. misaki's IPA stress marker mid-word on an unusual
/// grapheme) is silently dropped — matching what the upstream JS
/// tokeniser does.
fn phoneme_vocab() -> &'static HashMap<&'static str, i64> {
    static VOCAB: OnceLock<HashMap<&'static str, i64>> = OnceLock::new();
    VOCAB.get_or_init(|| {
        // Extracted from onnx-community/Kokoro-82M-v1.0-ONNX config.json.
        // Keep this in the order that file uses; values are the
        // token ids the model's embedding table expects.
        let pairs: &[(&str, i64)] = &[
            (";", 1),
            (":", 2),
            (",", 3),
            (".", 4),
            ("!", 5),
            ("?", 6),
            ("—", 9),
            ("…", 10),
            ("\"", 11),
            ("(", 12),
            (")", 13),
            ("\u{201C}", 14),
            ("\u{201D}", 15),
            (" ", 16),
            ("\u{0303}", 17),
            ("ʣ", 18),
            ("ʥ", 19),
            ("ʦ", 20),
            ("ʨ", 21),
            ("ᵝ", 22),
            ("ꭧ", 23),
            ("A", 24),
            ("I", 25),
            ("O", 31),
            ("Q", 33),
            ("S", 35),
            ("T", 36),
            ("W", 39),
            ("Y", 41),
            ("ᵊ", 42),
            ("a", 43),
            ("b", 44),
            ("c", 45),
            ("d", 46),
            ("e", 47),
            ("f", 48),
            ("h", 50),
            ("i", 51),
            ("j", 52),
            ("k", 53),
            ("l", 54),
            ("m", 55),
            ("n", 56),
            ("o", 57),
            ("p", 58),
            ("q", 59),
            ("r", 60),
            ("s", 61),
            ("t", 62),
            ("u", 63),
            ("v", 64),
            ("w", 65),
            ("x", 66),
            ("y", 67),
            ("z", 68),
            ("ɑ", 69),
            ("ɐ", 70),
            ("ɒ", 71),
            ("æ", 72),
            ("β", 75),
            ("ɔ", 76),
            ("ɕ", 77),
            ("ç", 78),
            ("ɖ", 80),
            ("ð", 81),
            ("ʤ", 82),
            ("ə", 83),
            ("ɚ", 85),
            ("ɛ", 86),
            ("ɜ", 87),
            ("ɟ", 90),
            ("ɡ", 92),
            ("ɥ", 99),
            ("ɨ", 101),
            ("ɪ", 102),
            ("ʝ", 103),
            ("ɯ", 110),
            ("ɰ", 111),
            ("ŋ", 112),
            ("ɳ", 113),
            ("ɲ", 114),
            ("ɴ", 115),
            ("ø", 116),
            ("ɸ", 118),
            ("θ", 119),
            ("œ", 120),
            ("ɹ", 123),
            ("ɾ", 125),
            ("ɻ", 126),
            ("ʁ", 128),
            ("ɽ", 129),
            ("ʂ", 130),
            ("ʃ", 131),
            ("ʈ", 132),
            ("ʧ", 133),
            ("ʊ", 135),
            ("ʋ", 136),
            ("ʌ", 138),
            ("ɣ", 139),
            ("ɤ", 140),
            ("χ", 142),
            ("ʎ", 143),
            ("ʒ", 147),
            ("ʔ", 148),
            ("ˈ", 156),
            ("ˌ", 157),
            ("ː", 158),
            ("ʰ", 162),
            ("ʲ", 164),
            ("↓", 169),
            ("→", 171),
            ("↗", 172),
            ("↘", 173),
            ("ᵻ", 177),
        ];
        pairs.iter().copied().collect()
    })
}

/// Voice style-tensor. Owns the `(510, 256)` f32 buffer.
struct VoiceStyle {
    data: Vec<f32>,
}

impl VoiceStyle {
    fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("read voice file {path:?}"))?;
        let expected_bytes = STYLE_BUCKETS * STYLE_DIM * std::mem::size_of::<f32>();
        if bytes.len() != expected_bytes {
            anyhow::bail!(
                "KokoroTts: voice file {:?} has {} bytes, expected {} ({}x{} f32)",
                path,
                bytes.len(),
                expected_bytes,
                STYLE_BUCKETS,
                STYLE_DIM
            );
        }
        // Raw packed f32 little-endian. Kokoro voices are written from
        // numpy's `.tobytes()` so the layout is row-major
        // (bucket, dim) — no header to skip.
        let mut data = Vec::with_capacity(STYLE_BUCKETS * STYLE_DIM);
        for chunk in bytes.chunks_exact(4) {
            let arr: [u8; 4] = [chunk[0], chunk[1], chunk[2], chunk[3]];
            data.push(f32::from_le_bytes(arr));
        }
        Ok(Self { data })
    }

    /// Style vector for a framed token sequence of length `len`. The
    /// upstream convention selects `voice[min(len - 1, STYLE_BUCKETS - 1)]`,
    /// so a length-1 input (just the leading pad) picks bucket 0.
    fn vector_for_len(&self, len: usize) -> &[f32] {
        let bucket = len.saturating_sub(1).min(STYLE_BUCKETS - 1);
        let start = bucket * STYLE_DIM;
        &self.data[start..start + STYLE_DIM]
    }
}

pub struct KokoroTts {
    /// Fast session — used when the LLM is idle. Sized to
    /// `config.intra_op_threads` (or ORT default).
    session: Session,
    /// Quiet session — used when `runtime_state.llm_busy()` is true.
    /// Built only when `config.intra_op_threads_quiet` is `Some`.
    /// Phase V dynamic shift; see [[2026-04-27 Hardware Resource
    /// Orchestration]].
    quiet_session: Option<Session>,
    style: VoiceStyle,
    config: KokoroConfig,
    g2p: misaki_rs::G2P,
}

impl KokoroTts {
    pub fn new(config: KokoroConfig) -> Result<Self> {
        let onnx_path = resolve_onnx_path(&config.model_path)?;
        let voices_root = resolve_voices_dir(&onnx_path, config.voices_dir.as_deref())?;
        let voice_path = pick_voice_path(&voices_root, config.voice.as_deref())?;

        log::info!(
            "KokoroTts: loading onnx={:?} voice={:?}",
            onnx_path,
            voice_path
        );

        // Helper closure: build one session with the given thread
        // cap. Reused below for the optional quiet session.
        let build_session = |intra: Option<usize>, label: &str| -> Result<Session> {
            let mut sb =
                crate::inference::ort_ep::apply_execution_providers(Session::builder()?)?;
            if let Some(n) = intra {
                sb = sb.with_intra_threads(n.max(1)).map_err(|e| {
                    anyhow::anyhow!("failed to set kokoro {label} intra_op_num_threads={n}: {e}")
                })?;
                log::info!(
                    "KokoroTts: {label} session intra_op_num_threads={}",
                    n.max(1)
                );
            } else {
                log::info!("KokoroTts: {label} session intra_op_num_threads=<library default>");
            }
            sb.commit_from_file(&onnx_path)
                .with_context(|| format!("failed to load Kokoro ONNX {onnx_path:?}"))
        };

        let session = build_session(config.intra_op_threads, "fast")?;
        let quiet_session = match config.intra_op_threads_quiet {
            Some(n) if Some(n) != config.intra_op_threads => {
                // Only build the quiet session if it'd differ from
                // the fast one. Saves the model-load cost when
                // someone configures both to the same value.
                Some(build_session(Some(n), "quiet")?)
            }
            _ => None,
        };

        let input_names: Vec<_> = session.inputs().iter().map(|i| i.name().to_string()).collect();
        for want in ["input_ids", "style", "speed"] {
            if !input_names.iter().any(|n| n == want) {
                anyhow::bail!(
                    "KokoroTts: ONNX model at {:?} is missing expected input `{}` (have {:?})",
                    onnx_path,
                    want,
                    input_names
                );
            }
        }

        let style = VoiceStyle::load(&voice_path)?;
        let lang = if config.british_english {
            misaki_rs::Language::EnglishGB
        } else {
            misaki_rs::Language::EnglishUS
        };
        let g2p = misaki_rs::G2P::new(lang);

        let mut engine = Self {
            session,
            quiet_session,
            style,
            config,
            g2p,
        };

        // Pre-warm the ORT session with a synthetic synthesis. First
        // calls pay the BFCArena allocation cost (~3–5 s on CPU for
        // the int8 quantised Kokoro; later calls reuse the arena).
        // Paying it at engine construction hides the cost from the
        // conversational loop, where a 3 s wait between LLM finish
        // and audio start is the single biggest latency contributor
        // the user hears. The warmup's output is discarded.
        let warmup_started = std::time::Instant::now();
        match engine.run_once("The quick brown fox jumps over the lazy dog.") {
            Ok(_) => {
                tracing::info!(
                    ms = warmup_started.elapsed().as_millis() as u64,
                    "tts-kokoro: warmup complete"
                );
            }
            Err(e) => {
                // Warmup failure isn't fatal — the engine loaded OK,
                // we just couldn't synth. Real synth calls will hit
                // the same error if there's a problem.
                tracing::warn!(
                    error = %e,
                    "tts-kokoro: warmup synth failed (engine still usable, first real call will re-try)"
                );
            }
        }

        Ok(engine)
    }

    /// Phonemise `text` via misaki-rs, then map to Kokoro token IDs.
    /// Unknown phonemes (e.g. a misaki emit outside the 178-vocab)
    /// are skipped rather than aborting — this matches the reference
    /// JS tokeniser's behaviour on oddball inputs. A misaki error
    /// here (typically the OOV fallback failing) is reported as "no
    /// tokens" so synth falls through to an empty frame rather than
    /// poisoning the whole pipeline.
    fn text_to_token_ids(&self, text: &str) -> Vec<i64> {
        let phonemes = match self.g2p.g2p(text) {
            Ok((p, _tokens)) => p,
            Err(e) => {
                tracing::warn!(error = %e, preview = preview(text).as_str(), "tts-kokoro: misaki g2p failed");
                return Vec::new();
            }
        };
        let vocab = phoneme_vocab();
        let mut ids: Vec<i64> = Vec::with_capacity(phonemes.len());
        // Framing: leading + trailing 0. The `input_ids` ends up as
        // [0, ids..., 0] which matches the Python reference.
        ids.push(0);
        // Walk grapheme-by-grapheme (multi-byte characters like `ˈ`,
        // `ʧ`, `ə` are single entries in the vocab).
        for ch in phonemes.chars() {
            let mut buf = [0u8; 4];
            let key = ch.encode_utf8(&mut buf);
            if let Some(&id) = vocab.get(key as &str) {
                ids.push(id);
                if ids.len() >= MAX_INPUT_TOKENS {
                    // Stop rather than truncate-and-lose-the-trailer;
                    // we still attach the end-pad below.
                    break;
                }
            }
        }
        ids.push(0);
        ids
    }

    fn run_once(&mut self, text: &str) -> Result<AudioFrame> {
        let started_at = std::time::Instant::now();
        let ids = self.text_to_token_ids(text);
        // Length 2 means just the framing pads — nothing to say.
        if ids.len() <= 2 {
            tracing::debug!(
                preview = preview(text).as_str(),
                "tts-kokoro: no phonemes resolved, returning empty frame"
            );
            return Ok(AudioFrame::new_mono(Vec::new(), KOKORO_SAMPLE_RATE));
        }

        let token_n = ids.len();
        let l = ids.len() as i64;
        let input_ids = Tensor::from_array(([1_i64, l], ids.clone()))
            .context("build Kokoro input_ids tensor")?;

        let style_vec = self.style.vector_for_len(token_n).to_vec();
        // Kokoro quantised exports declare `style` as rank 2 (1, 256);
        // the docs on HF claim `(1, 1, 256)` but the checked-in ONNX
        // disagrees. Match the checked-in contract.
        let style_tensor = Tensor::from_array(([1_i64, STYLE_DIM as i64], style_vec))
            .context("build Kokoro style tensor")?;

        let speed = Tensor::from_array(([1_i64], vec![self.config.speed]))
            .context("build Kokoro speed tensor")?;

        // Phase V: pick the fast or quiet session based on whether
        // the LLM is currently burning cycles. When `runtime_state`
        // is wired and reports `llm_busy`, we use the small-thread
        // session so Kokoro doesn't fight llama.cpp for L2/L3 cache.
        // When the LLM is idle (the dominant case for a typical
        // turn), we use the fast session at full thread count.
        let session = match (
            self.config.runtime_state.as_ref(),
            self.quiet_session.as_mut(),
        ) {
            (Some(state), Some(quiet)) if state.llm_busy() => {
                log::debug!("KokoroTts: using quiet session (llm_busy=true)");
                quiet
            }
            _ => &mut self.session,
        };
        let outputs = session
            .run(ort::inputs![
                "input_ids" => input_ids,
                "style" => style_tensor,
                "speed" => speed,
            ])
            .context("Kokoro session run")?;

        // Upstream names the sole output `waveform`; older ONNX exports
        // sometimes drop that and leave it as index 0. Match either.
        let out_value = outputs
            .iter()
            .next()
            .map(|(_, v)| v)
            .context("Kokoro session produced no outputs")?;
        let (shape, data) = out_value
            .try_extract_tensor::<f32>()
            .context("extract Kokoro output tensor")?;
        let shape_vec: Vec<i64> = shape.as_ref().to_vec();
        if shape_vec.is_empty()
            || shape_vec[..shape_vec.len() - 1].iter().any(|&d| d != 1)
        {
            anyhow::bail!(
                "unexpected Kokoro output shape {:?} (want leading dims all 1)",
                shape_vec
            );
        }
        let samples = data.to_vec();
        let sample_n = samples.len();
        let audio_ms = (sample_n as f64 * 1000.0 / KOKORO_SAMPLE_RATE as f64) as u64;
        tracing::debug!(
            preview = preview(text).as_str(),
            tokens = token_n,
            samples = sample_n,
            audio_ms = audio_ms,
            ms = started_at.elapsed().as_millis() as u64,
            "tts-kokoro: synthesized"
        );
        Ok(AudioFrame::new_mono(samples, KOKORO_SAMPLE_RATE))
    }
}

impl TtsProvider for KokoroTts {
    fn sample_rate(&self) -> u32 {
        KOKORO_SAMPLE_RATE
    }

    fn synthesize(&mut self, text: &str) -> Result<AudioFrame> {
        self.run_once(text)
    }

    fn synthesize_stream(
        &mut self,
        text: &str,
        emit: &mut dyn FnMut(AudioFrame) -> bool,
    ) -> Result<()> {
        // Mirror PiperTts: split on sentence terminators so multi-
        // sentence replies emit their first audio chunk sooner.
        let chunks = split_sentences(text, self.config.max_phrase_chars);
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

    fn capabilities(&self) -> crate::inference::tts::TtsCapabilities {
        // Kokoro int8 ONNX on CPU runs at roughly 0.3–0.5× realtime
        // depending on the device — slower than realtime, so the
        // filler-orchestrator should fire faster for it. Streams
        // multiple frames per sentence (split internally on
        // terminators). Mid-synth abort works because the
        // synthesize_stream loop checks `emit()`'s return.
        crate::inference::tts::TtsCapabilities {
            native_sample_rate: KOKORO_SAMPLE_RATE,
            native_channels: 1,
            streaming: true,
            realtime_factor: 0.4,
            supports_mid_synth_abort: true,
        }
    }
}

fn preview(text: &str) -> String {
    let mut s: String = text.chars().take(40).collect();
    if text.chars().count() > 40 {
        s.push('…');
    }
    s
}

/// Phrase-level split so long LLM replies start audio after the first
/// natural pause instead of blocking on a whole-sentence forward
/// pass. Splits on `.!?;:,` + CJK equivalents, and force-splits any
/// chunk over `max_chars` at a space. See tts_piper.rs for the same
/// shape (both backends share this dependency-free helper).
///
/// `max_chars` is the headline knob for intra-clause streaming.
/// Kokoro is non-autoregressive (StyleTTS2 + iSTFTNet) — the ONNX
/// graph is one synchronous forward pass, so the only way to make
/// first-audio land sooner is to feed the model shorter inputs. See
/// `KokoroConfig::max_phrase_chars` for tuning notes.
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

fn resolve_onnx_path(path: &Path) -> Result<PathBuf> {
    if !path.exists() {
        anyhow::bail!("KokoroTts: model path {:?} does not exist", path);
    }
    if path.is_dir() {
        let mut onnx: Option<PathBuf> = None;
        for entry in std::fs::read_dir(path)
            .with_context(|| format!("read_dir {path:?}"))?
            .flatten()
        {
            let p = entry.path();
            if p.extension().map(|e| e == "onnx").unwrap_or(false) {
                if onnx.is_some() {
                    anyhow::bail!(
                        "KokoroTts: directory {:?} contains multiple .onnx files; point \
                         model_path at a specific one",
                        path
                    );
                }
                onnx = Some(p);
            }
        }
        return onnx.ok_or_else(|| {
            anyhow::anyhow!("KokoroTts: no .onnx file found in directory {:?}", path)
        });
    }
    if path.extension().map(|e| e == "onnx").unwrap_or(false) {
        return Ok(path.to_path_buf());
    }
    anyhow::bail!(
        "KokoroTts: {:?} is neither a .onnx file nor a directory containing one",
        path
    )
}

fn resolve_voices_dir(onnx_path: &Path, override_dir: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = override_dir {
        if !dir.is_dir() {
            anyhow::bail!(
                "KokoroTts: voices_dir override {:?} is not a directory",
                dir
            );
        }
        return Ok(dir.to_path_buf());
    }
    // Prefer `<onnx_parent>/voices`, fall back to `<onnx_parent>` so a
    // flat directory layout (all files in one place) works too.
    let parent = onnx_path.parent().unwrap_or_else(|| Path::new("."));
    let nested = parent.join("voices");
    if nested.is_dir() {
        return Ok(nested);
    }
    if parent.is_dir() {
        return Ok(parent.to_path_buf());
    }
    anyhow::bail!(
        "KokoroTts: could not locate a voices directory near {:?}",
        onnx_path
    );
}

fn pick_voice_path(dir: &Path, name: Option<&str>) -> Result<PathBuf> {
    if let Some(n) = name {
        let p = dir.join(format!("{n}.bin"));
        if p.is_file() {
            return Ok(p);
        }
        anyhow::bail!(
            "KokoroTts: voice {:?} not found at {:?}",
            n,
            p
        );
    }
    let default = dir.join("af_heart.bin");
    if default.is_file() {
        return Ok(default);
    }
    // Fall back to the alphabetically-first `.bin` in the dir.
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("read_dir {dir:?}"))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().map(|e| e == "bin").unwrap_or(false))
        .collect();
    files.sort();
    if let Some(p) = files.into_iter().next() {
        return Ok(p);
    }
    anyhow::bail!("KokoroTts: no `.bin` voice files in {:?}", dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_sensible() {
        let c = KokoroConfig::default();
        assert!((c.speed - 1.0).abs() < 1e-9);
        assert!(!c.british_english);
        assert!(c.voice.is_none());
        assert_eq!(c.model_path, PathBuf::new());
    }

    #[test]
    fn phoneme_vocab_covers_misaki_english_inventory() {
        // Misaki's 49-phoneme English inventory. If this ever drifts
        // (e.g. a new misaki release introduces a phoneme we don't map),
        // Kokoro will silently drop that phoneme at synth time — we'd
        // rather fail here so the regression is obvious.
        let misaki_en = [
            "ˈ", "ˌ", // stress
            "b", "d", "f", "h", "j", "k", "l", "m", "n", "p", "s", "t", "v", "w", "z",
            "ɡ", "ŋ", "ɹ", "ʃ", "ʒ", "ð", "θ", "ʤ", "ʧ", // consonants
            "ə", "i", "u", "ɑ", "ɔ", "ɛ", "ɜ", "ɪ", "ʊ", "ʌ", // vowels
            "A", "I", "W", "Y", // diphthongs
            "ᵊ", // custom
            "æ", "O", "ᵻ", "ɾ", // American-only
            "a", "Q", "ɒ", "ː", // British-only
        ];
        let vocab = phoneme_vocab();
        for p in misaki_en {
            assert!(
                vocab.contains_key(p),
                "Kokoro vocab is missing misaki phoneme {p:?}"
            );
        }
    }

    #[test]
    fn style_vector_bucket_selection() {
        let data = vec![0.5f32; STYLE_BUCKETS * STYLE_DIM];
        let style = VoiceStyle { data };
        // len=1 (just BOS) -> bucket 0
        let v0 = style.vector_for_len(1);
        assert_eq!(v0.len(), STYLE_DIM);
        // len past the end -> clamped to last bucket
        let v_clamp = style.vector_for_len(STYLE_BUCKETS + 50);
        assert_eq!(v_clamp.len(), STYLE_DIM);
    }

    /// Use the shipped default for tests that don't care about the
    /// threshold value, so the test bodies stay readable.
    const T: usize = DEFAULT_MAX_PHRASE_CHARS;

    #[test]
    fn split_sentences_behaves_like_piper() {
        // Mirror the Piper backend's contract so both feel the same
        // from the orchestrator's perspective.
        let out = split_sentences("Hi. How are you? Fine!", T);
        assert_eq!(out, vec!["Hi.", "How are you?", "Fine!"]);
        assert!(split_sentences("   ", T).is_empty());
        let single = split_sentences("no terminator", T);
        assert_eq!(single, vec!["no terminator"]);
    }

    #[test]
    fn split_sentences_force_splits_long_unpunctuated_phrase() {
        // A 200+ char clause with no internal punctuation MUST split
        // into ≥3 sub-chunks at the default threshold. Validates the
        // Phase H intra-clause streaming behaviour.
        let long = "let me think about that question for just a moment please before i give you the answer because i want to make sure i get the right answer for you on the very first try without any mistakes";
        assert!(
            long.chars().count() >= 150,
            "test setup: input too short ({} chars)",
            long.chars().count(),
        );
        let chunks = split_sentences(long, T);
        assert!(
            chunks.len() >= 3,
            "long unpunctuated phrase should force-split into ≥3 sub-chunks; got {} chunks: {chunks:?}",
            chunks.len(),
        );
        for chunk in &chunks {
            assert!(
                chunk.chars().count() <= T,
                "every sub-chunk must respect max_chars={T}; got {chunk:?}"
            );
        }
    }

    #[test]
    fn split_sentences_does_not_split_short_unpunctuated_phrase() {
        // The negative case: input shorter than the threshold passes
        // through as one chunk. Catches the regression where a future
        // change adds an unconditional split that breaks short input.
        let short = "this is a short phrase under the threshold";
        assert!(short.chars().count() < T, "test setup: input too long");
        let chunks = split_sentences(short, T);
        assert_eq!(
            chunks,
            vec![short],
            "input below threshold should pass through unmodified",
        );
    }

    #[test]
    fn split_sentences_threshold_is_honored_per_call() {
        // Threshold is a parameter, not a constant. Confirm the same
        // input produces different splits for different thresholds.
        let input = "abcdefghij ".repeat(10).trim().to_string();
        let chunks_60 = split_sentences(&input, 60);
        let chunks_120 = split_sentences(&input, 120);
        assert!(
            chunks_60.len() > chunks_120.len(),
            "tighter threshold should produce more chunks; 60 → {}, 120 → {}",
            chunks_60.len(),
            chunks_120.len(),
        );
    }

    #[test]
    fn split_sentences_splits_on_clause_commas() {
        let out = split_sentences(
            "It can be emotional and intellectual, with the ability to evoke feelings.",
            T,
        );
        assert_eq!(
            out,
            vec![
                "It can be emotional and intellectual,",
                "with the ability to evoke feelings."
            ]
        );
    }

    #[test]
    fn resolve_onnx_path_rejects_missing() {
        let bogus = std::env::temp_dir().join("voixtin-kokoro-nope.onnx");
        let _ = std::fs::remove_file(&bogus);
        let err = resolve_onnx_path(&bogus).unwrap_err();
        assert!(format!("{err}").contains("does not exist"));
    }

    #[test]
    fn new_rejects_missing_model() {
        let cfg = KokoroConfig {
            model_path: PathBuf::from("definitely/does/not/exist.onnx"),
            ..KokoroConfig::default()
        };
        // `unwrap_err()` requires `Debug` on the Ok variant, but
        // `KokoroTts` doesn't implement it — matching the old Piper
        // test helper rather than forcing a Debug bound on a type
        // that wraps a non-Debug `ort::Session`.
        let err = match KokoroTts::new(cfg) {
            Ok(_) => panic!("expected an error for a missing model path"),
            Err(e) => e,
        };
        let msg = format!("{err}");
        assert!(msg.contains("does not exist"), "got: {msg}");
    }

    /// Env-gated inference smoke. Mirrors the Piper backend's
    /// equivalent. If `VOIXTIN_KOKORO_MODEL` points at the Kokoro ONNX
    /// (file or directory), synthesise a short English sentence and
    /// assert the resulting audio has non-trivial amplitude. This is
    /// the regression guard for "does the voice still sound like
    /// English when fed English text."
    #[test]
    fn env_gated_inference_smoke() {
        let Some(model) = std::env::var_os("VOIXTIN_KOKORO_MODEL") else {
            return;
        };
        let voices_dir = std::env::var_os("VOIXTIN_KOKORO_VOICES").map(PathBuf::from);
        let cfg = KokoroConfig {
            model_path: PathBuf::from(model),
            voices_dir,
            ..KokoroConfig::default()
        };
        let mut engine = KokoroTts::new(cfg).expect("KokoroTts constructs with a real voice");
        assert_eq!(engine.sample_rate(), KOKORO_SAMPLE_RATE);
        let frame = engine
            .synthesize("Hello, how are you today?")
            .expect("synthesize returns audio");
        assert_eq!(frame.sample_rate, KOKORO_SAMPLE_RATE);
        assert!(!frame.samples.is_empty(), "expected non-empty audio");
        let peak = frame
            .samples
            .iter()
            .fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(
            peak > 0.05,
            "expected peak > 0.05 (real speech); got {peak:.4}"
        );
    }
}
