//! Piper-on-ONNX TTS backend.
//!
//! Gated behind the `tts-piper` Cargo feature. Uses the same `ort`
//! crate already pulled in for Silero VAD + ONNX Whisper, so no new
//! C++ toolchain requirements.
//!
//! # Model format
//!
//! A Piper voice ships as two sibling files:
//!
//! * `voice.onnx` — the VITS ONNX model.
//! * `voice.onnx.json` — metadata describing the audio sample rate,
//!   the phoneme→id map, the phoneme type (`"espeak"` or `"text"`),
//!   and the default inference scales.
//!
//! Pass either path (or the containing directory if it holds a single
//! voice) as `model_path`; the loader finds the JSON sibling
//! automatically.
//!
//! # Phonemization strategy
//!
//! Piper ONNX models consume phoneme IDs, not raw text. Two phoneme
//! types exist upstream:
//!
//! * `phoneme_type == "text"` — the "phonemes" are raw Unicode
//!   characters of the input string, optionally framed with BOS/EOS
//!   markers; `phoneme_id_map` maps each character to one or more
//!   IDs. This backend **fully supports `"text"` voices** — no
//!   external phonemizer required.
//! * `phoneme_type == "espeak"` — the input must first be converted
//!   to IPA phonemes via espeak-ng. espeak-ng is a native C library
//!   that is genuinely painful to build on Windows/MSVC and we
//!   deliberately don't pull it in for a first backend. Loading an
//!   `"espeak"` voice is rejected with a clear error at construction
//!   time. A future follow-up can add a pure-Rust G2P or gate espeak
//!   support behind another feature.
//!
//! Many Piper voices ship with `phoneme_type == "text"` (notably
//! multilingual "Hexgrad" voices and several community exports) and
//! work here out of the box. Common English voices — `en_US-amy-low`,
//! `en_US-lessac-medium` — are espeak voices and therefore require
//! the follow-up.
//!
//! # ONNX I/O
//!
//! Inputs (names must match upstream Piper exactly):
//!
//! * `input` — int64, shape `(1, L)`. Phoneme IDs.
//! * `input_lengths` — int64, shape `(1,)`. Value = `L`.
//! * `scales` — float32, shape `(3,)`. Values
//!   `[noise_scale, length_scale, noise_w]` in that order.
//! * `sid` — int64, shape `(1,)`. Only present on multi-speaker
//!   models; omitted for single-speaker voices.
//!
//! Output: a single f32 tensor of shape `(1, 1, samples)` or
//! `(1, samples)`. We accept both.
//!
//! # Streaming
//!
//! Piper doesn't stream natively — each ONNX run emits the full
//! utterance in one shot. For `synthesize_stream` we split long
//! input on sentence-terminating punctuation and emit one frame per
//! chunk. That doesn't reduce synthesis time but does cut
//! time-to-first-audio for multi-sentence inputs.

#![cfg(feature = "tts-piper")]

use crate::inference::tts::TtsProvider;
use crate::media::AudioFrame;
use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// User-facing configuration for a Piper voice. Defaults match
/// upstream Piper (`length_scale=1.0`, `noise_scale=0.667`,
/// `noise_w=0.8`).
#[derive(Debug, Clone)]
pub struct PiperConfig {
    /// Path to the `.onnx` file, its containing directory, or its
    /// `.onnx.json` sibling — the loader figures it out.
    pub model_path: PathBuf,
    /// Speaker id for multi-speaker models. `None` for single-speaker
    /// voices (which is most of them).
    pub speaker_id: Option<i64>,
    /// Speaking rate. `1.0` = baseline; `>1.0` = slower, `<1.0` =
    /// faster. Upstream default.
    pub length_scale: f32,
    /// Per-step noise. Controls timbre variability. Upstream default
    /// is `0.667`.
    pub noise_scale: f32,
    /// Duration-prediction noise. Controls prosodic variability.
    /// Upstream default is `0.8`.
    pub noise_w: f32,
}

impl Default for PiperConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            speaker_id: None,
            length_scale: 1.0,
            noise_scale: 0.667,
            noise_w: 0.8,
        }
    }
}

/// Subset of the `*.onnx.json` voice config we actually read. Upstream
/// ships many more fields (espeak voice name, language metadata,
/// dataset info, …); we only need the bits that drive inference.
struct VoiceConfig {
    sample_rate: u32,
    /// Raw phoneme-string (1 char each for text voices) -> sequence of
    /// int64 ids. Some maps emit multiple ids per phoneme (e.g. a
    /// "phoneme + separator" pair).
    phoneme_id_map: HashMap<String, Vec<i64>>,
    /// "text" or "espeak". We reject "espeak" at load time.
    phoneme_type: String,
    /// Whether the map contains BOS/PAD ids we should frame the
    /// phoneme sequence with. Standard Piper voices map these under
    /// the keys `"^"` (BOS), `"$"` (EOS), and `"_"` (PAD). We don't
    /// require all three to be present.
    bos_ids: Vec<i64>,
    eos_ids: Vec<i64>,
    pad_ids: Vec<i64>,
}

pub struct PiperTts {
    session: Session,
    sample_rate: u32,
    voice: VoiceConfig,
    config: PiperConfig,
    /// Whether the loaded ONNX graph actually exposes a `sid` input.
    /// Driven by the model inputs — the JSON's `num_speakers` is a
    /// hint, the session is ground truth.
    has_sid_input: bool,
}

impl PiperTts {
    /// Build the engine. Resolves the `.onnx` file + JSON sibling from
    /// `config.model_path` (file, directory, or the JSON itself), loads
    /// both, and opens an `ort::Session`. Returns a descriptive error
    /// on the unsupported `phoneme_type == "espeak"` branch so the
    /// caller sees exactly what's wrong.
    pub fn new(config: PiperConfig) -> Result<Self> {
        let (onnx_path, json_path) = resolve_voice_paths(&config.model_path)?;
        log::info!(
            "PiperTts: loading onnx={:?} config={:?}",
            onnx_path,
            json_path
        );

        let voice = load_voice_config(&json_path)
            .with_context(|| format!("load Piper voice config {json_path:?}"))?;

        if voice.phoneme_type != "text" {
            anyhow::bail!(
                "PiperTts: voice at {:?} uses phoneme_type={:?}; only \"text\" is supported by \
                 this backend today. espeak-phonemized voices require an external G2P (tracked \
                 as a follow-up; we deliberately don't link espeak-ng on MSVC).",
                json_path,
                voice.phoneme_type
            );
        }

        let session = crate::inference::ort_ep::apply_execution_providers(Session::builder()?)?
            .commit_from_file(&onnx_path)
            .with_context(|| format!("failed to load Piper ONNX {onnx_path:?}"))?;

        let has_sid_input = session.inputs().iter().any(|o| o.name() == "sid");
        if config.speaker_id.is_some() && !has_sid_input {
            log::warn!(
                "PiperTts: speaker_id set but model has no `sid` input; ignoring speaker selection"
            );
        }

        Ok(Self {
            session,
            sample_rate: voice.sample_rate,
            voice,
            config,
            has_sid_input,
        })
    }

    /// Map an input string to a flat sequence of phoneme IDs, framed
    /// with BOS/EOS and with PAD inserted between each phoneme as
    /// upstream Piper does. Unknown characters are silently skipped
    /// (matching upstream behaviour — Piper doesn't fail on missing
    /// IDs, it just drops them).
    fn text_to_phoneme_ids(&self, text: &str) -> Vec<i64> {
        let map = &self.voice.phoneme_id_map;
        let mut ids: Vec<i64> = Vec::with_capacity(text.chars().count() * 2 + 2);
        ids.extend_from_slice(&self.voice.bos_ids);

        let pad = &self.voice.pad_ids;
        let mut first = true;
        for ch in text.chars() {
            // `phoneme_id_map` keys are one-character strings in
            // "text" voices. We allocate a temp String per char for
            // lookup; the vector grows with the input length so this
            // isn't on a hot path.
            let mut buf = [0u8; 4];
            let key = ch.encode_utf8(&mut buf);
            if let Some(vs) = map.get(key as &str) {
                if !first && !pad.is_empty() {
                    ids.extend_from_slice(pad);
                }
                ids.extend_from_slice(vs);
                first = false;
            }
        }

        ids.extend_from_slice(&self.voice.eos_ids);
        ids
    }

    fn run_once(&mut self, text: &str) -> Result<AudioFrame> {
        let started_at = std::time::Instant::now();
        let phoneme_ids = self.text_to_phoneme_ids(text);
        if phoneme_ids.is_empty() {
            tracing::debug!(
                preview = preview(text).as_str(),
                "tts-piper: no phonemes resolved, returning empty frame"
            );
            // Nothing to synthesise — return an empty frame rather
            // than submitting a zero-length input to the model, which
            // some Piper exports refuse.
            return Ok(AudioFrame::new_mono(Vec::new(), self.sample_rate));
        }

        let phoneme_n = phoneme_ids.len();
        let len = phoneme_ids.len() as i64;
        let input_tensor = Tensor::from_array(([1_i64, len], phoneme_ids))
            .context("build Piper input tensor")?;
        let input_lengths =
            Tensor::from_array(([1_i64], vec![len])).context("build Piper input_lengths tensor")?;
        // Scales: [noise_scale, length_scale, noise_w] — upstream order.
        let scales_data = vec![
            self.config.noise_scale,
            self.config.length_scale,
            self.config.noise_w,
        ];
        let scales = Tensor::from_array(([3_i64], scales_data))
            .context("build Piper scales tensor")?;

        let mut inputs = ort::inputs![
            "input" => input_tensor,
            "input_lengths" => input_lengths,
            "scales" => scales,
        ];

        if self.has_sid_input {
            let sid_val = self.config.speaker_id.unwrap_or(0);
            let sid_tensor =
                Tensor::from_array(([1_i64], vec![sid_val])).context("build Piper sid tensor")?;
            inputs.push(("sid".into(), sid_tensor.into()));
        }

        let outputs = self.session.run(inputs).context("Piper session run")?;
        // Piper exports typically call the output `output`; accept
        // index 0 as a fallback for older exports.
        let out_value = outputs.get("output").unwrap_or(&outputs[0]);
        let (shape, data) = out_value
            .try_extract_tensor::<f32>()
            .context("extract Piper output tensor")?;
        let shape_vec: Vec<i64> = shape.as_ref().to_vec();
        // Accept any shape whose leading dims are all 1 and whose last
        // dim is the sample count. Different Piper voice exports use
        // different rank conventions: (1, N) for old, (1, 1, N) for
        // most of the newer VITS exports, (1, 1, 1, N) for some that
        // ONNX-wrap the generator's 4-D spectrogram output. All of
        // them flatten to the same contiguous mono PCM in row-major
        // order, which is what we want.
        if shape_vec.is_empty() || shape_vec[..shape_vec.len() - 1].iter().any(|&d| d != 1) {
            anyhow::bail!(
                "unexpected Piper output shape {:?} (want leading dims all 1)",
                shape_vec
            );
        }

        let samples = data.to_vec();
        let sample_n = samples.len();
        let audio_ms = (sample_n as f64 * 1000.0 / self.sample_rate as f64) as u64;
        tracing::debug!(
            preview = preview(text).as_str(),
            phonemes = phoneme_n,
            samples = sample_n,
            audio_ms = audio_ms,
            ms = started_at.elapsed().as_millis() as u64,
            "tts-piper: synthesized"
        );
        Ok(AudioFrame::new_mono(samples, self.sample_rate))
    }
}

/// Truncate to ~40 chars for log output — TTS input sentences can be
/// long; we only want to identify which one in the log.
fn preview(text: &str) -> String {
    let mut s: String = text.chars().take(40).collect();
    if text.chars().count() > 40 {
        s.push('…');
    }
    s
}

impl TtsProvider for PiperTts {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn synthesize(&mut self, text: &str) -> Result<AudioFrame> {
        self.run_once(text)
    }

    fn synthesize_stream(
        &mut self,
        text: &str,
        emit: &mut dyn FnMut(AudioFrame) -> bool,
    ) -> Result<()> {
        // Split on sentence-terminating punctuation so multi-sentence
        // inputs emit their first audio chunk sooner. Single-sentence
        // inputs fall through to one `run_once` call, matching the
        // default trait impl.
        let chunks = split_sentences(text);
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
        // Piper on CPU runs near or above realtime for typical short
        // sentences (1.5–3× RTF). Streams multiple frames per
        // sentence (split internally + per-phoneme-batch). Mid-synth
        // abort honored via the per-chunk emit() check.
        crate::inference::tts::TtsCapabilities {
            native_sample_rate: self.sample_rate,
            native_channels: 1,
            streaming: true,
            realtime_factor: 2.0,
            supports_mid_synth_abort: true,
        }
    }
}

/// Split `text` on sentence- AND phrase-level punctuation so a long
/// LLM reply surfaces audio after the first comma instead of waiting
/// for the whole sentence to synthesise. Each chunk gets its own
/// model forward pass and hits the playback sink as soon as it's
/// ready, cutting time-to-first-audio dramatically on long utterances.
///
/// Split characters:
/// * `.` `!` `?` — sentence terminators
/// * `;` `:` — strong clause boundaries
/// * `,` — weak phrase boundary
/// * `。 ！ ？ ； ， 、` — CJK equivalents
///
/// Chunks longer than `MAX_CHUNK_CHARS` with no natural break inside
/// them are force-split at the nearest space boundary, so a long
/// run-on phrase ("…and then and then and then…") still produces
/// intermediate audio rather than blocking on one giant forward pass.
fn split_sentences(text: &str) -> Vec<&str> {
    const MAX_CHUNK_CHARS: usize = 120;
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

    // Force-split any chunk that's still too long (no natural
    // punctuation for a while). Try to split at a space to keep the
    // boundary clean; if there's no space either, hard-cut.
    let mut result: Vec<&str> = Vec::with_capacity(out.len());
    for chunk in out {
        let mut remaining = chunk;
        while remaining.chars().count() > MAX_CHUNK_CHARS {
            let byte_cap = remaining
                .char_indices()
                .nth(MAX_CHUNK_CHARS)
                .map_or(remaining.len(), |(i, _)| i);
            let slice = &remaining[..byte_cap];
            // Prefer splitting at a space within the first cap chars.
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

/// Resolve `(onnx_path, json_path)` from a single user-supplied path
/// that can be either the `.onnx` file, the `.onnx.json` file, or a
/// directory containing exactly one `.onnx` file.
fn resolve_voice_paths(path: &Path) -> Result<(PathBuf, PathBuf)> {
    if !path.exists() {
        anyhow::bail!("PiperTts: model path {:?} does not exist", path);
    }
    if path.is_dir() {
        // Pick the first (and hopefully only) `.onnx` file in the dir.
        let mut onnx: Option<PathBuf> = None;
        for entry in std::fs::read_dir(path)
            .with_context(|| format!("read_dir {path:?}"))?
            .flatten()
        {
            let p = entry.path();
            if p.extension().map(|e| e == "onnx").unwrap_or(false) {
                if onnx.is_some() {
                    anyhow::bail!(
                        "PiperTts: directory {:?} contains multiple .onnx files; point \
                         model_path at a specific one",
                        path
                    );
                }
                onnx = Some(p);
            }
        }
        let onnx = onnx.ok_or_else(|| {
            anyhow::anyhow!("PiperTts: no .onnx file found in directory {:?}", path)
        })?;
        let json = json_sibling(&onnx)?;
        return Ok((onnx, json));
    }
    let s = path.to_string_lossy();
    if s.ends_with(".onnx.json") {
        let onnx = PathBuf::from(s.trim_end_matches(".json"));
        if !onnx.exists() {
            anyhow::bail!(
                "PiperTts: config {:?} has no sibling .onnx at {:?}",
                path,
                onnx
            );
        }
        return Ok((onnx, path.to_path_buf()));
    }
    if s.ends_with(".onnx") {
        let json = json_sibling(path)?;
        return Ok((path.to_path_buf(), json));
    }
    anyhow::bail!(
        "PiperTts: {:?} is neither a .onnx, a .onnx.json, nor a directory",
        path
    )
}

fn json_sibling(onnx: &Path) -> Result<PathBuf> {
    let s = onnx.to_string_lossy();
    let j = PathBuf::from(format!("{s}.json"));
    if !j.exists() {
        anyhow::bail!(
            "PiperTts: {:?} has no sibling {:?} (required for voice metadata)",
            onnx,
            j
        );
    }
    Ok(j)
}

fn load_voice_config(path: &Path) -> Result<VoiceConfig> {
    let bytes = std::fs::read(path).with_context(|| format!("read {path:?}"))?;
    let v: serde_json::Value =
        serde_json::from_slice(&bytes).with_context(|| format!("parse JSON {path:?}"))?;

    let audio = v.get("audio").ok_or_else(|| {
        anyhow::anyhow!("voice config {path:?} missing `audio` object")
    })?;
    let sample_rate = audio
        .get("sample_rate")
        .and_then(|x| x.as_u64())
        .ok_or_else(|| anyhow::anyhow!("voice config {path:?} missing audio.sample_rate"))?
        as u32;

    // phoneme_type can live under either `phoneme_type` (newer voices)
    // or occasionally be omitted on very old text-only exports. We
    // default to "text" when absent, which is the least-surprising
    // behaviour for the stripped community exports that do so.
    let phoneme_type = v
        .get("phoneme_type")
        .and_then(|x| x.as_str())
        .unwrap_or("text")
        .to_string();

    let id_map_val = v.get("phoneme_id_map").ok_or_else(|| {
        anyhow::anyhow!("voice config {path:?} missing `phoneme_id_map`")
    })?;
    let id_map_obj = id_map_val.as_object().ok_or_else(|| {
        anyhow::anyhow!("voice config {path:?}: phoneme_id_map is not an object")
    })?;

    let mut phoneme_id_map: HashMap<String, Vec<i64>> = HashMap::with_capacity(id_map_obj.len());
    for (k, arr) in id_map_obj.iter() {
        let ids: Vec<i64> = arr
            .as_array()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "voice config {path:?}: phoneme_id_map[{k:?}] is not an array"
                )
            })?
            .iter()
            .map(|n| {
                n.as_i64().ok_or_else(|| {
                    anyhow::anyhow!(
                        "voice config {path:?}: phoneme_id_map[{k:?}] contains non-integer entry"
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        phoneme_id_map.insert(k.clone(), ids);
    }

    let bos_ids = phoneme_id_map.get("^").cloned().unwrap_or_default();
    let eos_ids = phoneme_id_map.get("$").cloned().unwrap_or_default();
    let pad_ids = phoneme_id_map.get("_").cloned().unwrap_or_default();

    Ok(VoiceConfig {
        sample_rate,
        phoneme_id_map,
        phoneme_type,
        bos_ids,
        eos_ids,
        pad_ids,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_has_upstream_scales() {
        let c = PiperConfig::default();
        assert!((c.length_scale - 1.0).abs() < 1e-9);
        assert!((c.noise_scale - 0.667).abs() < 1e-9);
        assert!((c.noise_w - 0.8).abs() < 1e-9);
        assert_eq!(c.speaker_id, None);
        assert_eq!(c.model_path, PathBuf::new());
    }

    fn make_voice_config() -> VoiceConfig {
        let mut map: HashMap<String, Vec<i64>> = HashMap::new();
        map.insert("^".into(), vec![1]);
        map.insert("$".into(), vec![2]);
        map.insert("_".into(), vec![0]);
        map.insert("h".into(), vec![10]);
        map.insert("i".into(), vec![11]);
        VoiceConfig {
            sample_rate: 22_050,
            phoneme_id_map: map,
            phoneme_type: "text".into(),
            bos_ids: vec![1],
            eos_ids: vec![2],
            pad_ids: vec![0],
        }
    }

    // Mirror `PiperTts::text_to_phoneme_ids` so we can test the
    // phoneme mapping logic without instantiating an ort::Session.
    fn map_text(voice: &VoiceConfig, text: &str) -> Vec<i64> {
        let mut ids: Vec<i64> = Vec::new();
        ids.extend_from_slice(&voice.bos_ids);
        let mut first = true;
        for ch in text.chars() {
            let mut buf = [0u8; 4];
            let key = ch.encode_utf8(&mut buf);
            if let Some(vs) = voice.phoneme_id_map.get(key as &str) {
                if !first && !voice.pad_ids.is_empty() {
                    ids.extend_from_slice(&voice.pad_ids);
                }
                ids.extend_from_slice(vs);
                first = false;
            }
        }
        ids.extend_from_slice(&voice.eos_ids);
        ids
    }

    #[test]
    fn text_to_ids_frames_with_bos_eos_and_pads_between() {
        let voice = make_voice_config();
        // "hi" -> BOS, h, PAD, i, EOS -> [1, 10, 0, 11, 2]
        let ids = map_text(&voice, "hi");
        assert_eq!(ids, vec![1, 10, 0, 11, 2]);
    }

    #[test]
    fn text_to_ids_drops_unknown_chars() {
        let voice = make_voice_config();
        // "h!i" -> `!` is not in map, so same result as "hi".
        let ids = map_text(&voice, "h!i");
        assert_eq!(ids, vec![1, 10, 0, 11, 2]);
    }

    #[test]
    fn split_sentences_keeps_punctuation_and_trims() {
        let out = split_sentences("Hi there. How are you? Good!");
        assert_eq!(out, vec!["Hi there.", "How are you?", "Good!"]);
    }

    #[test]
    fn split_sentences_splits_on_clause_commas() {
        // Commas give phrase-level chunks so TTS can start speaking
        // before the whole sentence finishes synthesizing.
        let out = split_sentences(
            "It can be emotional and intellectual, with the ability to evoke feelings.",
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
    fn split_sentences_splits_on_colons_and_semicolons() {
        let out = split_sentences("Warning: fire hazard; stay back.");
        assert_eq!(
            out,
            vec!["Warning:", "fire hazard;", "stay back."]
        );
    }

    #[test]
    fn split_sentences_force_splits_long_unpunctuated_phrase() {
        // No punctuation, way over the 120-char cap — should force-
        // split at a space to produce multiple chunks instead of
        // blocking on one giant forward pass.
        let long = "this is a very very very very very very very very very \
                    very very very very very very very very very very very \
                    very very long phrase with no punctuation at all";
        let chunks = split_sentences(long);
        assert!(chunks.len() > 1, "expected force-split, got {chunks:?}");
        for c in &chunks {
            assert!(
                c.chars().count() <= 120,
                "chunk over cap: {c:?} ({} chars)",
                c.chars().count()
            );
        }
    }

    #[test]
    fn split_sentences_falls_back_to_single_chunk() {
        let out = split_sentences("no terminator here");
        assert_eq!(out, vec!["no terminator here"]);
    }

    #[test]
    fn split_sentences_empty_input() {
        assert!(split_sentences("   ").is_empty());
        assert!(split_sentences("").is_empty());
    }

    #[test]
    fn resolve_voice_paths_rejects_missing() {
        let bogus = std::env::temp_dir().join("voixtin-piper-nope.onnx");
        // Ensure it does not exist.
        let _ = std::fs::remove_file(&bogus);
        let err = resolve_voice_paths(&bogus).unwrap_err();
        assert!(format!("{err}").contains("does not exist"));
    }

    #[test]
    fn load_voice_config_happy_path() {
        let dir = std::env::temp_dir().join(format!(
            "voixtin-piper-cfg-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("voice.onnx.json");
        let json = serde_json::json!({
            "audio": {"sample_rate": 22050},
            "phoneme_type": "text",
            "num_speakers": 1,
            "phoneme_id_map": {
                "^": [1],
                "$": [2],
                "_": [0],
                "a": [5],
                "b": [6],
            }
        });
        std::fs::write(&cfg_path, serde_json::to_vec(&json).unwrap()).unwrap();
        let v = load_voice_config(&cfg_path).unwrap();
        assert_eq!(v.sample_rate, 22_050);
        assert_eq!(v.phoneme_type, "text");
        assert_eq!(v.bos_ids, vec![1]);
        assert_eq!(v.eos_ids, vec![2]);
        assert_eq!(v.pad_ids, vec![0]);
        assert_eq!(v.phoneme_id_map.get("a"), Some(&vec![5]));
    }

    #[test]
    fn new_rejects_missing_model() {
        let cfg = PiperConfig {
            model_path: PathBuf::from("definitely/does/not/exist.onnx"),
            ..PiperConfig::default()
        };
        let result = PiperTts::new(cfg);
        let err = match result {
            Ok(_) => panic!("expected an error for a missing model path"),
            Err(e) => e,
        };
        let msg = format!("{err}");
        assert!(msg.contains("does not exist"), "got: {msg}");
    }

    /// Env-gated inference smoke: if `VOIXTIN_PIPER_MODEL` points at a
    /// Piper voice (a .onnx file, directory, or .onnx.json), build
    /// the engine and run `synthesize("hello world")`. Assert the
    /// returned `AudioFrame` is non-empty at the configured sample
    /// rate. If the env var isn't set the test is a no-op.
    #[test]
    fn env_gated_inference_smoke() {
        let Some(model) = std::env::var_os("VOIXTIN_PIPER_MODEL") else {
            return;
        };
        let cfg = PiperConfig {
            model_path: PathBuf::from(model),
            ..PiperConfig::default()
        };
        let mut engine = PiperTts::new(cfg).expect("PiperTts constructs with a real voice");
        let expected_sr = engine.sample_rate();
        let frame = engine
            .synthesize("hello world")
            .expect("synthesize returns audio");
        assert_eq!(frame.sample_rate, expected_sr);
        assert!(!frame.samples.is_empty(), "expected non-empty audio");
    }
}
