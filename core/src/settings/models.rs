//! Model file locations.
//!
//! Per-model paths are stored as relative file/directory names; the
//! resolver joins them under [`cache_dir`](ModelsSettings::cache_dir)
//! at engine-build time. Apps that ship a custom layout can override
//! `cache_dir`; users who place a single file outside the cache can
//! set the per-model field to an absolute path (the resolver
//! recognises absolutes verbatim).

use crate::settings::resolver::platform_cache_dir;
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct ModelsSettings {
    /// Root directory the resolver searches for models. Defaults to
    /// the platform cache convention; see [`platform_cache_dir`].
    pub cache_dir: PathBuf,

    // Per-capability default *names* (not paths). Joined under
    // `cache_dir` at build time. Override per-app or per-user via
    // settings UI; the engine never hardcodes these.
    pub vad_silero: String,
    /// Default directory name for the ONNX Whisper bundle (used by
    /// `SttSettings::WhisperOnnx`). Contains `encoder_model.onnx`,
    /// `decoder_model_merged.onnx`, `tokenizer.json`,
    /// `preprocessor_config.json`.
    pub stt_whisper_dir: String,
    /// Default file path for the GGML Whisper model (used by
    /// `SttSettings::WhisperCpp`). Single `.bin` file from
    /// `ggerganov/whisper.cpp` on Hugging Face.
    pub stt_whisper_ggml: String,
    pub llm_gguf: String,
    pub tts_kokoro: String,
    pub tts_piper_voice: String,
    /// Default directory name for the Chatterbox-Turbo ONNX bundle.
    /// Joined under `cache_dir`; expected to contain the four ONNX
    /// files (`embed_tokens.onnx`, `speech_encoder.onnx`,
    /// `language_model.onnx`, `conditional_decoder.onnx`) plus the
    /// HF tokenizer artefacts (`tokenizer.json`, ...).
    pub tts_chatterbox: String,
    /// Default directory name for the Chatterbox **Multilingual** ONNX
    /// bundle (`onnx-community/chatterbox-multilingual-ONNX`). Joined
    /// under `cache_dir`; expected to contain `tokenizer.json` plus
    /// an `onnx/` subfolder with the four ONNX files
    /// (`embed_tokens.onnx`, `speech_encoder.onnx`,
    /// `language_model.onnx`, `conditional_decoder.onnx`).
    pub tts_chatterbox_mtl: String,
    /// Default directory name for the Qwen3-TTS streaming ONNX
    /// bundle (`pltobing/Qwen3-TTS-Streaming-ONNX`). Joined under
    /// `cache_dir`; expected to contain the nine ONNX files
    /// (`talker_model_prefill.onnx`, `talker_model_step.onnx`,
    /// `talker_local_model_prefill.onnx`, `talker_local_model_step.onnx`,
    /// `talker_local_lm_head.onnx`, `codec_decoder_model.onnx`,
    /// `speaker_encoder_model.onnx`, `talker_codec_embed_model.onnx`,
    /// `text_embed_proj_model.onnx`) plus a `configs/` subdirectory
    /// holding `vocab.json` + `merges.txt`.
    pub tts_qwen3_tts: String,
}

impl Default for ModelsSettings {
    fn default() -> Self {
        Self {
            cache_dir: platform_cache_dir().unwrap_or_else(|| PathBuf::from("models")),
            vad_silero: "silero-vad/silero_vad.onnx".to_string(),
            stt_whisper_dir: "whisper-base.en".to_string(),
            stt_whisper_ggml: "whisper-ggml/ggml-base.en.bin".to_string(),
            llm_gguf: "llm/qwen2.5-0.5b-instruct-q4_k_m.gguf".to_string(),
            tts_kokoro: "kokoro/model_quantized.onnx".to_string(),
            tts_piper_voice: "piper/uk_UA-ukrainian_tts-medium/voice.onnx".to_string(),
            tts_chatterbox: "chatterbox-turbo-ONNX".to_string(),
            tts_chatterbox_mtl: "chatterbox-multilingual-ONNX".to_string(),
            tts_qwen3_tts: "qwen3-tts-streaming-onnx".to_string(),
        }
    }
}
