//! End-to-end "talking demo": real Silero VAD + Whisper ONNX STT +
//! llama.cpp LLM + Piper TTS, wired through `Settings`.
//!
//! Run with:
//!
//! ```bash
//! cargo run --release --example talking_demo -p voxtine-core \
//!     --features arch-whisper-onnx,arch-llama-cpp,arch-piper
//! ```
//!
//! # Models
//!
//! The demo resolves model paths via `Settings`'s built-in resolver. By default it
//! looks for files under `./models/` relative to the repo root. Each
//! path can be overridden with an environment variable:
//!
//! | Env var                 | Default                                          |
//! |-------------------------|--------------------------------------------------|
//! | `VOXTINE_MODEL_DIR`     | `./models/` if it exists (dev tree), else the platform cache dir: `~/.cache/voxtine/models/` (Linux), `~/Library/Caches/voxtine/models/` (macOS), `%LOCALAPPDATA%\voxtine\Cache\models\` (Windows). Created on first use. |
//! | `VOXTINE_WHISPER_MODEL` | `whisper-base.en/` (a directory, not a file)  |
//! | `VOXTINE_VAD_MODEL`     | `silero-vad/silero_vad.onnx`                    |
//! | `VOXTINE_LLM_MODEL`     | `llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (tool-call-trained) |
//! | `VOXTINE_KOKORO_MODEL`  | `kokoro/model_quantized.onnx`                    |
//! | `VOXTINE_KOKORO_VOICE`  | `af_heart` (US female, HF default)               |
//! | `VOXTINE_PIPER_VOICE`   | `piper/uk_UA-ukrainian_tts-medium/voice.onnx`   |
//! | `VOXTINE_DEMO_TTS`      | `kokoro` if its ONNX exists, else `piper` if its voice exists, else `sine` |
//! | `VOXTINE_VAD_START`     | Silero speech-start threshold (default `0.8`)   |
//! | `VOXTINE_VAD_END`       | Silero speech-end threshold   (default `0.3`)   |
//! | `VOXTINE_DEMO_GAIN`     | Linear capture gain (default `1.0`)             |
//! | `VOXTINE_INPUT_DEVICE`  | Substring to match against available input device names (default: OS default) |
//!
//! Per-file env vars may hold either an absolute path (used as-is)
//! or a relative path (joined under the resolved models root).
//!
//! Barge-in not firing during TTS playback:
//!
//! Symptom: during the bot's response, `peak_amp` in the `silero:
//! heartbeat` lines stays near zero (0.01–0.03) even when you're
//! speaking loudly. The VAD sees noise-floor PCM and never fires
//! `SpeechStarted`, so `barge_in.trigger()` is never reached.
//!
//! Root cause on Windows is almost always driver-level DSP — the
//! "Communications" endpoint (and many Surface / laptop mic drivers)
//! applies AEC/AGC that ducks the mic whenever speakers are playing.
//! The fix is to pick an input endpoint that doesn't do that.
//!
//! 1. Run the demo. The startup log now enumerates every input
//!    device cpal can see. Pick one that is NOT labelled
//!    "Communications" / "Microphone Array (AEC)" / similar —
//!    prefer a raw endpoint or an external USB mic.
//! 2. Re-run with `VOXTINE_INPUT_DEVICE="<substring of name>"`.
//!    Match is case-insensitive and substring-based.
//! 3. During the next TTS response, speak. `peak_amp` should spike
//!    to 0.1+ and barge-in should flush the sink mid-response.
//!
//! If no endpoint behaves, the only remaining fix is software AEC
//! against our known playback signal — a larger change tracked
//! separately.
//!
//! Tuning a quiet mic (e.g. Surface laptops):
//!
//! 1. Run the demo. Look at the `silero: heartbeat` lines while
//!    speaking. They print both `max_prob` AND `peak_amp` (peak
//!    sample magnitude on the input).
//! 2. If `peak_amp` is below ~0.2 even when you're speaking
//!    normally, the mic is delivering quiet PCM. Bump the demo gain:
//!    `VOXTINE_DEMO_GAIN=4.0 cargo demo`. Re-check `peak_amp` —
//!    aim for `0.3–0.6` on speech peaks.
//! 3. If `peak_amp` is healthy but `max_prob` stays under the
//!    default 0.8 threshold, drop the threshold:
//!    `VOXTINE_VAD_START=0.5 VOXTINE_VAD_END=0.2 cargo demo`.
//!
//! Download targets (HuggingFace / GitHub direct):
//!
//! - `Xenova/whisper-base.en` → the `onnx/` dir as `models/whisper-base.en/`
//!   (74M params, int8-quantised, ~76 MB). Sweet spot for CPU local:
//!   noticeably better than tiny.en with <300 ms transcribe latency
//!   on a 1-second clip.
//! - `onnx-community/whisper-large-v3-turbo` → `models/whisper-large-v3-turbo/`
//!   (809M params). Best quality; multi-second transcribe latency on
//!   CPU FP32. Auto-detects 128 mels + multilingual. Override with
//!   `VOXTINE_WHISPER_MODEL=whisper-large-v3-turbo` if you have a GPU
//!   build of ORT or are willing to trade latency for accuracy.
//! - `snakers4/silero-vad` → `src/silero_vad/data/silero_vad.onnx`
//! - `unsloth/Qwen3-4B-Instruct-2507-GGUF` → `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`
//!   (~2.5 GB, default). Trained on Hermes-style `<tool_call>` markers so
//!   MCP tool dispatch works reliably. Smaller alternatives
//!   (`Qwen2.5-3B-Instruct`, `Qwen2.5-1.5B-Instruct`) work but tool-
//!   calling gets flakier as the model shrinks.
//! - `rhasspy/piper-voices` → any `phoneme_type: "text"` voice. The only
//!   one at the time of writing is `uk_UA-ukrainian_tts-medium`.
//!
//! Model fetching is a deliberate non-concern of the core library —
//! the user (or UI) drops the files where the resolver can find them.
//!
//! # Caveats
//!
//! - **TTS voice choice.** Prefer Kokoro — it's the only English
//!   option in this tree that actually produces recognisable English.
//!   The bundled Ukrainian Piper voice
//!   (`uk_UA-ukrainian_tts-medium`) is the only `phoneme_type: "text"`
//!   voice in Piper's catalog, and it has zero ASCII-alpha entries in
//!   its `phoneme_id_map`. Feeding it English yields sub-200ms bursts
//!   of pad-token babble — audible but unintelligible. Install Kokoro
//!   instead (or keep the Piper voice, but expect nonsense).
//!   `VOXTINE_DEMO_TTS=sine` still works as a clean audio-out check.
//! - **Wear headphones.** The VAD retriggers on its own output
//!   otherwise (no AEC yet).

use anyhow::{bail, Context, Result};
use std::env;
use std::path::{Path, PathBuf};

use voxtine_core::audio::{AudioDriverConfig, PlaybackConfig};
use voxtine_core::engine::pipeline::direct::TurnMetrics;
use voxtine_core::engine::AgentHandler;
use voxtine_core::settings::{
    platform_cache_dir, LlmSettings, ModelsSettings, Settings, SttSettings, TtsSettings,
    VadSettings,
};

// ---------------------------------------------------------------------
// Model-path resolution
// ---------------------------------------------------------------------

/// Legacy fallback for in-tree dev: if `./models/` exists in cwd
/// we use it. Otherwise the demo defaults to the platform cache
/// dir (`~/.cache/voxtine/models/` on Linux, the Apple-Caches
/// equivalent on macOS, `%LOCALAPPDATA%\voxtine\Cache\models\`
/// on Windows). Set `VOXTINE_MODEL_DIR` to override either.
const LEGACY_MODELS_DIR: &str = "models";
const DEFAULT_WHISPER_DIR: &str = "whisper-base.en";
const DEFAULT_VAD_FILE: &str = "silero-vad/silero_vad.onnx";
// Default to Qwen3-4B-Instruct-2507. Rationale: the 0.5B model we
// shipped earlier doesn't reliably emit `<tool_call>` markers (it
// wasn't trained on the protocol strongly enough), so with MCP wired
// it hallucinates results instead of calling tools. Qwen3-4B is the
// smallest size that tool-calls reliably for the filesystem demo.
// Override with `VOXTINE_LLM_MODEL=<relative-or-absolute-path>` if
// you want a smaller/larger variant.
const DEFAULT_LLM_FILE: &str = "llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf";
const DEFAULT_PIPER_VOICE: &str = "piper/uk_UA-ukrainian_tts-medium/voice.onnx";
const DEFAULT_KOKORO_MODEL: &str = "kokoro/model_quantized.onnx";

/// Absolute path to each model artefact the demo needs. Populated from
/// env vars + defaults; checked on startup so we can print a single
/// clear error instead of dying halfway through engine construction.
struct ModelPaths {
    models_root: PathBuf,
    whisper_dir: PathBuf,
    vad_file: PathBuf,
    llm_file: PathBuf,
    piper_voice: PathBuf,
    kokoro_model: PathBuf,
}

impl ModelPaths {
    fn resolve() -> Result<Self> {
        let models_root = match env::var_os("VOXTINE_MODEL_DIR") {
            Some(explicit) => PathBuf::from(explicit),
            None => default_models_root(),
        };

        // Create the cache directory on first use so a clean install
        // doesn't fail on canonicalize() with "no such file". Best-
        // effort: an explicit VOXTINE_MODEL_DIR pointing at a
        // non-existent path will still error below — that's user input,
        // they should know about the typo.
        if !models_root.exists() {
            if let Err(e) = std::fs::create_dir_all(&models_root) {
                eprintln!(
                    "warning: could not create models dir {:?}: {e}",
                    models_root
                );
            }
        }

        let models_root = models_root
            .canonicalize()
            .with_context(|| format!("models dir {:?} does not exist", models_root))?;

        let whisper_dir = env_or_join(&models_root, "VOXTINE_WHISPER_MODEL", DEFAULT_WHISPER_DIR);
        let vad_file = env_or_join(&models_root, "VOXTINE_VAD_MODEL", DEFAULT_VAD_FILE);
        let llm_file = env_or_join(&models_root, "VOXTINE_LLM_MODEL", DEFAULT_LLM_FILE);
        let piper_voice = env_or_join(&models_root, "VOXTINE_PIPER_VOICE", DEFAULT_PIPER_VOICE);
        let kokoro_model = env_or_join(&models_root, "VOXTINE_KOKORO_MODEL", DEFAULT_KOKORO_MODEL);

        Ok(Self {
            models_root,
            whisper_dir,
            vad_file,
            llm_file,
            piper_voice,
            kokoro_model,
        })
    }

    /// Returns an error describing every missing path at once, so the
    /// user doesn't have to re-run to discover the next one. Piper is
    /// deliberately NOT checked here — a missing voice file is a
    /// non-fatal condition (the demo falls back to `TtsSettings::Sine`),
    /// so absence is handled in `choose_tts` instead.
    fn validate(&self) -> Result<()> {
        let mut missing: Vec<String> = Vec::new();
        if !self.whisper_dir.is_dir() {
            missing.push(format!(
                "  VOXTINE_WHISPER_MODEL → {:?} (directory with encoder_model.onnx + decoder_model.onnx + tokenizer.json)",
                self.whisper_dir
            ));
        }
        if !self.vad_file.is_file() {
            missing.push(format!("  VOXTINE_VAD_MODEL     → {:?}", self.vad_file));
        }
        if !self.llm_file.is_file() {
            missing.push(format!("  VOXTINE_LLM_MODEL     → {:?}", self.llm_file));
        }
        if missing.is_empty() {
            Ok(())
        } else {
            bail!(
                "required model files are missing:\n{}\n\nDrop the files at the paths above, \
                 or override with the corresponding environment variable. See the module \
                 docstring for download sources.",
                missing.join("\n")
            );
        }
    }
}

/// Parse a float from an env var; `None` if unset, empty, or unparseable
/// (with a one-line warning in the last case so typos surface).
fn parse_env_f32(var: &str) -> Option<f32> {
    let raw = env::var(var).ok()?;
    match raw.trim().parse::<f32>() {
        Ok(v) => Some(v),
        Err(_) => {
            eprintln!("[warn] {var}={raw:?} is not a number; ignoring");
            None
        }
    }
}

/// Pick the models root when the user hasn't set `VOXTINE_MODEL_DIR`.
///
/// Prefers `./models/` if it exists in the current working directory
/// (the in-tree dev convention — saves checked-out repos from
/// having to symlink), otherwise falls back to the platform cache
/// dir (`platform_cache_dir`). The cache dir is created on first
/// use by the caller; we don't materialise it here.
fn default_models_root() -> PathBuf {
    let dev_tree = PathBuf::from(LEGACY_MODELS_DIR);
    if dev_tree.is_dir() {
        return dev_tree;
    }
    platform_cache_dir().unwrap_or(dev_tree)
}

fn env_or_join(root: &Path, var: &str, default_rel: &str) -> PathBuf {
    match env::var_os(var) {
        Some(v) => {
            let p = PathBuf::from(v);
            if p.is_absolute() {
                p
            } else {
                root.join(p)
            }
        }
        None => root.join(default_rel),
    }
}

// ---------------------------------------------------------------------
// Pretty-printing handler
// ---------------------------------------------------------------------

/// Pipeline-event handler that logs through `tracing::info!` (so every
/// line carries the subscriber's timestamp + coloured level label,
/// exactly like the other engine logs do). Distinctive emoji prefixes
/// make the user/assistant/latency events trivially scannable amid
/// ORT and engine chatter:
///
/// * 🎙  user speech starts
/// * 🔚  user speech ends
/// * 💭  partial (in-flight) transcript
/// * 📝  final user utterance
/// * 🤖  assistant sentence
/// * ⏱  per-turn latency metrics
struct DemoHandler;

impl AgentHandler for DemoHandler {
    fn on_speech_started(&mut self) {
        tracing::info!(target: "talking_demo", "🎙  speech started");
    }

    fn on_speech_ended(&mut self) {
        tracing::info!(target: "talking_demo", "🔚  speech ended");
    }

    fn on_partial_transcript(&mut self, text: &str) {
        if !text.trim().is_empty() {
            tracing::info!(target: "talking_demo", "💭  partial: {text}");
        }
    }

    fn on_final_transcript(&mut self, text: &str) {
        tracing::info!(target: "talking_demo", "📝  user:    {text}");
    }

    fn on_token(&mut self, _text: &str) {
        // Raw token-by-token stream deliberately suppressed in the
        // tracing handler — each token would produce its own
        // timestamped log line, drowning the useful events. The
        // sentence-level log below is what stays readable.
    }

    fn on_sentence(&mut self, text: &str) {
        tracing::info!(target: "talking_demo", "🤖  bot:     {text}");
    }

    fn on_turn_metrics(&mut self, m: &TurnMetrics) {
        let fmt_ms = |d: Option<std::time::Duration>| -> String {
            d.map_or_else(|| "—".into(), |d| format!("{} ms", d.as_millis()))
        };
        let kv_summary = match (m.prompt_tokens_reused, m.prompt_tokens_new) {
            (Some(r), Some(n)) if r + n > 0 => {
                let ratio = (r as f32) / ((r + n) as f32);
                format!(" | KV {r} reused / {n} new ({:.0}% cached)", ratio * 100.0)
            }
            _ => String::new(),
        };
        let mcp_summary = match m.mcp_dispatch_ms {
            Some(ms) => format!(" | MCP {ms} ms"),
            None => String::new(),
        };
        tracing::info!(
            target: "talking_demo",
            turn = m.turn_id,
            ttft = %fmt_ms(m.llm_ttft),
            first_sentence = %fmt_ms(m.llm_first_sentence),
            llm_total_ms = m.llm_total.as_millis() as u64,
            "⏱  turn metrics{kv_summary}{mcp_summary}"
        );
    }
}

// ---------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------

/// Platform-specific `npx` invocation. On Windows the binary is
/// `npx.cmd`; on Unix it's plain `npx`. The MCP subprocess spawner
/// resolves the command against `PATH` either way.
fn npx_command() -> &'static str {
    #[cfg(windows)]
    {
        "npx.cmd"
    }
    #[cfg(not(windows))]
    {
        "npx"
    }
}

fn choose_tts(kokoro_model: &Path, piper_voice: &Path) -> TtsSettings {
    // Priority: explicit env override > Kokoro (recognisable English) >
    // Piper (only if a text-type voice is on disk — the Ukrainian
    // default yields babble) > sine. Sine is always a safe fallback —
    // hearable audio without any model file.
    let env_choice = env::var("VOXTINE_DEMO_TTS")
        .ok()
        .map(|s| s.to_ascii_lowercase());
    let want_sine = matches!(env_choice.as_deref(), Some("sine" | "sine_tone"));
    let want_piper = matches!(env_choice.as_deref(), Some("piper"));
    let want_kokoro = matches!(env_choice.as_deref(), Some("kokoro"));

    if want_sine {
        return TtsSettings::Sine {
            sample_rate: 48_000,
        };
    }

    let kokoro_available = kokoro_model.is_file();
    if kokoro_available && !want_piper {
        // Explicit Kokoro request OR implicit preference (when
        // available and no override). `voice` resolves from env later
        // via the Kokoro backend itself.
        let kokoro_voice = env::var("VOXTINE_KOKORO_VOICE").ok();
        return TtsSettings::Kokoro {
            model: Some(kokoro_model.to_path_buf()),
            voices_dir: None,
            voice: kokoro_voice,
            speed: 1.0,
            british_english: false,
            max_phrase_chars:
                voxtine_core::inference::architectures::kokoro::DEFAULT_MAX_PHRASE_CHARS,
            intra_op_threads: None,
        };
    }
    if want_kokoro && !kokoro_available {
        eprintln!(
            "[warn] VOXTINE_DEMO_TTS=kokoro but {:?} is missing — falling back to piper/sine",
            kokoro_model
        );
    }

    let piper_available = piper_voice.is_file();
    if piper_available || want_piper {
        if !piper_available {
            eprintln!(
                "[warn] VOXTINE_DEMO_TTS=piper but {:?} is missing — falling back to sine",
                piper_voice
            );
            return TtsSettings::Sine {
                sample_rate: 48_000,
            };
        }
        TtsSettings::Piper {
            model: Some(piper_voice.to_path_buf()),
            voice: None,
            length_scale: 1.0,
            noise_scale: 0.667,
            noise_w: 0.8,
        }
    } else {
        TtsSettings::Sine {
            sample_rate: 48_000,
        }
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    // Colored, structured output via tracing-subscriber. Bridges
    // `log::` calls (existing code) AND `tracing::` events (new
    // heartbeats with key=value fields) through the same fmt layer.
    //
    // Filter honours `RUST_LOG` exactly like env_logger did. Default
    // is `info`. Examples:
    //   RUST_LOG=debug cargo demo           — every stage's timings
    //   RUST_LOG=voxtine_core=debug cargo demo
    //   RUST_LOG=info,voxtine_core::audio::vad=debug cargo demo
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_target(false) // drop "voxtine_core::inference::llama_cpp:" noise
        .compact()
        .init();

    let paths = ModelPaths::resolve().context("resolving model paths")?;
    paths.validate()?;

    let vad = VadSettings::Silero {
        model: Some(paths.vad_file.clone()),
        sample_rate: 16_000,
        start_threshold: parse_env_f32("VOXTINE_VAD_START"),
        end_threshold: parse_env_f32("VOXTINE_VAD_END"),
        min_silence_ms: None,
        min_speech_frames: None,
    };
    let stt = SttSettings::WhisperOnnx {
        model: Some(paths.whisper_dir.clone()),
        sample_rate: 16_000,
        use_gpu: false,
        initial_prompt: None,
        intra_op_threads: None,
    };
    let llm = LlmSettings::LlamaCpp {
        model: Some(paths.llm_file.clone()),
        n_ctx: 4096,
        n_gpu_layers: 0,
        seed: 0xFFFF_FFFF,
        threads: 0,
    };
    let tts = choose_tts(&paths.kokoro_model, &paths.piper_voice);

    // Print the resolved configuration before building so a misread
    // env var doesn't leave the user wondering which model loaded.
    eprintln!("voxtine talking demo");
    eprintln!("  models root: {:?}", paths.models_root);
    eprintln!("  VAD:  Silero  @ {:?}", paths.vad_file);
    eprintln!("  STT:  Whisper @ {:?}", paths.whisper_dir);
    eprintln!("  LLM:  llama.cpp @ {:?}", paths.llm_file);
    match &tts {
        TtsSettings::Kokoro { model, voice, .. } => {
            eprintln!("  TTS:  Kokoro  @ {model:?} (voice={:?})", voice);
        }
        TtsSettings::Piper { model, .. } => {
            eprintln!("  TTS:  Piper   @ {model:?}");
        }
        TtsSettings::Sine { sample_rate } => {
            eprintln!("  TTS:  sine tone ({sample_rate} Hz, fallback)");
        }
        // The demo's `choose_tts` only ever returns Sine / Piper /
        // Kokoro, so this arm is unreachable in practice. We list it
        // anyway so adding `arch-chatterbox` to the demo's required
        // features in the future is a one-line change rather than a
        // compile error here.
        #[cfg(feature = "arch-chatterbox")]
        TtsSettings::Chatterbox { model_dir, .. } => {
            eprintln!("  TTS:  Chatterbox @ {model_dir:?}");
        }
        // Same story as Chatterbox: not produced by `choose_tts`
        // today, but listed so the match stays exhaustive.
        #[cfg(feature = "arch-chatterbox-mtl")]
        TtsSettings::ChatterboxMultilingual {
            model_dir,
            language,
            ..
        } => {
            eprintln!("  TTS:  Chatterbox-Multilingual @ {model_dir:?} (lang={language:?})");
        }
        // Same story as Chatterbox: not produced by `choose_tts`
        // today, but listed so the match stays exhaustive.
        #[cfg(feature = "arch-qwen3-tts")]
        TtsSettings::Qwen3Tts {
            model_dir,
            language,
            ..
        } => {
            eprintln!("  TTS:  Qwen3-TTS @ {model_dir:?} (lang={language:?})");
        }
    }
    eprintln!();

    let models = ModelsSettings {
        cache_dir: paths.models_root.clone(),
        ..ModelsSettings::default()
    };
    let settings = Settings::new()
        .with_vad(vad)
        .with_stt(stt)
        .with_llm(llm)
        .with_tts(tts)
        .with_models(models);

    let capture_gain = parse_env_f32("VOXTINE_DEMO_GAIN").unwrap_or(1.0);
    if capture_gain != 1.0 {
        eprintln!("  capture gain: {capture_gain:.2}×");
    }
    let capture = AudioDriverConfig {
        gain: capture_gain,
        ..AudioDriverConfig::default()
    };

    let input_device = env::var("VOXTINE_INPUT_DEVICE").ok();
    if let Some(name) = &input_device {
        eprintln!("  input device hint: {name:?}");
    }

    // Conversation lifecycle: manual-start by default so the demo
    // behaves like a real "call" — no mic work until the user explicitly
    // starts. Set `VOXTINE_DEMO_AUTOSTART=1` for the historical
    // immediately-hot behaviour (useful when piping input from a script).
    let auto_start = env::var("VOXTINE_DEMO_AUTOSTART").ok().is_some();

    let builder = settings.build_direct().context("building engine")?;
    let builder = if auto_start {
        builder
    } else {
        builder.with_manual_start()
    };

    // Custom system prompt override. Useful for nudging smaller models
    // to actually USE the MCP tools — set
    // `VOXTINE_DEMO_SYSTEM_PROMPT` to a string that explicitly teaches
    // the model the `<tool_call>` marker format and shows examples.
    // The MCP narration guidance still appends automatically when
    // tools are configured.
    let builder = if let Ok(prompt) = env::var("VOXTINE_DEMO_SYSTEM_PROMPT") {
        eprintln!("  system prompt: custom ({} chars)", prompt.len());
        builder.with_system_prompt(prompt)
    } else {
        builder
    };

    // Greeting: short phrase played at every `start_conversation`.
    // `VOXTINE_DEMO_GREETING=<text>` for a single fixed phrase.
    // Multi-phrase variants / audio-file uploads come from a proper
    // settings UI later; the env var covers the dev demo flow.
    // Default on when no env is set is "Hi, how can I help you today?"
    // — the voice cue that the agent is ready to listen, and a
    // natural target for barge-in testing.
    let builder = {
        use voxtine_core::audio::GreetingConfig;
        let greeting = match env::var("VOXTINE_DEMO_GREETING") {
            Ok(text) if text.trim().is_empty() => {
                eprintln!("  greeting: disabled (empty env)");
                GreetingConfig::default()
            }
            Ok(text) => {
                eprintln!("  greeting: {text:?}");
                GreetingConfig::text(text)
            }
            Err(_) => {
                let default = "Hi, how can I help you today?";
                eprintln!("  greeting: {default:?} (default — set VOXTINE_DEMO_GREETING to override or \"\" to disable)");
                GreetingConfig::text(default)
            }
        };
        builder.with_greeting(greeting)
    };

    // Filler audio: short "thinking" sound played during long silences
    // between user speech end and bot response start. Default ON with
    // the stock phrase bank — makes slow LLM turns feel alive. Set
    // `VOXTINE_DEMO_FILLER=off` (or `0`, `false`, `disabled`) to mute
    // it. Set `VOXTINE_DEMO_FILLER=<comma,separated,phrases>` to
    // override the phrase pool with custom text; each phrase is
    // pre-rendered at boot through whatever TTS backend is configured.
    let builder = {
        use voxtine_core::audio::FillerConfig;
        let filler = match env::var("VOXTINE_DEMO_FILLER") {
            Ok(v)
                if matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "off" | "0" | "false" | "disabled" | "no"
                ) =>
            {
                eprintln!("  filler: disabled");
                FillerConfig::default()
            }
            Ok(v) if v.contains(',') => {
                let phrases: Vec<String> = v
                    .split(',')
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect();
                eprintln!("  filler: {} custom phrase(s)", phrases.len());
                FillerConfig::tts_phrases(phrases)
            }
            Ok(v) if !v.trim().is_empty() => {
                eprintln!("  filler: 1 custom phrase ({v:?})");
                FillerConfig::tts_phrases([v])
            }
            _ => {
                eprintln!(
                    "  filler: stock phrase bank (default — set VOXTINE_DEMO_FILLER=off to disable)"
                );
                FillerConfig::default_phrases()
            }
        };
        builder.with_filler(filler)
    };

    // MCP: if `VOXTINE_MCP_FILESYSTEM_ROOT` is set, connect to
    // `@modelcontextprotocol/server-filesystem` via `npx` and expose
    // its tools to the LLM. The user can say "list the files in that
    // folder" and the LLM calls `list_directory` / `read_file` / etc.
    //
    // Unset = no MCP; the engine runs as a pure chatbot.
    //
    // M2 will add a proper config file + multi-server support; M1
    // ships one server via env var so the end-to-end path is testable
    // with zero config file plumbing.
    let builder = {
        let mut builder = builder;
        if let Ok(fs_root) = env::var("VOXTINE_MCP_FILESYSTEM_ROOT") {
            use voxtine_core::settings::{McpServerSettings, McpSettings};
            eprintln!("  MCP:  filesystem @ {fs_root:?} (via npx @modelcontextprotocol/server-filesystem)");
            let mcp_settings = McpSettings {
                servers: vec![
                    McpServerSettings::stdio("filesystem", npx_command()).with_args([
                        "-y",
                        "@modelcontextprotocol/server-filesystem",
                        fs_root.as_str(),
                    ]),
                ],
            };
            match mcp_settings.build_registry().await {
                Ok(Some(registry)) => {
                    eprintln!(
                        "  MCP:  registry ready with {} tool(s)",
                        registry.tool_defs().len()
                    );
                    builder = builder.with_mcp_registry(registry);
                }
                Ok(None) => {} // unreachable — we added one server
                Err(e) => {
                    eprintln!("  MCP:  FAILED to connect filesystem server: {e}");
                    eprintln!("        continuing without MCP");
                }
            }
        }
        builder
    };

    let engine = builder
        .cpal_with_input(capture, PlaybackConfig::default(), input_device.as_deref())
        .context("configuring audio defaults")?
        .run(DemoHandler)?;

    if auto_start {
        eprintln!("engine running (auto-start) — speak into the default mic.");
    } else {
        eprintln!();
        eprintln!("engine running — paused. Commands (type + ENTER):");
        eprintln!("  s   start the call");
        eprintln!("  e   end the call (clears history + KV cache)");
        eprintln!("  q   shutdown");
        eprintln!("(tip: wear headphones — no AEC yet)");
    }

    // Stdin command loop + engine lifetime: the engine's surface
    // methods (`start_conversation`, `end_conversation`) take `&self`,
    // but `wait()` takes `self` — so we can't hold `&engine` inside a
    // select arm that also wants to call `engine.wait()`. Instead the
    // main task keeps ownership and handles stdin directly; Ctrl-C is
    // observed via a parallel `tokio::signal::ctrl_c()` future.
    use tokio::io::{AsyncBufReadExt, BufReader};
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                eprintln!("\n⏻  ctrl-c — shutting down");
                break;
            }
            line = lines.next_line() => {
                let Some(raw) = line.context("reading stdin")? else { break };
                let cmd = raw.trim().to_ascii_lowercase();
                if cmd.is_empty() {
                    continue;
                }
                match cmd.chars().next().unwrap_or(' ') {
                    's' => {
                        engine.start_conversation().await?;
                        eprintln!("▶  call started — speak");
                    }
                    'e' => {
                        engine.end_conversation().await?;
                        eprintln!("⏹  call ended — history + KV cache cleared");
                    }
                    'q' => {
                        eprintln!("⏻  shutting down");
                        break;
                    }
                    _ => {
                        eprintln!("unknown command {cmd:?}; use s / e / q");
                    }
                }
            }
        }
    }
    engine.shutdown()?;
    Ok(())
}
