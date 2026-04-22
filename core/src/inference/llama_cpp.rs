#![cfg(feature = "llm-llama-cpp")]
//! llama.cpp backend (via the `llama-cpp-2` crate).
//!
//! Compiled into the binary when the `llm-llama-cpp` Cargo feature is
//! enabled. Provides a real `LlmProvider` on top of the shared
//! `LlamaBackend` singleton: loads a GGUF model, runs inference on a
//! blocking thread (via `tokio::task::spawn_blocking`), streams decoded
//! tokens back over an `mpsc::Sender<LlmEvent>`.
//!
//! Scope for V1 (per [[2026-04-21 LLM Backend Selection]]):
//! * temperature / top-p / top-k / repetition-penalty sampling
//! * chat-template formatting via the model's embedded template when
//!   available, otherwise a plain `role: content\n` concatenation
//! * barge-in (abort flag is polled every token)
//! * finish-reason propagation (`EndOfStream` / `MaxTokens` / `Aborted`
//!   / `Error`)
//! * **no tool-call parsing** — the raw tokens are forwarded to the
//!   caller. Engine-side tool dispatch needs to catch up across all
//!   real backends before it's worth parsing Llama-3.1-shape tokens
//!   here. See the note at the bottom of
//!   [[2026-04-21 LLM Backend Selection]] for status.

use crate::inference::llm::{
    Capabilities, FinishReason, GenerationRequest, LlmEvent, LlmProvider, Role,
    SamplingParams, SentenceAccumulator,
};
use crate::media::TokenFrame;
use anyhow::{Context, Result};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tokio::sync::mpsc;

/// Process-wide llama.cpp backend handle.
///
/// `llama.cpp`'s C backend is a singleton — `llama_backend_init` must
/// be called exactly once per process and `llama_backend_free` never
/// until shutdown. We cache the single init here so multiple engines
/// (and the tests) can share it safely.
///
/// Two engines racing through `LlamaCppEngine::new` can both observe
/// an empty `OnceLock`; the loser's `LlamaBackend::init()` then returns
/// `BackendAlreadyInitialized`, which is benign — by the time we see
/// it the winner has already populated the cell. We treat that error
/// as a retry signal and re-fetch.
fn backend() -> Result<&'static Mutex<LlamaBackend>> {
    static BACKEND: OnceLock<Mutex<LlamaBackend>> = OnceLock::new();
    if let Some(b) = BACKEND.get() {
        return Ok(b);
    }
    match LlamaBackend::init() {
        Ok(init) => {
            let _ = BACKEND.set(Mutex::new(init));
        }
        Err(e) => {
            // If we lost the init race the winner has populated the
            // cell — hand that back. Any other error is a real failure.
            if BACKEND.get().is_none() {
                return Err(e).context("llama.cpp backend init failed");
            }
        }
    }
    Ok(BACKEND
        .get()
        .expect("backend is initialised on either arm above"))
}

/// Per-engine configuration. Anything not overridden falls back to
/// the same defaults `llama.cpp` ships with via its `default_params`.
#[derive(Debug, Clone)]
pub struct LlamaCppConfig {
    /// Resolved path to the GGUF model file.
    pub model_path: PathBuf,
    /// Context window (tokens). 0 → model's trained context length.
    pub n_ctx: u32,
    /// Number of layers to offload to GPU. 0 = CPU only.
    /// Only honoured when the crate was built with a GPU feature
    /// (cuda / metal / vulkan); on CPU-only builds this is a no-op.
    pub n_gpu_layers: u32,
    /// RNG seed for the sampler's `dist` terminal. Use
    /// `DEFAULT_SEED` for "random per run".
    pub seed: u32,
    /// CPU thread count for decode. 0 → use the llama.cpp default,
    /// which is derived from the host logical-CPU count.
    pub threads: i32,
}

/// Sentinel the llama.cpp sampler treats as "pick a seed from the
/// system RNG each run".
pub const DEFAULT_SEED: u32 = 0xFFFF_FFFF;

impl Default for LlamaCppConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            n_ctx: 4096,
            n_gpu_layers: 0,
            seed: DEFAULT_SEED,
            threads: 0,
        }
    }
}

/// Real llama.cpp-backed `LlmProvider`. Holds the loaded model plus
/// the config needed to build per-request contexts.
pub struct LlamaCppEngine {
    model: Arc<LlamaModel>,
    config: LlamaCppConfig,
    /// Cached display name pulled out of the GGUF (fallback: file
    /// stem). Exposed via `capabilities().model_name`.
    model_name: String,
    /// `cuda` / `metal` / `vulkan` / `cpu` — "best guess" for the
    /// Capabilities device string. Uses the backend's
    /// `supports_gpu_offload` + the user's requested `n_gpu_layers`.
    device: String,
}

impl LlamaCppEngine {
    /// Load `config.model_path` and prepare for streaming inference.
    /// Does NOT allocate a per-generation context — that's built per
    /// call inside the blocking worker thread.
    pub fn new(config: LlamaCppConfig) -> Result<Self> {
        let backend_mu = backend()?;
        let backend_guard = backend_mu.lock().expect("backend mutex poisoned");

        let model_params =
            LlamaModelParams::default().with_n_gpu_layers(config.n_gpu_layers);

        let model =
            LlamaModel::load_from_file(&backend_guard, &config.model_path, &model_params)
                .with_context(|| {
                    format!(
                        "loading GGUF model from {}",
                        config.model_path.display()
                    )
                })?;

        // Try a few common metadata keys; fall back to the file stem
        // so `capabilities()` always has something human-readable.
        let model_name = model
            .meta_val_str("general.name")
            .or_else(|_| model.meta_val_str("general.basename"))
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| {
                config
                    .model_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "llama.cpp".to_owned());

        let device = if config.n_gpu_layers > 0 && backend_guard.supports_gpu_offload() {
            "GPU".to_owned()
        } else {
            "CPU".to_owned()
        };

        drop(backend_guard);

        Ok(Self {
            model: Arc::new(model),
            config,
            model_name,
            device,
        })
    }
}

impl LlmProvider for LlamaCppEngine {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            backend: "llama.cpp",
            model_name: self.model_name.clone(),
            context_length: self.config.n_ctx as usize,
            device: self.device.clone(),
            supports_tools: false, // V1 doesn't parse tool-call tokens.
        }
    }

    fn generate_stream(
        &mut self,
        request: GenerationRequest,
        tx: mpsc::Sender<LlmEvent>,
        abort_signal: Arc<AtomicBool>,
    ) -> Result<()> {
        let model = Arc::clone(&self.model);
        let config = self.config.clone();

        tokio::task::spawn_blocking(move || {
            let reason = run_inference(&model, &config, &request, &tx, &abort_signal);
            // Best-effort finish event. If the receiver has hung up
            // the send simply drops.
            let _ = tx.blocking_send(LlmEvent::Finished { reason });
        });

        Ok(())
    }
}

// ---------------------------------------------------------------------
// Blocking inference loop. Returns the FinishReason the caller should
// publish. Any recoverable backend error maps to `FinishReason::Error`
// — we never bubble panics out of the spawn_blocking worker.
// ---------------------------------------------------------------------

fn run_inference(
    model: &LlamaModel,
    config: &LlamaCppConfig,
    request: &GenerationRequest,
    tx: &mpsc::Sender<LlmEvent>,
    abort: &AtomicBool,
) -> FinishReason {
    match inference_body(model, config, request, tx, abort) {
        Ok(r) => r,
        Err(e) => FinishReason::Error(format!("{e:#}")),
    }
}

fn inference_body(
    model: &LlamaModel,
    config: &LlamaCppConfig,
    request: &GenerationRequest,
    tx: &mpsc::Sender<LlmEvent>,
    abort: &AtomicBool,
) -> Result<FinishReason> {
    // --- 1. Build the prompt string.
    let prompt = build_prompt(model, request);

    // --- 2. Tokenise with BOS iff the chat template didn't already
    // produce one. llama.cpp's `apply_chat_template` always emits the
    // template's own specials, so AddBos::Never is the right call when
    // we used the template; for the plain-text fallback AddBos::Always
    // is safer.
    let add_bos = if used_chat_template(model) {
        AddBos::Never
    } else {
        AddBos::Always
    };
    let tokens = model
        .str_to_token(&prompt, add_bos)
        .context("tokenising prompt")?;

    let prompt_len = tokens.len();
    if prompt_len == 0 {
        return Ok(FinishReason::EndOfStream);
    }

    // --- 3. Construct a fresh per-generation context. We rebuild per
    // call because we're not yet wiring KV-cache continuity (that
    // lands in `feat/llm-kv-cache-continuity`).
    //
    // `n_batch` and `n_ubatch` must be at least `prompt_len`, otherwise
    // `ctx.decode` rejects the submission (the context caps a single
    // decode at `n_batch`, regardless of how big the `LlamaBatch`
    // buffer is). Growing the context's batch size up front is simpler
    // than chunking the prompt across multiple decodes and avoids
    // splitting the KV write.
    const DEFAULT_N_BATCH: u32 = 2048;
    let n_batch = (prompt_len as u32).max(DEFAULT_N_BATCH);
    let backend_guard = backend()?.lock().expect("backend mutex poisoned");
    let mut ctx_params = LlamaContextParams::default()
        .with_n_batch(n_batch)
        .with_n_ubatch(n_batch);
    if let Some(n_ctx) = NonZeroU32::new(config.n_ctx) {
        ctx_params = ctx_params.with_n_ctx(Some(n_ctx));
    }
    if config.threads > 0 {
        ctx_params = ctx_params
            .with_n_threads(config.threads)
            .with_n_threads_batch(config.threads);
    }
    let mut ctx = model
        .new_context(&backend_guard, ctx_params)
        .context("allocating llama context")?;
    drop(backend_guard);

    // --- 4. Ingest the prompt tokens. Only the last token needs
    // logits enabled (that's the one we sample from).
    let mut batch = LlamaBatch::new(n_batch as usize, 1);
    let last_idx = prompt_len - 1;
    for (pos, tok) in tokens.iter().enumerate() {
        batch
            .add(
                *tok,
                pos as i32,
                &[0],
                pos == last_idx, /* request logits on last */
            )
            .context("adding prompt token to batch")?;
    }
    ctx.decode(&mut batch).context("decoding prompt")?;

    // --- 5. Build the sampler chain.
    let mut sampler = build_sampler(&request.sampling, config.seed);

    // --- 6. Loop: sample → decode bytes → stream → re-feed.
    let max_tokens = request.max_tokens.unwrap_or(usize::MAX);
    let mut acc = SentenceAccumulator::new();
    let mut decoder = encoding_rs::UTF_8.new_decoder();
    let mut n_cur: i32 = prompt_len as i32;
    let mut emitted: usize = 0;

    loop {
        if abort.load(Ordering::Relaxed) {
            return Ok(FinishReason::Aborted);
        }
        if emitted >= max_tokens {
            return Ok(FinishReason::MaxTokens);
        }

        let token = sampler.sample(&ctx, batch.n_tokens() - 1);
        sampler.accept(token);

        if model.is_eog_token(token) {
            // Flush any partial sentence so TTS doesn't drop the tail.
            if let Some(tail) = acc.flush() {
                let _ = tx.blocking_send(LlmEvent::SentenceBoundary(TokenFrame::now(tail)));
            }
            return Ok(FinishReason::EndOfStream);
        }

        let piece = match model.token_to_piece(token, &mut decoder, false, None) {
            Ok(s) => s,
            Err(e) => {
                return Ok(FinishReason::Error(format!("token decode: {e}")));
            }
        };

        if !piece.is_empty() {
            if tx
                .blocking_send(LlmEvent::Token(TokenFrame::now(piece.clone())))
                .is_err()
            {
                // Consumer hung up — nothing more to do.
                return Ok(FinishReason::EndOfStream);
            }
            if let Some(sentence) = acc.push(&piece) {
                let _ = tx.blocking_send(LlmEvent::SentenceBoundary(TokenFrame::now(sentence)));
            }
        }
        emitted += 1;

        // Re-feed the sampled token to grow the KV-cache.
        batch.clear();
        batch
            .add(token, n_cur, &[0], true)
            .context("adding sampled token to batch")?;
        ctx.decode(&mut batch).context("decoding sampled token")?;
        n_cur += 1;
    }
}

fn build_sampler(sampling: &SamplingParams, seed: u32) -> LlamaSampler {
    // Order matches llama.cpp's default inference chain: penalties
    // first (before logits are flattened), then top-k / top-p /
    // temp-shaping, then a terminal sampler (`greedy` for temp<=0,
    // `dist(seed)` otherwise). Every chain MUST end in a terminal
    // (dist / greedy / mirostat), else llama.cpp aborts at sample
    // time.
    //
    // `temp <= 0` is the canonical "deterministic, pick argmax" knob
    // across llama.cpp wrappers. Routing it to `greedy()` is cheaper
    // and avoids undefined-behaviour in `temp(0.0) + dist(...)` (the
    // softmax over logits / 0.0 is numerically meaningless).
    let greedy = sampling.temperature <= 0.0;

    let mut parts: Vec<LlamaSampler> = Vec::with_capacity(6);
    if (sampling.repetition_penalty - 1.0).abs() > f32::EPSILON {
        // `penalty_last_n = 64` matches the llama.cpp CLI default.
        parts.push(LlamaSampler::penalties(
            64,
            sampling.repetition_penalty,
            0.0,
            0.0,
        ));
    }
    if !greedy {
        if sampling.top_k > 0 {
            parts.push(LlamaSampler::top_k(sampling.top_k as i32));
        }
        if sampling.top_p > 0.0 && sampling.top_p < 1.0 {
            parts.push(LlamaSampler::top_p(sampling.top_p, 1));
        }
        parts.push(LlamaSampler::temp(sampling.temperature));
        parts.push(LlamaSampler::dist(seed));
    } else {
        parts.push(LlamaSampler::greedy());
    }
    LlamaSampler::chain_simple(parts)
}

/// True iff the model exposes an embedded chat template we can use.
fn used_chat_template(model: &LlamaModel) -> bool {
    model.chat_template(None).is_ok()
}

/// Render `request` into a single prompt string. Preference order:
/// 1. Model's built-in chat template (via `apply_chat_template`).
/// 2. Plain `role: content\n` concatenation, ending in `assistant: `.
fn build_prompt(model: &LlamaModel, request: &GenerationRequest) -> String {
    let flat = flatten_messages(request);

    if let Ok(template) = model.chat_template(None) {
        if let Some(rendered) = render_with_template(model, &template, &flat) {
            return rendered;
        }
    }

    fallback_prompt(&flat)
}

/// Flatten a request into an ordered `(role, content)` list, with the
/// optional system prompt pushed to the front.
fn flatten_messages(request: &GenerationRequest) -> Vec<(&'static str, String)> {
    let mut flat: Vec<(&'static str, String)> = Vec::with_capacity(request.messages.len() + 1);
    if let Some(sys) = request.system_prompt.as_ref() {
        flat.push(("system", sys.clone()));
    }
    for m in &request.messages {
        flat.push((role_str(m.role), m.content.clone()));
    }
    flat
}

/// Plain `role: content\n` concatenation that ends in `assistant: `.
/// Used when the model has no embedded chat template, or when the
/// template rejected one of our messages (null bytes, etc.).
fn fallback_prompt(flat: &[(&'static str, String)]) -> String {
    let mut out = String::with_capacity(flat.iter().map(|(_, c)| c.len() + 16).sum());
    for (role, content) in flat {
        out.push_str(role);
        out.push_str(": ");
        out.push_str(content);
        out.push('\n');
    }
    out.push_str("assistant: ");
    out
}

fn render_with_template(
    model: &LlamaModel,
    template: &LlamaChatTemplate,
    flat: &[(&'static str, String)],
) -> Option<String> {
    let mut chat: Vec<LlamaChatMessage> = Vec::with_capacity(flat.len());
    for (role, content) in flat {
        // Null bytes in content would bounce us back to the fallback;
        // that's fine because it's rare and the caller still gets a
        // prompt.
        match LlamaChatMessage::new((*role).to_owned(), content.clone()) {
            Ok(m) => chat.push(m),
            Err(_) => return None,
        }
    }
    model.apply_chat_template(template, &chat, true).ok()
}

fn role_str(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

// ---------------------------------------------------------------------
// Tests
//
// Unit tests that exercise the dep-free helpers run in CI. The full
// inference smoke test is gated on the `VOIXTIN_LLAMA_MODEL` env var
// (pointing at a GGUF) so CI machines without a model still pass.
// ---------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::llm::{LlmBackend, LlmChoice};
    use crate::config::resolver::ModelResolver;
    use crate::inference::llm::{GenerationRequest, LlmEvent, Message, SamplingParams};

    #[test]
    fn default_config_has_sane_defaults() {
        let c = LlamaCppConfig::default();
        assert_eq!(c.n_ctx, 4096);
        assert_eq!(c.n_gpu_layers, 0);
        assert_eq!(c.seed, DEFAULT_SEED);
        assert_eq!(c.threads, 0);
    }

    #[test]
    fn role_str_covers_all_roles() {
        assert_eq!(role_str(Role::System), "system");
        assert_eq!(role_str(Role::User), "user");
        assert_eq!(role_str(Role::Assistant), "assistant");
        assert_eq!(role_str(Role::Tool), "tool");
    }

    // ------------------------------------------------------------
    // Prompt fallback path. The chat-template route needs a real
    // model to exercise, but the plain-text fallback is pure text
    // manipulation and worth locking down.
    // ------------------------------------------------------------

    #[test]
    fn flatten_messages_prepends_system_prompt() {
        let req = GenerationRequest {
            messages: vec![Message::user("hello")],
            system_prompt: Some("be brief".into()),
            sampling: SamplingParams::default(),
            max_tokens: None,
            stop: Vec::new(),
            tools: Vec::new(),
        };
        let flat = flatten_messages(&req);
        assert_eq!(flat.len(), 2);
        assert_eq!(flat[0].0, "system");
        assert_eq!(flat[0].1, "be brief");
        assert_eq!(flat[1].0, "user");
        assert_eq!(flat[1].1, "hello");
    }

    #[test]
    fn flatten_messages_without_system_keeps_messages_in_order() {
        let req = GenerationRequest::from_user("hi");
        let flat = flatten_messages(&req);
        assert_eq!(flat.len(), 1);
        assert_eq!(flat[0].0, "user");
        assert_eq!(flat[0].1, "hi");
    }

    #[test]
    fn fallback_prompt_ends_with_assistant_primer() {
        let flat = vec![("user", "what is 2+2?".into())];
        let out = fallback_prompt(&flat);
        assert!(out.ends_with("assistant: "), "got: {out:?}");
        assert!(out.contains("user: what is 2+2?\n"), "got: {out:?}");
    }

    #[test]
    fn fallback_prompt_concatenates_turns_in_order() {
        let flat = vec![
            ("system", "be brief".into()),
            ("user", "hi".into()),
            ("assistant", "hello".into()),
            ("user", "again".into()),
        ];
        let out = fallback_prompt(&flat);
        let expected =
            "system: be brief\nuser: hi\nassistant: hello\nuser: again\nassistant: ";
        assert_eq!(out, expected);
    }

    // ------------------------------------------------------------
    // Sampler chain construction. We can't introspect the chain
    // llama-cpp-2 returns, but these tests pin down that every
    // reasonable combination builds without panicking — including
    // the degenerate "nothing but a terminal" cases where penalty,
    // top-k, and top-p are all disabled, which previously could
    // have left the chain empty.
    // ------------------------------------------------------------

    fn sp(temperature: f32, top_p: f32, top_k: usize, repetition_penalty: f32) -> SamplingParams {
        SamplingParams {
            temperature,
            top_p,
            top_k,
            repetition_penalty,
        }
    }

    #[test]
    fn sampler_builds_with_default_params() {
        let _ = build_sampler(&SamplingParams::default(), 42);
    }

    #[test]
    fn sampler_builds_greedy_when_temperature_zero() {
        let _ = build_sampler(&sp(0.0, 0.9, 40, 1.1), 42);
    }

    #[test]
    fn sampler_builds_greedy_when_temperature_negative() {
        let _ = build_sampler(&sp(-1.0, 0.9, 40, 1.1), 42);
    }

    #[test]
    fn sampler_builds_with_penalties_disabled() {
        let _ = build_sampler(&sp(0.7, 0.9, 40, 1.0), 42);
    }

    #[test]
    fn sampler_builds_with_top_k_disabled() {
        let _ = build_sampler(&sp(0.7, 0.9, 0, 1.1), 42);
    }

    #[test]
    fn sampler_builds_with_top_p_neutral() {
        // top_p == 1.0 is the "don't filter" value — must not push
        // a top_p sampler, but the chain still needs a terminal.
        let _ = build_sampler(&sp(0.7, 1.0, 40, 1.1), 42);
    }

    #[test]
    fn sampler_builds_with_everything_disabled_but_greedy() {
        // temp<=0 + no penalty + no top-k + neutral top-p → pure
        // greedy. Chain must still be non-empty (greedy terminal).
        let _ = build_sampler(&sp(0.0, 1.0, 0, 1.0), 42);
    }

    #[test]
    fn llama_cpp_choice_errors_on_missing_model() {
        // Relative name + empty resolver → no search path hit → clean
        // `model … not found` error instead of a panic.
        let choice = LlmChoice::LlamaCpp {
            model: "does-not-exist.gguf".into(),
            n_ctx: 2048,
            n_gpu_layers: 0,
            seed: DEFAULT_SEED,
            threads: 0,
        };
        let err = choice
            .build(&ModelResolver::empty())
            .err()
            .expect("build should fail when the model is missing");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("not found"),
            "expected 'not found' in error, got: {msg}"
        );
    }

    #[test]
    fn llama_cpp_choice_errors_on_bogus_absolute_path() {
        // Uses the absolute-path branch in ModelResolver — still a
        // clean error, not a panic.
        let bogus =
            std::env::temp_dir().join("voixtin-definitely-not-a-real-model.gguf");
        let choice = LlmChoice::LlamaCpp {
            model: bogus.to_string_lossy().into_owned(),
            n_ctx: 2048,
            n_gpu_layers: 0,
            seed: DEFAULT_SEED,
            threads: 0,
        };
        assert!(choice.build(&ModelResolver::empty()).is_err());
    }

    // Full inference smoke test. Skipped when VOIXTIN_LLAMA_MODEL is
    // not set; a CI machine without a model file still passes. When
    // set, it exercises the end-to-end token + sentence + finish
    // path against a real GGUF.
    #[tokio::test]
    async fn smoke_generate_with_real_model() {
        let path = match std::env::var("VOIXTIN_LLAMA_MODEL") {
            Ok(p) => p,
            Err(_) => return, // No model → nothing to validate.
        };

        let cfg = LlamaCppConfig {
            model_path: PathBuf::from(path),
            n_ctx: 1024,
            n_gpu_layers: 0,
            seed: 42,
            threads: 0,
        };
        let mut engine = match LlamaCppEngine::new(cfg) {
            Ok(e) => e,
            Err(e) => panic!("failed to load real model: {e:#}"),
        };
        let caps = engine.capabilities();
        assert_eq!(caps.backend, "llama.cpp");

        let (tx, mut rx) = mpsc::channel::<LlmEvent>(64);
        let abort = Arc::new(AtomicBool::new(false));
        let req = GenerationRequest::from_user("Say hi in one word.")
            .with_max_tokens(8);
        engine.generate_stream(req, tx, abort).unwrap();

        let mut saw_token = false;
        let mut finish: Option<FinishReason> = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                LlmEvent::Token(_) => saw_token = true,
                LlmEvent::Finished { reason } => {
                    finish = Some(reason);
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_token, "expected at least one token from real model");
        assert!(finish.is_some(), "expected a Finished event");

        // Suppress the unused-import lint when LlmBackend isn't used
        // below (the helper just keeps the `use` block honest).
        let _ = std::mem::size_of::<LlmBackend>();
    }
}
