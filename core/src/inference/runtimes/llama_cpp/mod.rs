#![cfg(feature = "arch-llama-cpp")]
//! llama.cpp backend (via the `llama-cpp-2` crate).
//!
//! Compiled into the binary when the `arch-llama-cpp` Cargo feature is
//! enabled. Provides a real `LlmProvider` on top of the shared
//! `LlamaBackend` singleton: loads a GGUF model, runs inference on a
//! dedicated worker thread that owns the persistent `LlamaContext`,
//! streams decoded tokens back over an `mpsc::Sender<LlmEvent>`.
//!
//! ## Architecture
//!
//! `llama-cpp-2` 0.1.144 does **not** mark `LlamaContext` as `Send`
//! (the struct holds a raw `NonNull<llama_context>` with no
//! `unsafe impl Send`), so the context must live on a single thread
//! for its entire lifetime. Historically the code worked around this
//! by building + dropping the context inside `spawn_blocking` on every
//! turn — which means re-decoding every token of conversation history
//! each time, blowing up turn-2 time-to-first-token.
//!
//! This module instead spawns one dedicated OS worker thread per
//! engine. The thread owns the `Arc<LlamaModel>` + a long-lived
//! `LlamaContext` and services generate requests over a `std::mpsc`
//! channel. On each request the worker:
//!
//! 1. Tokenises the new full prompt (chat-template-aware).
//! 2. Computes the longest common prefix vs. the tokens it has
//!    already decoded into the KV cache.
//! 3. Truncates the KV cache past the divergence point (if any) via
//!    `clear_kv_cache_seq`, and decodes only the suffix.
//! 4. Runs the sampling loop, appending each sampled token to its
//!    "stored" token list so the next request can extend the cache.
//!
//! On a multi-turn chat where the user just appends "…and then what?"
//! the suffix is the few new user tokens + the assistant-primer tail
//! of the chat template — everything else stays in the KV cache.
//!
//! ## Batch sizing
//!
//! `n_batch` is fixed at context construction in llama-cpp-2 (there's
//! no "reconfigure an existing context" API). We pick a large-enough
//! batch up front — `max(DEFAULT_N_BATCH, n_ctx)` — and fail loudly
//! with an `Error` finish reason if a prompt suffix ever exceeds it.
//! For `n_ctx <= DEFAULT_N_BATCH` this is strictly enough because the
//! KV cache itself is bounded by `n_ctx`.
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

// Streaming parser that pulls `<tool_call>{json}</tool_call>` markers
// out of llama.cpp's text output. Lives under this runtime because
// llama.cpp is the only backend that emits tool calls inline in the
// token stream today; graduates to a more central location once a
// second backend needs it.
pub(crate) mod tool_call_parser;
pub(crate) mod think_parser;

use crate::inference::traits::{
    Capabilities, FinishReason, GenerationRequest, LlmEvent, LlmProvider, Role,
    SamplingParams, SentenceAccumulator,
};
use tool_call_parser::{ParsedEvent, ToolCallParser};
use think_parser::{ParsedEvent as ThinkEvent, ThinkParser};
use crate::media::TokenFrame;
use anyhow::{anyhow, Context, Result};
use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc as std_mpsc, Arc, Mutex, OnceLock};
use std::thread;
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
    ///
    /// **Note:** when `n_gpu_layers > 0` AND the crate was built with
    /// a GPU feature (`cuda` / `metal`), the runtime overrides this
    /// to a small value (2) regardless of what's passed. Apple's own
    /// llama-bench scripts use `-t 1` for fully-offloaded runs
    /// because the GPU does the work and CPU threading just adds
    /// contention with the GCD queues Metal uses internally; the
    /// same reasoning applies to CUDA. The user-supplied `threads`
    /// value is honoured for pure-CPU runs only.
    pub threads: i32,
}

/// Sentinel the llama.cpp sampler treats as "pick a seed from the
/// system RNG each run".
pub const DEFAULT_SEED: u32 = 0xFFFF_FFFF;

/// Default `n_batch` / `n_ubatch`. Must be at least as large as the
/// largest prompt suffix we ever decode in one go. For `n_ctx <= this`
/// the inequality holds trivially; if a caller picks a larger `n_ctx`
/// we bump `n_batch` to match so long prompts still work.
const DEFAULT_N_BATCH: u32 = 2048;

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

// ---------------------------------------------------------------------
// Worker-thread protocol
// ---------------------------------------------------------------------

/// A generation command sent to the worker. `Reset` drops the stored
/// token list + clears the KV cache; `Shutdown` breaks the worker loop
/// and lets the thread exit cleanly on engine drop.
enum WorkerCmd {
    Generate {
        request: GenerationRequest,
        tx: mpsc::Sender<LlmEvent>,
        abort: Arc<AtomicBool>,
    },
    Reset,
    Shutdown,
}

/// Real llama.cpp-backed `LlmProvider`. Holds a handle to the worker
/// thread that owns the persistent `LlamaContext`.
pub struct LlamaCppEngine {
    /// Channel to the worker thread. Dropping the engine closes this
    /// channel; the worker observes the hang-up on its next recv and
    /// exits.
    cmd_tx: std_mpsc::Sender<WorkerCmd>,
    /// Worker-thread join handle. Held so we can join on `Drop` for a
    /// clean shutdown instead of leaking the OS thread.
    worker: Option<thread::JoinHandle<()>>,
    /// Cached capabilities. Populated once at engine construction so
    /// `capabilities()` doesn't need to cross the thread boundary.
    capabilities: Capabilities,
    /// Most-recent generation's abort flag. The engine only decodes
    /// one sequence at a time (the worker is single-threaded), so
    /// this always refers to the generation currently in flight (or
    /// the last one to finish, which no longer checks the flag). On
    /// `Drop` we flip it so the worker can bail out of mid-decode
    /// promptly instead of running to natural EOS while the engine
    /// teardown waits on `join()`.
    last_abort: Option<Arc<AtomicBool>>,
    /// Captured worker panic message, if the worker died uncleanly.
    /// Surfaced via subsequent `generate_stream` calls so a panicked
    /// worker doesn't silently become a zombie.
    panic_msg: Arc<Mutex<Option<String>>>,
}

impl LlamaCppEngine {
    /// Load `config.model_path`, spawn the worker thread that owns the
    /// persistent context, and return a handle the pipeline can talk
    /// to. Blocks until the worker has finished building the context
    /// (so a failure here surfaces at construction, not mid-stream).
    pub fn new(config: LlamaCppConfig) -> Result<Self> {
        // Load the model on the calling thread so load errors surface
        // here (rather than getting buried in the worker). The model
        // is `Send + Sync` so we can hand it to the worker once loaded.
        let (model, capabilities) = load_model(&config)?;
        let model = Arc::new(model);

        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (ready_tx, ready_rx) = std_mpsc::sync_channel::<Result<(), String>>(1);
        let panic_msg: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

        let worker_model = Arc::clone(&model);
        let worker_config = config.clone();
        let worker_panic_slot = Arc::clone(&panic_msg);
        let worker = thread::Builder::new()
            .name("voixtin-llama-cpp".into())
            .spawn(move || {
                // `catch_unwind` around the worker body so a panic
                // inside `ctx.decode` or the sampler surfaces via
                // `panic_msg` instead of silently tearing the thread
                // down. Requires `UnwindSafe`, which our owned
                // captures (Arc<LlamaModel>, config, channels) satisfy.
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    worker_main(worker_model, worker_config, cmd_rx, ready_tx);
                }));
                if let Err(panic) = result {
                    let msg = panic
                        .downcast_ref::<&'static str>()
                        .map(|s| s.to_string())
                        .or_else(|| panic.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "(non-string panic payload)".to_string());
                    log::error!("llama.cpp worker panicked: {msg}");
                    if let Ok(mut slot) = worker_panic_slot.lock() {
                        *slot = Some(msg);
                    }
                }
            })
            .context("spawning llama.cpp worker thread")?;

        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                // Worker failed to build the context — join it and
                // bubble the error.
                let _ = worker.join();
                return Err(anyhow!("llama.cpp worker init failed: {e}"));
            }
            Err(_) => {
                // Channel closed without sending — worker panicked
                // before handshake. Prefer the captured panic message
                // over the generic "panicked during init" text.
                let _ = worker.join();
                let captured = panic_msg
                    .lock()
                    .ok()
                    .and_then(|g| g.clone())
                    .unwrap_or_else(|| "(no panic message captured)".into());
                return Err(anyhow!(
                    "llama.cpp worker panicked during init: {captured}"
                ));
            }
        }

        let engine = Self {
            cmd_tx,
            worker: Some(worker),
            capabilities,
            last_abort: None,
            panic_msg,
        };

        // Pre-warm the worker with a throwaway generation so the
        // first real turn doesn't pay the per-generation context /
        // sampler / KV-cache init cost. This also confirms the
        // worker can round-trip a Generate end-to-end before we
        // return — if llama.cpp is going to fail, better to fail
        // here than on the user's first utterance.
        engine.warmup();

        Ok(engine)
    }

    /// Run a tiny end-to-end generation to pay the lazy-init cost.
    /// The output is discarded; we drain the event stream until we
    /// see a `Finished` so we know the worker is idle again before
    /// handing the engine back to the caller.
    ///
    /// Drain runs on a dedicated OS thread so the caller doesn't need
    /// to be outside a tokio runtime. We can't `block_on` here — the
    /// talking_demo is already inside a `current_thread` runtime when
    /// this constructor fires, and building a second runtime inside
    /// an existing one panics with "Cannot start a runtime from
    /// within a runtime." Using `blocking_recv` from a non-runtime OS
    /// thread sidesteps that entirely.
    fn warmup(&self) {
        let warmup_started = std::time::Instant::now();
        let (tx, rx) = tokio::sync::mpsc::channel::<LlmEvent>(16);
        let abort = Arc::new(AtomicBool::new(false));
        let request = GenerationRequest::from_user("Hi").with_max_tokens(1);
        if self
            .cmd_tx
            .send(WorkerCmd::Generate {
                request,
                tx,
                abort,
            })
            .is_err()
        {
            log::warn!(
                "llama.cpp: warmup send failed (worker already exited, first real turn will retry)"
            );
            return;
        }

        // Drain events on a non-runtime OS thread. `blocking_recv` is
        // designed for sync-from-async bridging and panics only if
        // the caller is inside a tokio execution context — a plain
        // std::thread is neither, so it just works.
        let drain_handle = std::thread::Builder::new()
            .name("voixtin-llama-cpp-warmup-drain".into())
            .spawn(move || {
                let mut rx = rx;
                while let Some(ev) = rx.blocking_recv() {
                    if matches!(ev, LlmEvent::Finished { .. }) {
                        break;
                    }
                }
            });
        match drain_handle {
            Ok(h) => {
                // Best-effort join. If the drain thread panics we'd
                // rather log and continue than poison engine init.
                if let Err(e) = h.join() {
                    log::warn!("llama.cpp: warmup drain thread panicked: {e:?}");
                }
            }
            Err(e) => {
                log::warn!("llama.cpp: warmup drain thread spawn failed: {e}");
                return;
            }
        }

        // After warmup, clear the KV-cache so the first real turn
        // doesn't carry "Hi / warmup-response" as conversational
        // history.
        let _ = self.cmd_tx.send(WorkerCmd::Reset);
        log::info!(
            "llama.cpp: warmup complete ({} ms)",
            warmup_started.elapsed().as_millis()
        );
    }
}

impl Drop for LlamaCppEngine {
    fn drop(&mut self) {
        // Raise the in-flight generation's abort flag (if any) so the
        // worker exits mid-decode instead of running to natural EOS.
        // Without this, `join()` below can block for seconds while a
        // long reply finishes streaming.
        if let Some(abort) = &self.last_abort {
            abort.store(true, Ordering::SeqCst);
        }
        let _ = self.cmd_tx.send(WorkerCmd::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl LlmProvider for LlamaCppEngine {
    fn capabilities(&self) -> Capabilities {
        self.capabilities.clone()
    }

    fn generate_stream(
        &mut self,
        request: GenerationRequest,
        tx: mpsc::Sender<LlmEvent>,
        abort_signal: Arc<AtomicBool>,
    ) -> Result<()> {
        // Cache the abort flag so `Drop` can raise it if teardown
        // happens mid-generation. Stale flags (prior calls' flags)
        // are overwritten, which is fine — the worker processes one
        // Generate at a time.
        self.last_abort = Some(Arc::clone(&abort_signal));
        self.cmd_tx
            .send(WorkerCmd::Generate {
                request,
                tx,
                abort: abort_signal,
            })
            .map_err(|_| {
                // If the worker died with a captured panic message,
                // surface it so the caller knows *why* the worker is
                // gone instead of a generic "exited".
                let captured = self
                    .panic_msg
                    .lock()
                    .ok()
                    .and_then(|g| g.clone());
                match captured {
                    Some(msg) => anyhow!("llama.cpp worker thread panicked: {msg}"),
                    None => anyhow!("llama.cpp worker thread has exited"),
                }
            })?;
        Ok(())
    }

    fn reset_conversation(&mut self) {
        // Best-effort: if the worker is gone the next generate_stream
        // will surface the real error. Nothing here warrants a panic.
        let _ = self.cmd_tx.send(WorkerCmd::Reset);
    }

    fn prime(&mut self, request: GenerationRequest) -> Result<()> {
        // Run a synthetic generation with the real system prompt +
        // tools, drain to Finished, and CRUCIALLY do NOT clear the KV
        // cache afterwards. That leaves the expensive prompt prefix
        // decoded and cached so the first real turn's LCP match skips
        // re-decoding it. On CPU with a 4B model + 900-token prompt
        // this is the difference between 12 s to first token and <1 s.
        //
        // Priming runs on a std thread with `blocking_recv` for the
        // same reason as the base `warmup`: the caller may already be
        // inside a tokio runtime and can't `block_on` another one.
        let started = std::time::Instant::now();
        let (tx, rx) = tokio::sync::mpsc::channel::<LlmEvent>(16);
        let abort = Arc::new(AtomicBool::new(false));
        // Force max_tokens=1 so we only need one sample iteration
        // after prompt decode — whatever the model would say is
        // discarded.
        let prime_request = GenerationRequest {
            max_tokens: Some(1),
            ..request
        };
        let tokens_total = prime_request.messages.len();

        self.cmd_tx
            .send(WorkerCmd::Generate {
                request: prime_request,
                tx,
                abort,
            })
            .map_err(|e| {
                anyhow!("llama.cpp worker hung up before prime request: {e}")
            })?;

        let drain_handle = std::thread::Builder::new()
            .name("voixtin-llama-cpp-prime-drain".into())
            .spawn(move || {
                let mut rx = rx;
                while let Some(ev) = rx.blocking_recv() {
                    if matches!(ev, LlmEvent::Finished { .. }) {
                        break;
                    }
                }
            });
        match drain_handle {
            Ok(h) => {
                if let Err(e) = h.join() {
                    log::warn!(
                        "llama.cpp: prime drain thread panicked: {e:?} \
                         (first real turn will pay cold-prefix cost)"
                    );
                }
            }
            Err(e) => {
                return Err(anyhow!(
                    "llama.cpp: prime drain thread spawn failed: {e}"
                ));
            }
        }

        // No Reset here — the whole point is to keep the KV cache
        // warm with the system + tools prefix.
        log::info!(
            "llama.cpp: KV cache primed with {} message(s) in {} ms \
             (first turn's LCP match will skip the prefix)",
            tokens_total,
            started.elapsed().as_millis()
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------
// Model loading (runs on the caller's thread, before the worker spawns)
// ---------------------------------------------------------------------

fn load_model(config: &LlamaCppConfig) -> Result<(LlamaModel, Capabilities)> {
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

    let capabilities = Capabilities {
        backend: "llama.cpp",
        model_name,
        context_length: config.n_ctx as usize,
        device,
        // V2: streaming `<tool_call>{json}</tool_call>` markers are
        // parsed out via `tool_call_parser` and surfaced as
        // `LlmEvent::ToolCall`. Whether the model actually emits
        // markers depends on its training — set this true for any
        // build of the backend; downstream code that cares about
        // emit-rate is on the model, not the runtime.
        supports_tools: true,
    };

    Ok((model, capabilities))
}

// ---------------------------------------------------------------------
// Worker thread
// ---------------------------------------------------------------------

/// Worker-thread entry point. Builds the persistent `LlamaContext`
/// (borrowing from `model`, both of which live on this thread's stack
/// for the full lifetime of the worker), signals readiness, then
/// services commands until the channel closes or `Shutdown` arrives.
fn worker_main(
    model: Arc<LlamaModel>,
    config: LlamaCppConfig,
    cmd_rx: std_mpsc::Receiver<WorkerCmd>,
    ready_tx: std_mpsc::SyncSender<Result<(), String>>,
) {
    // Build the context. `n_batch` must be large enough to fit every
    // prompt-suffix we'll ever decode in one go. With KV reuse, the
    // suffix is bounded by `n_ctx`, so `max(DEFAULT_N_BATCH, n_ctx)`
    // is always sufficient. `n_ctx == 0` is "use the model default";
    // in that case we still start from `DEFAULT_N_BATCH`, and llama.cpp
    // internally caps `n_batch` against the real `n_ctx` anyway.
    let n_batch = config.n_ctx.max(DEFAULT_N_BATCH);

    let backend_guard = match backend().and_then(|m| {
        m.lock()
            .map_err(|_| anyhow!("backend mutex poisoned"))
    }) {
        Ok(g) => g,
        Err(e) => {
            let _ = ready_tx.send(Err(format!("{e:#}")));
            return;
        }
    };

    let mut ctx_params = LlamaContextParams::default()
        .with_n_batch(n_batch)
        .with_n_ubatch(n_batch);
    if let Some(n_ctx) = NonZeroU32::new(config.n_ctx) {
        ctx_params = ctx_params.with_n_ctx(Some(n_ctx));
    }

    // GPU-offload perf knobs. Two tiers based on backend maturity:
    //
    // * `cuda` + `metal` — well-tested at flash-attention + KV-cache
    //   quantization. We turn on flash_attn + Q8_0 K/V + cap
    //   n_threads to 2.
    // * `vulkan` + `rocm` — get n_gpu_layers offload but stay on
    //   default flash-attn / KV-cache settings. llama.cpp's Vulkan
    //   FA support is recent and ROCm coverage varies; conservative
    //   defaults avoid regressions for the smaller user base on
    //   those backends. Revisit when there's evidence the kernels
    //   are stable.
    //
    // For pure-CPU runs (`n_gpu_layers == 0` OR the crate built
    // without any GPU feature) we leave all of this at llama.cpp's
    // defaults and honour `config.threads` as-is.
    let cuda_or_metal_active = config.n_gpu_layers > 0
        && cfg!(any(feature = "cuda", feature = "metal"));
    if cuda_or_metal_active {
        // 1 = `LLAMA_FLASH_ATTN_TYPE_ENABLED` from
        // `llama_cpp_sys_2::llama_flash_attn_type`. Hard-coding the
        // value avoids pulling `llama-cpp-sys-2` into voixtin-core's
        // direct deps just for one constant. Other valid values:
        // -1 = AUTO (let llama.cpp decide), 0 = DISABLED.
        const LLAMA_FLASH_ATTN_ENABLED: std::os::raw::c_int = 1;
        ctx_params = ctx_params
            .with_flash_attention_policy(LLAMA_FLASH_ATTN_ENABLED)
            .with_type_k(KvCacheType::Q8_0)
            .with_type_v(KvCacheType::Q8_0)
            .with_n_threads(2)
            .with_n_threads_batch(2);
        log::info!(
            "llama.cpp: GPU offload active (n_gpu_layers={}); flash_attn=ON, \
             KV cache=Q8_0, n_threads=2",
            config.n_gpu_layers,
        );
    } else if config.n_gpu_layers > 0 {
        // Vulkan / ROCm path — still GPU-accelerated but with stock
        // flash-attn / KV-cache config. n_threads stays at the user
        // value (default 0 = llama.cpp picks based on host CPU).
        if config.threads > 0 {
            ctx_params = ctx_params
                .with_n_threads(config.threads)
                .with_n_threads_batch(config.threads);
        }
        log::info!(
            "llama.cpp: GPU offload active (n_gpu_layers={}, vulkan/rocm path); \
             flash_attn + KV-cache quant left at defaults",
            config.n_gpu_layers,
        );
    } else if config.threads > 0 {
        ctx_params = ctx_params
            .with_n_threads(config.threads)
            .with_n_threads_batch(config.threads);
    }

    let ctx_result = model.new_context(&backend_guard, ctx_params);
    drop(backend_guard);

    let mut ctx = match ctx_result {
        Ok(c) => c,
        Err(e) => {
            let _ = ready_tx.send(Err(format!("allocating llama context: {e}")));
            return;
        }
    };

    if ready_tx.send(Ok(())).is_err() {
        // Engine was dropped before init finished — nothing to serve.
        return;
    }

    // Tokens currently represented in the KV cache, in order. Starts
    // empty; grows as we decode prompt + sampled tokens; shrinks on
    // KV truncation or `Reset`.
    let mut stored: Vec<LlamaToken> = Vec::new();

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            WorkerCmd::Generate { request, tx, abort } => {
                let reason =
                    run_inference(&model, &config, &mut ctx, &mut stored, &request, &tx, &abort);
                // Best-effort finish event. If the receiver has hung up
                // the send simply drops.
                let _ = tx.blocking_send(LlmEvent::Finished { reason });
            }
            WorkerCmd::Reset => {
                ctx.clear_kv_cache();
                stored.clear();
            }
            WorkerCmd::Shutdown => return,
        }
    }
}

// ---------------------------------------------------------------------
// Inference body
//
// Returns the `FinishReason` the caller should publish. Any backend
// error maps to `FinishReason::Error` so a single bad turn never
// poisons the worker (we never bubble panics out of the worker loop,
// either — `run_inference` catches anyhow errors; llama-cpp-2 itself
// doesn't panic on normal failure paths).
// ---------------------------------------------------------------------

fn run_inference(
    model: &LlamaModel,
    config: &LlamaCppConfig,
    ctx: &mut LlamaContext<'_>,
    stored: &mut Vec<LlamaToken>,
    request: &GenerationRequest,
    tx: &mpsc::Sender<LlmEvent>,
    abort: &AtomicBool,
) -> FinishReason {
    match inference_body(model, config, ctx, stored, request, tx, abort) {
        Ok(r) => r,
        Err(e) => FinishReason::Error(format!("{e:#}")),
    }
}

fn inference_body(
    model: &LlamaModel,
    config: &LlamaCppConfig,
    ctx: &mut LlamaContext<'_>,
    stored: &mut Vec<LlamaToken>,
    request: &GenerationRequest,
    tx: &mpsc::Sender<LlmEvent>,
    abort: &AtomicBool,
) -> Result<FinishReason> {
    let turn_started_at = std::time::Instant::now();

    // --- 1. Build + tokenise the new prompt.
    let prompt = build_prompt(model, request);
    let add_bos = if used_chat_template(model) {
        AddBos::Never
    } else {
        AddBos::Always
    };
    let new_tokens = model
        .str_to_token(&prompt, add_bos)
        .context("tokenising prompt")?;

    if new_tokens.is_empty() {
        tracing::debug!("llama: empty prompt tokenisation; returning EndOfStream");
        return Ok(FinishReason::EndOfStream);
    }

    // --- 2. Find the longest prefix shared with what's already in the
    // KV cache. Anything past `lcp` in `stored` is stale and must be
    // evicted before we decode the new suffix.
    let lcp = longest_common_prefix(stored, &new_tokens);

    // --- 3. Evict stale KV entries (if any) and re-sync `stored`.
    if lcp < stored.len() {
        // `clear_kv_cache_seq(Some(0), Some(lcp as u32), None)` removes
        // positions `[lcp, +inf)` from sequence 0 — the only sequence
        // we ever write to.
        ctx.clear_kv_cache_seq(Some(0), Some(lcp as u32), None)
            .map_err(|e| anyhow!("truncating KV cache to {lcp}: {e}"))?;
        stored.truncate(lcp);
    }

    // --- 4. Decode the new suffix. If `lcp == new_tokens.len()` the
    // suffix is empty — the whole prompt is already cached. We still
    // need logits on the last cached token to sample from, which we
    // get by decoding a zero-length "batch" of nothing... except
    // llama-cpp-2 won't let us. Instead, roll back one token and
    // re-decode it with logits requested. (Common for turn 2 when
    // the caller hands us the exact same prompt, which is rare but
    // worth handling cleanly.)
    let suffix_start = if lcp == new_tokens.len() && lcp > 0 {
        let rollback = lcp - 1;
        ctx.clear_kv_cache_seq(Some(0), Some(rollback as u32), None)
            .map_err(|e| anyhow!("truncating KV cache for logits rollback: {e}"))?;
        stored.truncate(rollback);
        rollback
    } else {
        lcp
    };
    let suffix = &new_tokens[suffix_start..];

    let n_batch_cap = ctx.n_batch() as usize;
    if suffix.len() > n_batch_cap {
        return Ok(FinishReason::Error(format!(
            "prompt suffix ({} tokens) exceeds n_batch ({}); increase LlamaCppConfig.n_ctx or \
             reset_conversation before a larger prompt",
            suffix.len(),
            n_batch_cap,
        )));
    }

    let mut batch = LlamaBatch::new(n_batch_cap.max(1), 1);
    let last_suffix_idx = suffix.len() - 1;
    for (i, tok) in suffix.iter().enumerate() {
        let pos = (suffix_start + i) as i32;
        batch
            .add(*tok, pos, &[0], i == last_suffix_idx)
            .context("adding prompt token to batch")?;
    }
    ctx.decode(&mut batch).context("decoding prompt")?;
    stored.extend_from_slice(suffix);

    let prompt_ready_at = std::time::Instant::now();
    // Promote to info so users see this during long prompt decodes —
    // cold first turns with a large tools block can spend 5-15 s here
    // on CPU, and without any visible progress the user tends to
    // think the bot is stuck and barges in, aborting the turn before
    // any token comes out.
    tracing::info!(
        prompt_new = suffix.len(),
        prompt_reused = lcp,
        prompt_total = new_tokens.len(),
        ms = prompt_ready_at.duration_since(turn_started_at).as_millis() as u64,
        "llama: prompt decoded — starting sampling"
    );

    // Surface KV reuse numbers to the pipeline for TurnMetrics.
    // Use `try_send` (not `blocking_send`) deliberately: this std-thread
    // worker must never park on a telemetry-only event. Field-observed
    // regression: the blocking variant interacted with downstream
    // scheduling so that the first TTS sentence of each turn was cut
    // to ~100 ms in the demo. `try_send` can drop the metric when the
    // channel is full, which is acceptable — the user hears a number
    // missing from a turn's metrics, not a corrupted audio stream.
    let _ = tx.try_send(LlmEvent::PromptProcessed {
        reused_tokens: suffix_start,
        new_tokens: suffix.len(),
    });

    // --- 5. Build the sampler chain.
    let mut sampler = build_sampler(&request.sampling, config.seed);

    // --- 6. Loop: sample → decode bytes → stream → re-feed.
    let max_tokens = request.max_tokens.unwrap_or(usize::MAX);
    let mut acc = SentenceAccumulator::new();
    let mut decoder = encoding_rs::UTF_8.new_decoder();
    // Tool-call marker parser — pulls `<tool_call>{json}</tool_call>`
    // structures out of the inline text stream and turns them into
    // `LlmEvent::ToolCall` events. Plain text (including the surrounding
    // chat-template scaffolding) flows through unchanged. See
    // [`tool_call_parser`] for the contract.
    let mut tc_parser = ToolCallParser::new();
    // Reasoning-block splitter. Runs BEFORE the tool-call parser:
    // text inside `<think>...</think>` becomes `ThinkingDelta`
    // events (UI-only — TTS skips them, sentence accumulator
    // never sees them, tool-call parser never sees them).
    // Everything outside reasoning blocks flows into the
    // tool-call parser as before. Active regardless of
    // `request.enable_thinking` — when suppression is on the
    // model usually doesn't emit `<think>` blocks, but a
    // misbehaving model would otherwise leak reasoning into
    // TTS; this catches that case too.
    let mut think_parser = ThinkParser::new();
    // `n_cur` is the absolute KV-cache position of the NEXT token to
    // be decoded. After step 4 we've written positions `[0, stored.len())`.
    let mut n_cur: i32 = stored.len() as i32;
    let mut emitted: usize = 0;
    let mut first_token_at: Option<std::time::Instant> = None;

    // Helper: forward a batch of `ParsedEvent`s (already through
    // tool-call parsing) out to the consumer.
    // Returns `Err(())` if the consumer hung up (forces the outer
    // loop to break with EndOfStream so the worker stays consistent).
    let forward_tc_events =
        |events: Vec<ParsedEvent>,
         tx: &mpsc::Sender<LlmEvent>,
         acc: &mut SentenceAccumulator,
         first_token_at: &mut Option<std::time::Instant>|
         -> Result<(), ()> {
            for ev in events {
                match ev {
                    ParsedEvent::Text(text) => {
                        if text.is_empty() {
                            continue;
                        }
                        if first_token_at.is_none() {
                            *first_token_at = Some(std::time::Instant::now());
                        }
                        if tx
                            .blocking_send(LlmEvent::Token(TokenFrame::now(text.clone())))
                            .is_err()
                        {
                            return Err(());
                        }
                        if let Some(sentence) = acc.push(&text) {
                            let _ = tx.blocking_send(LlmEvent::SentenceBoundary(
                                TokenFrame::now(sentence),
                            ));
                        }
                    }
                    ParsedEvent::ToolCall(call) => {
                        // Tool calls are pipeline events, not
                        // TTS-bound text — they must NOT pass
                        // through the sentence accumulator. Forward
                        // as-is; the caller's dispatcher routes
                        // them to the configured backend.
                        if tx.blocking_send(LlmEvent::ToolCall(call)).is_err() {
                            return Err(());
                        }
                    }
                }
            }
            Ok(())
        };

    // Helper: pipe a batch of `ThinkEvent`s through the
    // tool-call parser (for Answer text) or emit them directly as
    // `ThinkingDelta` (for Reasoning text). Reasoning content
    // bypasses the sentence accumulator AND the tool-call parser.
    let forward_think_events =
        |events: Vec<ThinkEvent>,
         tc_parser: &mut ToolCallParser,
         tx: &mpsc::Sender<LlmEvent>,
         acc: &mut SentenceAccumulator,
         first_token_at: &mut Option<std::time::Instant>|
         -> Result<(), ()> {
            for ev in events {
                match ev {
                    ThinkEvent::Reasoning(text) => {
                        if text.is_empty() {
                            continue;
                        }
                        if first_token_at.is_none() {
                            *first_token_at = Some(std::time::Instant::now());
                        }
                        if tx
                            .blocking_send(LlmEvent::ThinkingDelta(TokenFrame::now(text)))
                            .is_err()
                        {
                            return Err(());
                        }
                    }
                    ThinkEvent::Answer(text) => {
                        let tc_events = tc_parser.push(&text);
                        forward_tc_events(tc_events, tx, acc, first_token_at)?;
                    }
                }
            }
            Ok(())
        };

    let finish_reason = loop {
        if abort.load(Ordering::Relaxed) {
            break FinishReason::Aborted;
        }
        if emitted >= max_tokens {
            // Drain any text held back by the parsers before
            // returning so it isn't lost. Order: think_parser
            // first (its output feeds the tc_parser), then
            // tc_parser, then sentence accumulator.
            let think_tail = think_parser.flush();
            let _ = forward_think_events(
                think_tail,
                &mut tc_parser,
                tx,
                &mut acc,
                &mut first_token_at,
            );
            let tc_tail = tc_parser.flush();
            let _ = forward_tc_events(tc_tail, tx, &mut acc, &mut first_token_at);
            if let Some(tail) = acc.flush() {
                let _ = tx.blocking_send(LlmEvent::SentenceBoundary(TokenFrame::now(tail)));
            }
            break if tc_parser.had_tool_calls() {
                FinishReason::ToolCall
            } else {
                FinishReason::MaxTokens
            };
        }

        let token = sampler.sample(ctx, batch.n_tokens() - 1);
        sampler.accept(token);

        if model.is_eog_token(token) {
            // Drain held-back text from both parsers + the sentence
            // accumulator before returning.
            let think_tail = think_parser.flush();
            let _ = forward_think_events(
                think_tail,
                &mut tc_parser,
                tx,
                &mut acc,
                &mut first_token_at,
            );
            let tc_tail = tc_parser.flush();
            let _ = forward_tc_events(tc_tail, tx, &mut acc, &mut first_token_at);
            if let Some(tail) = acc.flush() {
                let _ = tx.blocking_send(LlmEvent::SentenceBoundary(TokenFrame::now(tail)));
            }
            break if tc_parser.had_tool_calls() {
                // The model paused for a tool call. Caller dispatches,
                // then re-launches with continuation messages — same
                // contract as `LlmEvent::ToolCall` followed by
                // `Finished { reason: ToolCall }` documented in the
                // provider trait.
                FinishReason::ToolCall
            } else {
                FinishReason::EndOfStream
            };
        }

        let piece = match model.token_to_piece(token, &mut decoder, false, None) {
            Ok(s) => s,
            Err(e) => {
                break FinishReason::Error(format!("token decode: {e}"));
            }
        };

        if !piece.is_empty() {
            // Two-stage parsing on each piece:
            //   1. think_parser splits Reasoning vs Answer chunks.
            //      Reasoning emits as ThinkingDelta directly, never
            //      reaching the tool-call parser or sentence
            //      accumulator. Answer chunks pass through to (2).
            //   2. tc_parser pulls `<tool_call>{...}</tool_call>`
            //      markers out of Answer text; the rest emits as
            //      Token events + sentence-boundary events.
            let think_events = think_parser.push(&piece);
            if forward_think_events(
                think_events,
                &mut tc_parser,
                tx,
                &mut acc,
                &mut first_token_at,
            )
            .is_err()
            {
                // Consumer hung up. Same exit path as the original
                // `LlmEvent::Token` failure — the context is still
                // consistent because the sampled token has been
                // accepted but not yet decoded into the KV cache.
                break FinishReason::EndOfStream;
            }
        }
        emitted += 1;

        // Re-feed the sampled token to grow the KV-cache, then record
        // it in `stored` so the next request can re-use it.
        batch.clear();
        batch
            .add(token, n_cur, &[0], true)
            .context("adding sampled token to batch")?;
        ctx.decode(&mut batch).context("decoding sampled token")?;
        stored.push(token);
        n_cur += 1;
    };

    let turn_ms = turn_started_at.elapsed().as_millis() as u64;
    let ttft_ms = first_token_at
        .map(|t| t.duration_since(prompt_ready_at).as_millis() as u64);
    tracing::info!(
        tokens = emitted,
        ttft_ms = ttft_ms.map_or(-1_i64, |v| v as i64),
        total_ms = turn_ms,
        reason = ?finish_reason,
        "llama: turn finished"
    );
    Ok(finish_reason)
}

// ---------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------

/// Longest common prefix length between two slices of `PartialEq` items.
/// Hoisted so it can be unit-tested without a model.
fn longest_common_prefix<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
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

    let mut prompt = if let Ok(template) = model.chat_template(None) {
        match render_with_template(model, &template, &flat) {
            Some(rendered) => rendered,
            None => fallback_prompt(&flat),
        }
    } else {
        fallback_prompt(&flat)
    };

    // Thinking-mode suppression. When the caller has thinking
    // disabled (the default; see
    // `GenerationRequest::enable_thinking`), append an empty
    // `<think></think>` block after the chat-template-rendered
    // assistant turn. Reasoning-capable models (Qwen3 family etc.)
    // interpret this as "thinking already happened, skip ahead to
    // the answer" and emit no `<think>` block themselves —
    // eliminating the multi-second reasoning-time latency.
    //
    // Models without thinking-mode treat the marker as part of the
    // assistant prefix and continue from there; the leading newline
    // is conventional in their chat templates and harmless.
    //
    // The suppression marker is appended only when the rendered
    // prompt ends in an assistant turn (i.e. add_generation_prompt
    // was honoured). Templates that don't include the assistant
    // generation prefix wouldn't benefit from this anyway.
    if !request.enable_thinking {
        prompt.push_str("<think>\n\n</think>\n\n");
    }

    prompt
}

/// Flatten a request into an ordered `(role, content)` list, with the
/// optional system prompt pushed to the front.
///
/// For assistant messages that carry `tool_calls`, the calls are
/// appended to the content as JSON-shaped `<tool_call>{...}</tool_call>`
/// markers. This is the lowest-common-denominator encoding for chat
/// templates that don't support structured tool_calls fields directly
/// (every chat template we use today is in that bucket — none of the
/// llama-cpp template paths thread tool_calls through). The marker
/// shape matches what Hermes-2/3 and Llama-3.1+ use natively, so the
/// model recognises it. For models that don't natively understand the
/// markers, they degrade to plain text the model can still read.
///
/// Empty assistant content with tool_calls is rendered as just the
/// markers (no leading newline) — matches the convention where an
/// assistant turn that responds *only* through tool calls has no
/// free-text reply.
fn flatten_messages(request: &GenerationRequest) -> Vec<(&'static str, String)> {
    let mut flat: Vec<(&'static str, String)> = Vec::with_capacity(request.messages.len() + 1);

    // Build the effective system message. llama.cpp's
    // `apply_chat_template` C API doesn't accept a `tools` parameter,
    // so even though `request.tools` lists every available function the
    // model never sees them via the template's normal path. We work
    // around this by manually injecting a Hermes/Qwen-shaped tools
    // section into the system message — this is the format Qwen3,
    // Qwen2.5, Hermes-3, and Llama-3.1+ models are trained to expect.
    // For models trained on a different format the section is harmless
    // free-form text the model can still read.
    let tools_section = if request.tools.is_empty() {
        None
    } else {
        Some(render_tools_section(&request.tools))
    };
    let effective_system = match (request.system_prompt.as_ref(), tools_section.as_ref()) {
        (None, None) => None,
        (Some(s), None) => Some(s.clone()),
        (None, Some(t)) => Some(t.clone()),
        (Some(s), Some(t)) => Some(format!("{s}\n\n{t}")),
    };
    if let Some(sys) = effective_system {
        flat.push(("system", sys));
    }

    for m in &request.messages {
        let content = if m.role == Role::Assistant && !m.tool_calls.is_empty() {
            render_assistant_with_tool_calls(&m.content, &m.tool_calls)
        } else {
            m.content.clone()
        };
        flat.push((role_str(m.role), content));
    }
    flat
}

/// Render the `request.tools` list into the Hermes/Qwen-shaped
/// `<tools>...</tools>` system-message section. This is what
/// Qwen2.5/3 and Hermes models are trained to produce `<tool_call>`
/// markers in response to.
///
/// Each tool becomes one JSON line inside the `<tools>` block:
/// `{"name": "...", "description": "...", "parameters": {<schema>}}`.
/// The trailing prose tells the model the response format.
///
/// Note we don't go through any chat template here — this is raw text
/// that the per-template renderer treats as the system message.
fn render_tools_section(tools: &[crate::inference::traits::ToolDef]) -> String {
    let mut out = String::from(
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>",
    );
    for t in tools {
        // Parse parameters_schema as JSON so we can re-embed it as a
        // proper JSON value (not a quoted string). If the schema isn't
        // valid JSON, fall back to an empty object — the LLM will see
        // a usable signature minus the param hints.
        let parameters: serde_json::Value = serde_json::from_str(&t.parameters_schema)
            .unwrap_or_else(|_| {
                tracing::warn!(
                    tool = %t.name,
                    "parameters_schema is not valid JSON; rendering with empty parameters"
                );
                serde_json::Value::Object(serde_json::Map::new())
            });
        let entry = serde_json::json!({
            "name": t.name,
            "description": t.description,
            "parameters": parameters,
        });
        out.push('\n');
        // Compact JSON — the model just needs the structure, not pretty
        // print. Saves tokens.
        out.push_str(&serde_json::to_string(&entry).unwrap_or_default());
    }
    out.push_str(
        "\n</tools>\n\n\
         For each function call, return a json object with function name and arguments \
         within <tool_call></tool_call> XML tags:\n\
         <tool_call>\n\
         {\"name\": <function-name>, \"arguments\": <args-json-object>}\n\
         </tool_call>",
    );
    out
}

/// Render an assistant message's free-text content + its tool_calls
/// into a single string the chat template will pass through. Format:
///
/// ```text
/// <free text, if any>
/// <tool_call>{"name":"<name>","arguments":<arguments>}</tool_call>
/// <tool_call>{...}</tool_call>
/// ```
///
/// `arguments` is inlined verbatim because it's already a JSON-encoded
/// string (per `ToolCall::arguments` docs). If a backend ever produces
/// non-JSON arguments the marker still parses as text — the model just
/// sees the raw string.
fn render_assistant_with_tool_calls(text: &str, calls: &[crate::inference::traits::ToolCall]) -> String {
    let mut out = String::with_capacity(text.len() + calls.len() * 64);
    out.push_str(text);
    for call in calls {
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str("<tool_call>{\"name\":\"");
        // Escape only what the tool_call marker structurally needs: name
        // is a bare JSON string. Names containing quotes or backslashes
        // are pathological and not produced by any spec-conforming tool
        // schema, but escape them anyway so the marker stays parseable.
        for c in call.name.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                _ => out.push(c),
            }
        }
        out.push_str("\",\"arguments\":");
        // The contract (`ToolCall::arguments` docs) is that this field
        // is already JSON-encoded — typically an object literal. Inline
        // verbatim when the first non-whitespace char looks like a
        // JSON container; otherwise wrap it as an escaped JSON string
        // so the surrounding marker stays structurally parseable. This
        // is a cheap guardrail against backends that accidentally emit
        // bare strings or malformed payloads; the model still sees the
        // content, just inside a string literal rather than breaking
        // the marker.
        let args_trim = call.arguments.trim_start();
        let first = args_trim.chars().next();
        if matches!(first, Some('{' | '[')) {
            out.push_str(&call.arguments);
        } else {
            out.push('"');
            for c in call.arguments.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    _ => out.push(c),
                }
            }
            out.push('"');
        }
        out.push_str("}</tool_call>");
    }
    out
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
    use crate::inference::traits::{GenerationRequest, LlmEvent, Message, SamplingParams};
    use crate::settings::llm::{LlmBackend, LlmSettings};
    use crate::settings::models::ModelsSettings;
    use crate::settings::resolver::ModelResolver;
    use std::path::PathBuf;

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
    // `longest_common_prefix` — the KV-reuse pivot. Keep this well
    // covered because an off-by-one here silently corrupts cached
    // context and yields gibberish on turn 2.
    // ------------------------------------------------------------

    #[test]
    fn lcp_empty_slices() {
        let a: [i32; 0] = [];
        let b: [i32; 0] = [];
        assert_eq!(longest_common_prefix(&a, &b), 0);
    }

    #[test]
    fn lcp_one_empty() {
        assert_eq!(longest_common_prefix::<i32>(&[], &[1, 2, 3]), 0);
        assert_eq!(longest_common_prefix::<i32>(&[1, 2, 3], &[]), 0);
    }

    #[test]
    fn lcp_identical() {
        assert_eq!(longest_common_prefix(&[1, 2, 3], &[1, 2, 3]), 3);
    }

    #[test]
    fn lcp_strict_extension() {
        assert_eq!(longest_common_prefix(&[1, 2, 3], &[1, 2, 3, 4, 5]), 3);
        assert_eq!(longest_common_prefix(&[1, 2, 3, 4, 5], &[1, 2, 3]), 3);
    }

    #[test]
    fn lcp_divergence_midway() {
        assert_eq!(longest_common_prefix(&[1, 2, 3, 4], &[1, 2, 9, 4]), 2);
    }

    #[test]
    fn lcp_no_common_prefix() {
        assert_eq!(longest_common_prefix(&[7, 2, 3], &[1, 2, 3]), 0);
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
            enable_thinking: false,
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
    fn flatten_messages_injects_tools_section_into_system_message() {
        // Regression: llama.cpp's `apply_chat_template` doesn't accept
        // a tools parameter, so the pipeline has to fold tools into
        // the system message manually. Without this, the model never
        // sees any tool definitions even when `request.tools` is
        // populated — symptom: bot says "I can't access files" even
        // with MCP fully wired.
        use crate::inference::traits::ToolDef;
        let req = GenerationRequest {
            messages: vec![Message::user("list files")],
            system_prompt: Some("be concise".into()),
            sampling: SamplingParams::default(),
            max_tokens: None,
            stop: Vec::new(),
            tools: vec![
                ToolDef {
                    name: "list_directory".into(),
                    description: "List files in a directory.".into(),
                    parameters_schema: r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}"#.into(),
                },
                ToolDef {
                    name: "read_file".into(),
                    description: "Read the contents of a text file.".into(),
                    parameters_schema: r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}"#.into(),
                },
            ],
            enable_thinking: false,
        };
        let flat = flatten_messages(&req);
        // System message is present with both the user's prompt AND
        // the tools section.
        assert_eq!(flat[0].0, "system");
        let sys = &flat[0].1;
        assert!(sys.starts_with("be concise"));
        assert!(sys.contains("# Tools"));
        assert!(sys.contains("<tools>"));
        assert!(sys.contains("</tools>"));
        assert!(sys.contains("\"name\":\"list_directory\""));
        assert!(sys.contains("\"name\":\"read_file\""));
        // The Hermes/Qwen tool-call marker format is described.
        assert!(sys.contains("<tool_call>"));
        assert!(sys.contains("</tool_call>"));
        // The user message follows intact.
        assert_eq!(flat[1].0, "user");
        assert_eq!(flat[1].1, "list files");
    }

    #[test]
    fn flatten_messages_tools_section_without_user_system_prompt() {
        // When the caller didn't supply a system prompt but tools are
        // configured, the tools section stands alone as the system
        // message.
        use crate::inference::traits::ToolDef;
        let req = GenerationRequest {
            messages: vec![Message::user("hi")],
            system_prompt: None,
            sampling: SamplingParams::default(),
            max_tokens: None,
            stop: Vec::new(),
            tools: vec![ToolDef {
                name: "ping".into(),
                description: "Ping.".into(),
                parameters_schema: "{}".into(),
            }],
            enable_thinking: false,
        };
        let flat = flatten_messages(&req);
        assert_eq!(flat[0].0, "system");
        assert!(flat[0].1.contains("# Tools"));
        assert!(flat[0].1.contains("\"name\":\"ping\""));
    }

    #[test]
    fn flatten_messages_no_tools_no_system_produces_no_system_entry() {
        // Sanity: empty tools + no system prompt → no synthesised
        // system message. Matches original behaviour.
        let req = GenerationRequest::from_user("hi");
        let flat = flatten_messages(&req);
        assert_eq!(flat.len(), 1);
        assert_eq!(flat[0].0, "user");
    }

    #[test]
    fn flatten_messages_renders_assistant_tool_calls_into_content() {
        use crate::inference::traits::ToolCall;
        let assistant = Message::assistant_with_tool_calls(
            "let me check",
            vec![ToolCall {
                call_id: "c1".into(),
                name: "get_weather".into(),
                arguments: r#"{"city":"Paris"}"#.into(),
            }],
        );
        let req = GenerationRequest {
            messages: vec![Message::user("weather"), assistant],
            system_prompt: None,
            sampling: SamplingParams::default(),
            max_tokens: None,
            stop: Vec::new(),
            tools: Vec::new(),
            enable_thinking: false,
        };
        let flat = flatten_messages(&req);
        assert_eq!(flat.len(), 2);
        assert_eq!(flat[1].0, "assistant");
        // Assistant content: free text + the tool_call marker on a new
        // line. The model's chat template sees this as the assistant's
        // turn — including its decision to call a tool.
        assert!(
            flat[1].1.starts_with("let me check"),
            "free text should come first, got: {}",
            flat[1].1
        );
        assert!(
            flat[1].1.contains(r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#),
            "tool_call marker should be appended; got: {}",
            flat[1].1
        );
    }

    #[test]
    fn flatten_messages_renders_empty_text_with_only_tool_calls() {
        use crate::inference::traits::ToolCall;
        let assistant = Message::assistant_with_tool_calls(
            "",
            vec![ToolCall {
                call_id: "c1".into(),
                name: "search".into(),
                arguments: r#"{"q":"rust"}"#.into(),
            }],
        );
        let req = GenerationRequest {
            messages: vec![assistant],
            system_prompt: None,
            sampling: SamplingParams::default(),
            max_tokens: None,
            stop: Vec::new(),
            tools: Vec::new(),
            enable_thinking: false,
        };
        let flat = flatten_messages(&req);
        assert_eq!(flat.len(), 1);
        // No leading newline — the marker is the entire content.
        assert_eq!(
            flat[0].1,
            r#"<tool_call>{"name":"search","arguments":{"q":"rust"}}</tool_call>"#
        );
    }

    #[test]
    fn flatten_messages_renders_multiple_tool_calls_separated_by_newlines() {
        use crate::inference::traits::ToolCall;
        let assistant = Message::assistant_with_tool_calls(
            "looking up both",
            vec![
                ToolCall {
                    call_id: "c1".into(),
                    name: "get_weather".into(),
                    arguments: r#"{"city":"Paris"}"#.into(),
                },
                ToolCall {
                    call_id: "c2".into(),
                    name: "get_weather".into(),
                    arguments: r#"{"city":"Tokyo"}"#.into(),
                },
            ],
        );
        let req = GenerationRequest {
            messages: vec![assistant],
            system_prompt: None,
            sampling: SamplingParams::default(),
            max_tokens: None,
            stop: Vec::new(),
            tools: Vec::new(),
            enable_thinking: false,
        };
        let flat = flatten_messages(&req);
        let content = &flat[0].1;
        assert!(content.starts_with("looking up both\n"), "got: {content}");
        // Each tool_call marker on its own line.
        let marker_count = content.matches("<tool_call>").count();
        assert_eq!(marker_count, 2, "expected 2 tool_call markers, got: {content}");
        // Calls preserved in order.
        let paris_pos = content.find("Paris").expect("Paris marker");
        let tokyo_pos = content.find("Tokyo").expect("Tokyo marker");
        assert!(
            paris_pos < tokyo_pos,
            "tool_calls must render in declared order"
        );
    }

    #[test]
    fn flatten_messages_skips_tool_call_marker_when_calls_empty() {
        // Plain assistant message (no tool_calls) must render exactly
        // its content — adding empty markers would confuse templates.
        let assistant = Message::assistant("plain reply");
        let req = GenerationRequest {
            messages: vec![assistant],
            system_prompt: None,
            sampling: SamplingParams::default(),
            max_tokens: None,
            stop: Vec::new(),
            tools: Vec::new(),
            enable_thinking: false,
        };
        let flat = flatten_messages(&req);
        assert_eq!(flat[0].1, "plain reply");
        assert!(
            !flat[0].1.contains("<tool_call>"),
            "no marker should appear when tool_calls is empty"
        );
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
        let s = LlmSettings::LlamaCpp {
            model: Some(PathBuf::from("does-not-exist.gguf")),
            n_ctx: 2048,
            n_gpu_layers: 0,
            seed: DEFAULT_SEED,
            threads: 0,
        };
        let err = s
            .build(&ModelResolver::empty(), &ModelsSettings::default())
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
        let s = LlmSettings::LlamaCpp {
            model: Some(bogus),
            n_ctx: 2048,
            n_gpu_layers: 0,
            seed: DEFAULT_SEED,
            threads: 0,
        };
        assert!(s
            .build(&ModelResolver::empty(), &ModelsSettings::default())
            .is_err());
    }

    // --------------------------------------------------------------
    // Full inference smoke tests. Skipped when VOIXTIN_LLAMA_MODEL
    // is not set; a CI machine without a model file still passes.
    // When set, they exercise the end-to-end token + sentence +
    // finish path against a real GGUF.
    // --------------------------------------------------------------

    fn llama_model_env() -> Option<String> {
        std::env::var("VOIXTIN_LLAMA_MODEL").ok()
    }

    async fn run_turn(
        engine: &mut LlamaCppEngine,
        req: GenerationRequest,
    ) -> (std::time::Duration, String, FinishReason) {
        let (tx, mut rx) = mpsc::channel::<LlmEvent>(64);
        let abort = Arc::new(AtomicBool::new(false));
        let start = std::time::Instant::now();
        engine.generate_stream(req, tx, abort).unwrap();

        let mut first_token_at: Option<std::time::Duration> = None;
        let mut text = String::new();
        let mut finish = FinishReason::Error("no finish event".into());
        while let Some(ev) = rx.recv().await {
            match ev {
                LlmEvent::Token(t) => {
                    if first_token_at.is_none() {
                        first_token_at = Some(start.elapsed());
                    }
                    text.push_str(&t.text);
                }
                LlmEvent::Finished { reason } => {
                    finish = reason;
                    break;
                }
                _ => {}
            }
        }
        (
            first_token_at.unwrap_or_else(|| start.elapsed()),
            text,
            finish,
        )
    }

    #[tokio::test]
    async fn smoke_generate_with_real_model() {
        let path = match llama_model_env() {
            Some(p) => p,
            None => return,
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

    /// Second turn that strictly extends the first should hit the KV
    /// cache and reach first-token materially faster than turn 1. The
    /// ratio is loose (0.7×) to tolerate wall-clock variance on
    /// shared CI hardware.
    #[tokio::test]
    async fn kv_continuity_speeds_up_turn_two() {
        let path = match llama_model_env() {
            Some(p) => p,
            None => return,
        };
        let cfg = LlamaCppConfig {
            model_path: PathBuf::from(path),
            n_ctx: 2048,
            n_gpu_layers: 0,
            seed: 42,
            threads: 0,
        };
        let mut engine = LlamaCppEngine::new(cfg).expect("load model");

        // Build a long-ish first prompt so re-tokenising it would be
        // measurable. A couple hundred tokens of filler is enough.
        let long_context = "Context: ".to_string()
            + &"The quick brown fox jumps over the lazy dog. ".repeat(40);

        let turn1 = GenerationRequest {
            messages: vec![Message::user(long_context.clone() + "\nWhat is 2+2?")],
            system_prompt: Some("You answer in one short sentence.".into()),
            sampling: SamplingParams::default(),
            max_tokens: Some(16),
            stop: Vec::new(),
            tools: Vec::new(),
            enable_thinking: false,
        };
        let (ttft1, _text1, _finish1) = run_turn(&mut engine, turn1.clone()).await;

        // Turn 2 appends an assistant reply + a new, short user turn.
        // The first (len(turn1_prompt) - few) tokens of the tokenised
        // prompt match turn 1's trailing state, so KV reuse should
        // skip almost all of turn 1's prompt work.
        let mut messages = turn1.messages.clone();
        messages.push(Message::assistant("The answer is 4."));
        messages.push(Message::user("Thanks!"));
        let turn2 = GenerationRequest {
            messages,
            system_prompt: turn1.system_prompt.clone(),
            sampling: turn1.sampling.clone(),
            max_tokens: Some(16),
            stop: Vec::new(),
            tools: Vec::new(),
            enable_thinking: false,
        };
        let (ttft2, _text2, _finish2) = run_turn(&mut engine, turn2).await;

        // Loose inequality so wall-clock jitter doesn't flake.
        assert!(
            ttft2.as_secs_f32() < 0.7 * ttft1.as_secs_f32(),
            "turn 2 ttft ({ttft2:?}) should be materially faster than turn 1 ({ttft1:?}) \
             thanks to KV reuse"
        );
    }

    /// Diverging turn 2 must still work (exercises the truncation path).
    #[tokio::test]
    async fn kv_continuity_handles_divergence() {
        let path = match llama_model_env() {
            Some(p) => p,
            None => return,
        };
        let cfg = LlamaCppConfig {
            model_path: PathBuf::from(path),
            n_ctx: 2048,
            n_gpu_layers: 0,
            seed: 42,
            threads: 0,
        };
        let mut engine = LlamaCppEngine::new(cfg).expect("load model");

        let turn1 =
            GenerationRequest::from_user("Name a colour.").with_max_tokens(8);
        let (_t1, _text1, finish1) = run_turn(&mut engine, turn1).await;
        assert!(matches!(
            finish1,
            FinishReason::EndOfStream | FinishReason::MaxTokens
        ));

        // Completely different conversation — no shared prefix past
        // whatever the chat template's system/BOS tokens are. KV
        // truncation path must handle this cleanly and still produce
        // output.
        let turn2 =
            GenerationRequest::from_user("Solve: what is 7+5?").with_max_tokens(8);
        let (_t2, text2, finish2) = run_turn(&mut engine, turn2).await;
        assert!(matches!(
            finish2,
            FinishReason::EndOfStream | FinishReason::MaxTokens
        ));
        assert!(!text2.is_empty(), "expected some output on divergent turn");
    }

    /// `reset_conversation` must clear the stored token list so turn 2
    /// after a reset decodes from scratch. We can only assert this
    /// indirectly — generation must still work, and the "strict
    /// extension" path in the previous test is disabled by the reset.
    #[tokio::test]
    async fn reset_conversation_allows_fresh_turn() {
        let path = match llama_model_env() {
            Some(p) => p,
            None => return,
        };
        let cfg = LlamaCppConfig {
            model_path: PathBuf::from(path),
            n_ctx: 1024,
            n_gpu_layers: 0,
            seed: 42,
            threads: 0,
        };
        let mut engine = LlamaCppEngine::new(cfg).expect("load model");

        let (_t1, _text1, _finish1) =
            run_turn(&mut engine, GenerationRequest::from_user("Hi there!").with_max_tokens(8))
                .await;
        engine.reset_conversation();
        let (_t2, text2, finish2) =
            run_turn(&mut engine, GenerationRequest::from_user("Hi there!").with_max_tokens(8))
                .await;
        assert!(matches!(
            finish2,
            FinishReason::EndOfStream | FinishReason::MaxTokens
        ));
        assert!(!text2.is_empty());
    }

    /// Helper that captures the `LlmEvent::PromptProcessed` event
    /// alongside the usual text/finish tuple. Used by the KV-metrics
    /// tests to assert the backend actually reports reuse numbers.
    async fn run_turn_with_prompt_event(
        engine: &mut LlamaCppEngine,
        req: GenerationRequest,
    ) -> (Option<(usize, usize)>, String, FinishReason) {
        let (tx, mut rx) = mpsc::channel::<LlmEvent>(64);
        let abort = Arc::new(AtomicBool::new(false));
        engine.generate_stream(req, tx, abort).unwrap();

        let mut prompt_event: Option<(usize, usize)> = None;
        let mut text = String::new();
        let mut finish = FinishReason::Error("no finish event".into());
        while let Some(ev) = rx.recv().await {
            match ev {
                LlmEvent::PromptProcessed { reused_tokens, new_tokens } => {
                    prompt_event = Some((reused_tokens, new_tokens));
                }
                LlmEvent::Token(t) => text.push_str(&t.text),
                LlmEvent::Finished { reason } => {
                    finish = reason;
                    break;
                }
                _ => {}
            }
        }
        (prompt_event, text, finish)
    }

    /// The backend must emit `LlmEvent::PromptProcessed` on every
    /// generation with non-empty prompt. Turn 1 has no KV state to
    /// reuse, so `reused_tokens` is 0 (or 1 via the logits-rollback
    /// path when BOS-only matches) and `new_tokens` is the full prompt.
    #[tokio::test]
    async fn prompt_processed_event_fires_on_every_generation() {
        let path = match llama_model_env() {
            Some(p) => p,
            None => return,
        };
        let cfg = LlamaCppConfig {
            model_path: PathBuf::from(path),
            n_ctx: 1024,
            n_gpu_layers: 0,
            seed: 42,
            threads: 0,
        };
        let mut engine = LlamaCppEngine::new(cfg).expect("load model");

        let (prompt_event, _text, _finish) = run_turn_with_prompt_event(
            &mut engine,
            GenerationRequest::from_user("Say hi.").with_max_tokens(4),
        )
        .await;
        let (reused, new) = prompt_event.expect("backend must emit PromptProcessed");
        // Turn 1: nothing cached. Expect 0 reused (or 1 if the rollback
        // path triggered on a degenerate 1-token prompt — both are
        // fine).
        assert!(reused <= 1, "first turn should reuse ≤1 token, got {reused}");
        assert!(new > 0, "first turn must decode some new tokens");
    }

    /// Turn 2 (strict extension of turn 1's prompt) must report
    /// `reused_tokens` equal to turn 1's full prompt + its generated
    /// output, approximately. Exact equality is hard to assert across
    /// backends (the rollback-for-logits path shaves one token); we
    /// only check that reuse is materially more than turn 1.
    #[tokio::test]
    async fn prompt_processed_reports_material_reuse_on_turn_2() {
        let path = match llama_model_env() {
            Some(p) => p,
            None => return,
        };
        let cfg = LlamaCppConfig {
            model_path: PathBuf::from(path),
            n_ctx: 2048,
            n_gpu_layers: 0,
            seed: 42,
            threads: 0,
        };
        let mut engine = LlamaCppEngine::new(cfg).expect("load model");

        let long_context = "Context: ".to_string()
            + &"The quick brown fox jumps over the lazy dog. ".repeat(40);
        let turn1 = GenerationRequest {
            messages: vec![Message::user(long_context.clone() + "\nWhat is 2+2?")],
            system_prompt: Some("You answer in one short sentence.".into()),
            sampling: SamplingParams::default(),
            max_tokens: Some(8),
            stop: Vec::new(),
            tools: Vec::new(),
            enable_thinking: false,
        };
        let (e1, _t1, _f1) = run_turn_with_prompt_event(&mut engine, turn1.clone()).await;
        let (reused1, _new1) = e1.expect("turn 1 must emit PromptProcessed");

        // Turn 2 extends turn 1's message list — the prefix must match.
        let mut messages = turn1.messages.clone();
        messages.push(Message::assistant("The answer is 4."));
        messages.push(Message::user("Thanks!"));
        let turn2 = GenerationRequest {
            messages,
            system_prompt: turn1.system_prompt.clone(),
            sampling: turn1.sampling.clone(),
            max_tokens: Some(8),
            stop: Vec::new(),
            tools: Vec::new(),
            enable_thinking: false,
        };
        let (e2, _t2, _f2) = run_turn_with_prompt_event(&mut engine, turn2).await;
        let (reused2, new2) = e2.expect("turn 2 must emit PromptProcessed");

        assert!(
            reused2 > reused1 + 100,
            "turn 2 should reuse materially more tokens than turn 1 \
             (turn 1 reused {reused1}, turn 2 reused {reused2}); KV-cache \
             continuity is broken"
        );
        assert!(
            new2 < reused2 / 2,
            "turn 2 should decode far fewer new tokens ({new2}) than it \
             reuses ({reused2}); the model is re-processing the shared prefix"
        );
    }

    /// After `reset_conversation`, turn 2 must decode from scratch —
    /// no KV reuse. This is the behavioural contract of End /
    /// `reset_conversation`: the backend's cached state is gone.
    #[tokio::test]
    async fn reset_conversation_drops_kv_so_next_turn_has_no_reuse() {
        let path = match llama_model_env() {
            Some(p) => p,
            None => return,
        };
        let cfg = LlamaCppConfig {
            model_path: PathBuf::from(path),
            n_ctx: 1024,
            n_gpu_layers: 0,
            seed: 42,
            threads: 0,
        };
        let mut engine = LlamaCppEngine::new(cfg).expect("load model");

        // Seed the KV with a long prompt.
        let _ = run_turn_with_prompt_event(
            &mut engine,
            GenerationRequest::from_user(
                "A ".repeat(50) + "what comes next?",
            )
            .with_max_tokens(4),
        )
        .await;

        // Reset. KV is now empty.
        engine.reset_conversation();

        // Submit the SAME prompt. Without reset, this would reuse ~all
        // tokens (strict equality path). With reset, it must decode
        // everything from scratch → reused_tokens ≤ 1.
        let (e, _t, _f) = run_turn_with_prompt_event(
            &mut engine,
            GenerationRequest::from_user(
                "A ".repeat(50) + "what comes next?",
            )
            .with_max_tokens(4),
        )
        .await;
        let (reused, new) = e.expect("PromptProcessed");
        assert!(
            reused <= 1,
            "after reset_conversation, no tokens should carry over from \
             the prior turn (got reused={reused}, new={new})"
        );
    }
}
