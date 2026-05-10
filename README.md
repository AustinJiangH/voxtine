<p align="center">
  <img src="app/src-tauri/icons/voxtine.svg" alt="voxtine" width="128" height="128" />
</p>

# voxtine

**An embeddable Rust voice-agent runtime — speech in, speech out, locally.**

voxtine is a Rust crate (`voxtine-core`) plus a reference desktop app
(Tauri) that together let you build voice agents that run entirely on
the user's machine. No cloud calls, no API keys, no audio leaving the
device. The core ships an end-to-end pipeline:

```
microphone → VAD → STT → LLM → TTS → speakers
                          ↑
                        (with barge-in, turn detection,
                         partial-transcript speculation)
```

It's the piece that's been missing from the local-first AI stack:
`whisper.cpp` does STT, `llama.cpp` does LLM, various crates do TTS —
voxtine is the orchestrator that turns them into a real
conversational agent with the timing, interruption handling, and
voice library you'd expect.

> **Status:** v0.1, early. APIs are pre-1.0 and subject to change.
> Public release is intentionally minimal-fanfare while the trait
> surface stabilises. See [Roadmap](#roadmap) for what's next.

---

## Why local

- **Latency** — sub-second first-audio is achievable on a laptop; hard over a network.
- **Privacy** — voice is the most sensitive modality there is. Keeping it on-device sidesteps an entire class of compliance problems (HIPAA, GDPR, FERPA, ITAR, …).
- **Offline** — kiosks, vehicles, factory floors, sovereign deployments. Anywhere "the network is up most of the time" isn't good enough.
- **Cost floor of zero** — no per-minute pricing.

The trade-off is real: GPU acceleration on Apple Silicon for TTS is
still uneven, and CPU-only TTS for autoregressive models like
Qwen3-TTS is slower than cloud equivalents. We document this
honestly per engine in the [Limitations](#limitations) section.

---

## What's in the box

### Speech-to-Text (STT)

| Engine | Backend | Acceleration | Languages |
|---|---|---|---|
| Whisper (whisper.cpp) | `whisper-rs` | Metal, CoreML/ANE, CUDA, Vulkan, ROCm | 99 |
| Whisper (ONNX) | `ort` | CoreML EP on macOS, CPU elsewhere | 99 |
| Silero VAD | `ort` | CPU | n/a |

### Large Language Model (LLM)

| Engine | Backend | Acceleration | Notes |
|---|---|---|---|
| Llama family (any GGUF) | `llama-cpp-2` | Metal, CUDA, Vulkan, ROCm | Full streaming + tool-call parsing |
| Mock LLM | in-process | n/a | Canned tokens for tests |

Tool use is implemented via [MCP](https://modelcontextprotocol.io)
client (`feature = "mcp"`), so the LLM can call out to MCP servers
(filesystem, browser, GitHub, etc.) without you implementing each
tool yourself.

### Text-to-Speech (TTS)

| Engine | Voice cloning | Multilingual | First-audio latency on M-series CPU | Notes |
|---|---|---|---|---|
| Kokoro-82M | No (preset voices) | English-only today | ~150 ms | Recommended default. Fast, decent quality. |
| Piper | No | Per-voice files | ~80 ms | Smallest, most predictable. `phoneme_type = "text"` voices only. |
| Chatterbox-Turbo | Yes (5–15 s reference) | English | ~600 ms | Resemble AI's open-source cloning model. |
| Chatterbox-Multilingual | Yes | 23 languages | ~1.5 s | Slower than Turbo; use when language matters more than latency. |
| Qwen3-TTS | Yes | 10 languages | ~2 s | Highest quality but slowest on CPU. Notable culprit for the "is GPU TTS coming" question. |
| Sine tone | n/a | n/a | <1 ms | Smoke-test placeholder. |

All TTS engines share a stable `VoiceReference` shape, so a voice
clip you upload once is usable across every cloning engine that
supports cloning. There's also a [Voicebox](https://github.com/jamiepine/voicebox)
importer (`feature = "voicebox-import"`) for pulling voices from a
local Voicebox install.

### Audio I/O

- `cpal` for cross-platform audio
- Apple Voice Processing I/O (`feature = "vpio"`) — engages
  Apple's hardware AEC + AGC + noise suppression on macOS, the
  same DSP FaceTime / Siri / Zoom use. Lets the engine bargein
  cleanly without software AEC.

---

## Quickstart

### Prerequisites

- **Rust 1.75+** (stable)
- **macOS / Linux / Windows** — all three are CI-tested
- **C/C++ toolchain** — for `llama.cpp` and `whisper.cpp` deps. On
  macOS: Xcode CLT. On Linux: `build-essential`. On Windows: see
  [`README-dev.md`](README-dev.md) for the MSVC + linker dance.

### Add the crate

```toml
[dependencies]
voxtine-core = { version = "0.1", features = [
    "arch-whisper-onnx",   # STT
    "arch-llama-cpp",      # LLM
    "arch-kokoro",         # TTS — recommended default
    "metal",               # GPU on Apple Silicon (optional, macOS-only)
] }
```

### Run the talking demo

The `talking_demo` example is end-to-end: real STT, real LLM, real
TTS, microphone in, speakers out. It needs model files on disk
(see paths in `core/examples/talking_demo.rs`).

```bash
cargo run --example talking_demo --release \
    --features arch-whisper-onnx,arch-llama-cpp,arch-piper,arch-kokoro,mcp
```

### Run the desktop app

```bash
cd app
npm install
npm run tauri dev
```

This boots the Tauri reference app — voice agent UI, voice library,
model catalog, settings, the whole thing. Treat it as both a usable
app and a worked example of how to embed `voxtine-core`.

---

## Architecture overview

```
┌─────────────────────────────────────────────────────────┐
│                  voxtine-app (Tauri)                    │
│   React UI, Tauri commands, app-side voice library      │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│                    voxtine-core                         │
│                                                         │
│  ┌──────────────┐  ┌─────────────┐  ┌──────────────┐    │
│  │ Engine traits│  │ Pipeline    │  │ Voice library│    │
│  │ TtsProvider  │  │ STT→LLM→TTS │  │ + Voicebox   │    │
│  │ SttProvider  │  │ Turn detect │  │   import     │    │
│  │ LlmProvider  │  │ Speculation │  │              │    │
│  └──────┬───────┘  │ Barge-in    │  └──────────────┘    │
│         │          └─────────────┘                      │
│         ▼                                               │
│  ┌──────────────────────────────────────────────────┐   │
│  │  Architectures (ORT / whisper-rs / llama-cpp-2)  │   │
│  │  Chatterbox · Chatterbox-MTL · Qwen3-TTS · …     │   │
│  │  Kokoro · Piper · Whisper · Llama (GGUF)         │   │
│  └──────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

The engine traits (`TtsProvider`, `SttProvider`, `LlmProvider`) live
in `voxtine-core` and are the stable contract for adding new
backends. Today every engine is in-tree; the [v0.2 roadmap](#roadmap)
moves each into its own crate.

---

## Limitations

**Honest version of the trade-offs you're signing up for:**

- **TTS GPU acceleration on Apple Silicon is uneven.** Kokoro and
  Piper are fast on CPU. Chatterbox-Turbo is acceptable. Chatterbox-
  Multilingual and Qwen3-TTS are slow first-audio (1.5–2 s) on CPU.
  CoreML EP for autoregressive transformer TTS fragments badly
  (we measured 2.25× regression on Qwen3-TTS). The honest plan is
  per-engine optimisation work, not a single magic switch.
- **Pre-1.0.** Engine traits, voice library schema, and event types
  will break. We don't yet promise SemVer.
- **Models are downloaded out-of-band.** voxtine doesn't fetch model
  weights for you — the app has a model catalog UI; the crate
  expects you to point it at files on disk.
- **Windows linking.** `whisper.cpp` and `llama.cpp` don't always
  coexist cleanly under MSVC. We've worked around this with
  `dynamic-link`, but if you're on Windows, expect a few extra
  steps. See [`README-dev.md`](README-dev.md).
- **Latency floor for cloning TTS.** Voice cloning needs an encoder
  pass on the reference clip. We cache it, but switching voices is
  a 100–300 ms hit even on Apple Silicon.

---

## Roadmap

**v0.2** — *workspace split.* Carve each engine into its own crate
(`voxtine-engine-kokoro`, `voxtine-engine-chatterbox`, …) so
downstream consumers only pay for what they use. Stabilise the
engine traits.

**v0.3** — *engine GPU paths.* Per-engine acceleration work:
CoreML where it doesn't fragment (Chatterbox-MTL is the next
candidate), MLX investigation for autoregressive transformer TTS.

**v0.4** — *NPU / accelerator support.* Reference integrations for
specific edge silicon (Qualcomm Hexagon, Intel NPU, Rockchip,
Jetson). These will likely live in separate crates with their
own licenses where vendor SDKs require it.

**v1.0** — *stable trait surface.* When the engine contract is
proven by ≥3 third-party engines built against it.

---

## Contributing

PRs welcome. Before you submit:

1. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) for the dev loop.
2. Sign the [`CLA.md`](CLA.md) on your first PR — one-time, takes a
   minute.
3. `cargo test --all-features` should pass.

The architecture notes that drove the design live in
[`README-dev.md`](README-dev.md) and as comments in the code.

---

## License

Dual-licensed at your option:

- [Apache License, Version 2.0](LICENSE-APACHE)
- [MIT License](LICENSE-MIT)

Bundled voice references and model weights have their own licenses;
see [`app/src-tauri/resources/default_voices/NOTICE.md`](app/src-tauri/resources/default_voices/NOTICE.md)
and the model catalog for attributions.

---

## Acknowledgements

voxtine stands on these projects' shoulders. Go give them a star:

- [whisper.cpp](https://github.com/ggerganov/whisper.cpp) and
  [whisper-rs](https://github.com/tazz4843/whisper-rs)
- [llama.cpp](https://github.com/ggerganov/llama.cpp) and
  [llama-cpp-rs](https://github.com/utilityai/llama-cpp-rs)
- [Chatterbox](https://github.com/resemble-ai/chatterbox) (Resemble AI)
- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (Alibaba Cloud)
- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) and
  [misaki-rs](https://github.com/jacobwi/misaki-rs)
- [Piper](https://github.com/rhasspy/piper)
- [Voicebox](https://github.com/jamiepine/voicebox)
- [ONNX Runtime](https://onnxruntime.ai) and
  [`ort`](https://github.com/pykeio/ort)
- [Tauri](https://tauri.app)
