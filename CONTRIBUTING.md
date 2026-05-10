# Contributing to voxtine

Thanks for considering a contribution. PRs and issues both welcome.

## Before your first PR

Sign the [Contributor License Agreement](CLA.md). One-time, takes a
minute. We may automate this via a CLA-assistant bot — for now,
include `I have read the CLA Document and I hereby sign the CLA` as
a comment on your first PR.

## Dev loop

```bash
# Build the core crate (no features — fastest)
cargo build -p voxtine-core

# Build with the engines you care about
cargo build -p voxtine-core --features arch-whisper-onnx,arch-llama-cpp,arch-kokoro

# Run all tests with all features
cargo test --all-features

# End-to-end talking demo (mic → STT → LLM → TTS)
cargo run --example talking_demo --release \
    --features arch-whisper-onnx,arch-llama-cpp,arch-piper,arch-kokoro,mcp

# Run the desktop reference app
cd app && npm install && npm run tauri dev
```

Platform-specific setup notes (Windows MSVC, macOS Xcode CLT, Linux
build-essential) live in [`README-dev.md`](README-dev.md).

## What to work on

Good first PRs:

- Fixing a bug you hit in the talking_demo or the desktop app.
- Adding a missing voice or model to the catalog.
- Documentation: typos, clearer explanations of feature flags.
- A new TTS / STT engine wired against the existing
  `TtsProvider` / `SttProvider` traits.

Larger work that's worth opening an issue first:

- New engine traits or breaking changes to existing ones.
- Workspace restructure / per-engine crate splits.
- Adding hardware-acceleration paths (CoreML EP, MLX, NPU SDKs).

## Style

- Follow whatever `rustfmt` produces on save. We don't run a
  custom config.
- Comments explain *why*, not *what*. The code already says what.
- New features that don't have tests don't merge.

## Architecture

The trait surface lives in `core/src/inference/traits/`. Engines
implement those traits in `core/src/inference/architectures/`. The
conversation pipeline (turn detection, speculation, barge-in) lives
in `core/src/engine/`. Start there if you're trying to understand
how a turn flows end-to-end.

Design notes for major decisions are referenced from comments in
the code (`See [[YYYY-MM-DD <topic>]]`).
