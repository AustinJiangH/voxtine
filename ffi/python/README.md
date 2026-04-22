# voixtin — Python SDK

Python bindings for the voixtin voice engine.

## Install (development)

```bash
cd ffi/python
pip install maturin
maturin develop --release
```

`maturin develop` compiles the Rust extension (`voixtin._core`) and
installs the package (pure-Python modules under `python/voixtin/`)
into the active Python environment.

## Quick start

### Direct mode (engine drives the LLM)

```python
from voixtin import VoiceSession, MockSTT, MockLLM, SineTTS

VoiceSession(
    stt=MockSTT("hello voixtin"),
    llm=MockLLM(),
    tts=SineTTS(48_000),
).run()
```

### Agent mode (your brain drives the response)

```python
from voixtin import VoiceSession, MockSTT, SineTTS


def brain(user_text: str):
    yield "Let me think."
    yield f" You said: {user_text}."


VoiceSession(
    stt=MockSTT("hello voixtin"),
    brain=brain,
    tts=SineTTS(48_000),
).run()
```

See the `python/voixtin/examples/` directory for runnable demos.

## What's in V1

* `VoiceSession(*, stt, tts, llm=None, brain=None, vad=None)` with
  `.run()` method — blocks until audio source closes.
* Working providers: `MockLLM`, `MockSTT`, `SineTTS`, `EnergyVAD`.
* Agent-mode brains accept either a callable that returns a string or
  a generator yielding strings.
* CPAL audio in/out via `cpal_defaults()` under the hood.

## Not in V1 (deferred to follow-up branches)

* `should_stop` callable passed into Python brains (barge-in
  propagates through the pipeline; the Python generator runs to
  completion but its later yields are discarded).
* `llm.stream(messages)` — sync Python iterator over an
  `LlmProvider`'s token stream, so brains can call an LLM from inside
  the generator.
* Real backends: `MLXLLM`, `LlamaCppLLM`, `OpenVinoLLM`,
  `WhisperSTT`, `PiperTTS`, `KokoroTTS` — the Python stubs raise
  ``NotImplementedError`` pointing at the corresponding feature
  branch.
* Event-stream subscription from Python (the Rust `EngineEvent`
  broadcast exists; exposing it to Python as an async iterator is a
  follow-up).
