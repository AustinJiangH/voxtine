# Default voice references — attributions

The WAV files in this directory ship with the app and seed cloning
references on first launch (see `voices::seed_default_voices` in
`app/src-tauri/src/voices.rs`). Every entry is an upstream demo
reference from a model author repo, preserved at the native sample
rate, channel count, and bit depth the upstream publishes — no
resampling, no stereo→mono downmix, no float→int conversion.

MP3 and FLAC sources are decoded losslessly to WAV (the voice
library's magic-bytes guard requires WAV at rest, but decoding a
lossy MP3 to WAV adds no further loss — it just unpacks what the
decoder produces). The cloning architectures all operate
internally at 24 kHz mono and the voice-library load path handles
the runtime stereo→mono downmix and resample, so shipping the
native upstream format gives the model exactly the same input it
would receive from a fresh download.

The earlier CC0 / public-domain references (LJ Speech ×2, JFK) were
removed because the cloning quality through the modern Chatterbox /
Multilingual / Qwen3-TTS engines was clearly worse than the
upstream demo bundles. Existing installs that seeded those three
are cleaned up by `purge_deprecated_bundled_voices` on next launch.

## mochi.wav

* **Origin:** Project-local recording. Seeds the voxmochi
  desktop-pet character's voice across every voxtine install (and
  every embedder of voxtine-core, since voxmochi embeds it).
* **License:** Internal — all rights with the voxmochi project.
  Treat as not-for-redistribution outside the project's own
  builds.
* **Format:** 24 kHz mono Int16 — already in Chatterbox's preferred
  shape, no conversion at bundle time.
* **Duration:** ~21 s.
* **Transcript:** Bundled (see `BUNDLED_VOICES` entry
  `default-mochi` in `app/src-tauri/src/voices.rs`). Lets the voice
  drive Chatterbox-Turbo (which cross-attends on transcript text)
  in addition to the audio-only engines.
* **Position in `BUNDLED_VOICES`:** First. A fresh install with
  `tts_engine = chatterbox` and no `active_voice_id` lands on
  Mochi when the user opens the Voices page — fewer steps to a
  working synth than picking from the upstream-demo references
  first.

## chatterbox_default.wav, chatterbox_mtl_default.wav

* **Sources:**
  * `chatterbox_default.wav`:
    `https://huggingface.co/onnx-community/chatterbox-onnx/resolve/main/default_voice.wav`
  * `chatterbox_mtl_default.wav`:
    `https://huggingface.co/onnx-community/chatterbox-multilingual-onnx/resolve/main/default_voice.wav`
* **Origin:** ONNX conversion of ResembleAI's Chatterbox model,
  redistributed with the converted model weights.
* **License:** Inherits from the Chatterbox model release (MIT).
  `default_voice.wav` ships as the canonical cloning demo.
* **Format:** Preserved upstream — 24 kHz mono IEEE Float32. Voxtine's
  voice loader accepts float WAVs natively.
* **Transcript:** Not documented upstream — bundled with empty
  transcript, usable on Chatterbox Multilingual / Qwen3-TTS only.
  Users wanting to drive Chatterbox Turbo with this voice can add
  a transcript via Add Voice.

## Qwen3-TTS demo references (audio_ref/)

* **Source repository:**
  `https://huggingface.co/pltobing/Qwen3-TTS-Streaming-ONNX/tree/main/audio_ref`
* **Origin:** Reference samples published by the Qwen3-TTS streaming
  ONNX repackager as voice-cloning demos. They are *not* the named
  model personas (Cherry, Ethan, Dylan, …) — those are accessed via
  built-in control tokens, not audio references.
* **License posture:** The upstream bundle is published under the
  same Apache 2.0 as the rest of the model, but several of the
  audio samples are clearly clones of copyrighted character voices
  (Peter Griffin, Stewie Griffin, Rick Sanchez) or public figures
  (David Attenborough). We redistribute them on the same posture
  the upstream model author does — short reference snippets used as
  cloning demos. If your deployment context can't carry that kind of
  redistribution, delete the corresponding files from
  `app/src-tauri/resources/default_voices/` and remove the matching
  `BundledVoice` entries before building.
* **Format:** Originals are a mix of MP3, FLAC, and WAV at 24 / 44.1 /
  48 kHz, mono and stereo. Decoded losslessly to WAV at the native
  rate / channel count / bit depth via `afconvert` — no resampling,
  no downmix, no precision change. The voice library handles the
  runtime stereo→mono downmix and resample-to-24 kHz before the
  speaker encoder, so what the model sees is identical to a fresh
  upstream download.
* **Transcripts:** None documented upstream. Bundled with empty
  transcripts; usable on Chatterbox Multilingual / Qwen3-TTS only.

## Lifecycle

The `Bundled` voice source variant (`app/src-tauri/src/voices.rs:VoiceSource`)
flags these in the UI; deleting a bundled voice does **not** cause
re-seeding on next launch — the seed only fires when the entire
voices directory is empty. The deprecated-purge sweep does run on
every launch but is restricted to the explicit `DEPRECATED_BUNDLED_IDS`
list and only removes entries whose manifest still says
`source: Bundled`, so a voice the user customized in place won't be
deleted.
