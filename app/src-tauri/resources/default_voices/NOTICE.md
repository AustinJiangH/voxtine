# Default voice references — attributions

The WAV files in this directory ship with the app and seed cloning
references on first launch (see `voices::seed_default_voices` in
`app/src-tauri/src/voices.rs`). Every entry today is an upstream
demo reference from a model author repo, re-encoded to a uniform
16-bit signed PCM (mono, 24 kHz) so it slots into the voice library
without format adapters.

The earlier CC0 / public-domain references (LJ Speech ×2, JFK) were
removed because the cloning quality through the modern Chatterbox /
Multilingual / Qwen3-TTS engines was clearly worse than the
upstream demo bundles — they shipped with transcripts so they could
drive Chatterbox Turbo, but the voices themselves didn't survive
the re-clone well. Existing installs that seeded those three are
cleaned up by `purge_deprecated_bundled_voices` on next launch.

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
* **Format:** Re-encoded from the upstream IEEE-float WAV to 16-bit
  signed PCM (mono, 24 kHz) to match the rest of the bundle.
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
* **Format:** Original files were a mix of MP3, FLAC, and WAV.
  Re-encoded to 16-bit signed PCM (mono, 24 kHz) via `afconvert`.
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
