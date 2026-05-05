# Default voice references — attributions

The WAV files in this directory ship with the app and seed cloning
references on first launch (see `voices::seed_default_voices` in
`app/src-tauri/src/voices.rs`). They split into two groups by
license posture:

1. **Permissively-licensed voices with transcripts** (LJ Speech, JFK).
   Tagged for Chatterbox Turbo because they ship with the
   transcripts that engine's T3 LM cross-attends on. Public-domain
   or CC0 — no NC / SA restrictions.
2. **Upstream model demo references** (Chatterbox-ONNX `default_voice`,
   Qwen3-TTS `audio_ref/*`). Audio-only references the model
   authors ship as cloning demos. Tagged for the multilingual /
   audio-only engines that don't need transcripts. Several of the
   Qwen3-TTS demos are clearly clones of copyrighted characters or
   public figures — they're republished here as-is from the model
   author's repo, on the same posture the upstream uses
   ("here are samples for testing the cloning system").

## ljspeech_female_1.wav, ljspeech_female_2.wav

* **Source:** [LJ Speech Dataset](https://keithito.com/LJ-Speech-Dataset/) by Keith Ito.
* **Speaker:** Linda Johnson, female, US English.
* **License:** CC0 / Public Domain.
* **Files:**
  * `ljspeech_female_1.wav` — `LJ001-0001` (~9.7 s, "Printing, in the only sense…")
  * `ljspeech_female_2.wav` — `LJ001-0005` (~8.1 s, "The invention of typography…")
* **Reading from:** Mosher, *Printing* (pre-1923, public domain).
* **Direct URL used at fetch time:**
  `https://raw.githubusercontent.com/mozilla/TTS/master/tests/data/ljspeech/wavs/LJ001-0001.wav`
  `https://raw.githubusercontent.com/mozilla/TTS/master/tests/data/ljspeech/wavs/LJ001-0005.wav`

## jfk_male.wav

* **Source:** Excerpt from John F. Kennedy's 1961 inaugural address.
* **Speaker:** John F. Kennedy, male, US English.
* **License:** Public domain (work of the US federal government —
  17 U.S.C. § 105). The file we ship was sourced from OpenAI's
  Whisper repository (`tests/jfk.flac`, MIT-licensed redistribution)
  and re-encoded to mono 22 kHz WAV at build time.
* **Duration:** ~11 s.
* **Content:** "And so my fellow Americans, ask not what your
  country can do for you. Ask what you can do for your country."
* **Direct URL used at fetch time:**
  `https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac`

## chatterbox_default.wav, chatterbox_mtl_default.wav

* **Sources:**
  * `chatterbox_default.wav`:
    `https://huggingface.co/onnx-community/chatterbox-onnx/resolve/main/default_voice.wav`
  * `chatterbox_mtl_default.wav`:
    `https://huggingface.co/onnx-community/chatterbox-multilingual-onnx/resolve/main/default_voice.wav`
* **Origin:** ONNX-converted upstream of ResembleAI's Chatterbox model,
  redistributed with the converted model weights.
* **License:** Inherits from the Chatterbox model release (MIT). The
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
  ONNX repackager as voice-cloning demos. They are not the named
  model personas (Cherry, Ethan, Dylan, …) — those are accessed via
  built-in control tokens, not audio references.
* **License posture:** The bundle is published under the same Apache
  2.0 the rest of the model is, but several of the audio samples are
  clearly clones of copyrighted character voices (Peter Griffin,
  Stewie Griffin, Rick Sanchez) or public figures (David
  Attenborough). We redistribute them here on the same understanding
  the upstream model author does — short reference snippets used as
  cloning demos. If your deployment context can't carry that kind of
  redistribution, delete them from
  `app/src-tauri/resources/default_voices/` and remove the matching
  `BundledVoice` entries before building.
* **Format:** Original files were a mix of MP3, FLAC, and WAV.
  Re-encoded to 16-bit signed PCM (mono, 24 kHz).
* **Transcripts:** None documented upstream. Bundled with empty
  transcripts; usable on Chatterbox Multilingual / Qwen3-TTS only.

## Why these specifically

Chatterbox Turbo requires a reference recording longer than five
seconds with a transcript. The CC0 / public-domain LJ Speech and JFK
samples cover that. The newer multilingual / audio-only engines
(Chatterbox Multilingual, Qwen3-TTS) accept any cloning-shape WAV
without a transcript, so the upstream demo references slot in
naturally and give users a much wider variety of voices to test
across the three cloning engines without recording anything.

The `Bundled` voice source variant (`app/src-tauri/src/voices.rs:VoiceSource`)
flags these in the UI; deleting a bundled voice does **not** cause
re-seeding on next launch — the seed only fires when the entire
voices directory is empty.
