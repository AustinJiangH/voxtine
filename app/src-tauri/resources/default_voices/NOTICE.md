# Default voice references — attributions

The WAV files in this directory ship with the app and seed
Chatterbox-Turbo voice cloning references on first launch (see
`voices::seed_default_voices` in `app/src-tauri/src/voices.rs`).
All three are public-domain or CC0 — no NC / SA restrictions.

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

## Why these specifically

Chatterbox requires a reference recording longer than five seconds.
We picked CC0 / public-domain samples (no attribution-required
licenses to track) that span both genders so the default install
gives users a meaningful cloning starting point without forcing
them to record one themselves.

The `Bundled` voice source variant (`app/src-tauri/src/voices.rs:VoiceSource`)
flags these in the UI; deleting a bundled voice does **not** cause
re-seeding on next launch — the seed only fires when the entire
voices directory is empty.
