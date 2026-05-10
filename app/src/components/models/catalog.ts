// Static catalog of model bundles offered on the Models page.
//
// Each `ModelChoice` ties a user-facing label + description to:
//   - the `assetIds` the bundle needs on disk (resolved through the
//     backend's model-cache),
//   - the `settings` patch applied when the user picks "Use".
//
// Sectioned into STT / LLM / TTS — each section has its own picker
// on the page. The `ALL_SECTION_CONFIGS` array is the source of
// truth for ordering + labels; `ASSET_SECTION_MAP` lets the download-
// progress listener route per-asset events back to the right
// section's progress bar.

import type { AppSettings, ModelSettings } from "../../lib/tauri";

export type ModelChoice = {
  id: string;
  label: string;
  selectLabel: string;
  description: string;
  traits: string[];
  assetIds: string[];
  settings: Partial<AppSettings["models"]>;
};

export const STT_CHOICES: ModelChoice[] = [
  {
    id: "whisper-base-en-ggml",
    label: "Whisper base.en (GGML, Metal + ANE)",
    selectLabel: "Whisper base.en — fastest, GGML + Metal + ANE",
    description:
      "Smallest English-only Whisper. Encoder runs on the Apple Neural Engine via the .mlmodelc companion (~3× faster than Metal); decoder runs on Apple Silicon GPU via whisper.cpp + Metal with flash-attention. Best default on Apple Silicon.",
    traits: ["Fastest", "English", "ANE encoder", "Metal decoder"],
    // Includes the .mlmodelc.zip ANE encoder companion: the backend
    // marks it `required: true` whenever this GGML is selected, so
    // the bundle's "Active" badge mirrors the engine's startup gate
    // (`required_all_present`). Without this, users could see
    // "Active" while the engine refuses to boot.
    assetIds: ["whisper_ggml", "whisper_ggml_coreml", "silero_vad"],
    settings: { stt: "whisper-ggml/ggml-base.en.bin", vad: "" },
  },
  {
    id: "whisper-large-v3-turbo-ggml",
    label: "Whisper large-v3-turbo (GGML, Metal + ANE)",
    selectLabel:
      "Whisper large-v3-turbo — accurate, multilingual, GGML + Metal + ANE",
    description:
      "Distilled large-v3 (1.6 GB GGML). Near-large accuracy, multilingual + accented English. Encoder on the Apple Neural Engine (~3× faster than Metal), decoder on Apple Silicon GPU. Pick this on a powerful machine.",
    traits: ["Accurate", "Multilingual", "ANE encoder", "Metal decoder"],
    assetIds: ["whisper_ltv_ggml", "whisper_ltv_ggml_coreml", "silero_vad"],
    settings: { stt: "whisper-ggml/ggml-large-v3-turbo.bin", vad: "" },
  },
  {
    id: "whisper-base-en",
    label: "Whisper base.en (ONNX, fallback)",
    selectLabel: "Whisper base.en — fast, ONNX (CoreML EP)",
    description:
      "ONNX variant of base.en. Encoder runs on the ANE via ORT's CoreML execution provider; decoder on CPU. Use as a fallback if whisper.cpp misbehaves on this machine.",
    traits: ["Fast", "English", "ANE encoder"],
    assetIds: [
      "whisper_encoder",
      "whisper_decoder",
      "whisper_tokenizer",
      "whisper_preprocessor",
      "whisper_config",
      "whisper_generation_config",
      "silero_vad",
    ],
    settings: { stt: "whisper-base.en", vad: "" },
  },
  {
    id: "whisper-large-v3-turbo",
    label: "Whisper large-v3-turbo (ONNX, fallback)",
    selectLabel: "Whisper large-v3-turbo — accurate, ONNX (CoreML EP)",
    description:
      "ONNX large-v3-turbo. Encoder on ANE, decoder on CPU. Fallback when whisper.cpp's GGML variant isn't viable.",
    traits: ["Accurate", "Multilingual", "ANE encoder"],
    assetIds: [
      "whisper_ltv_encoder",
      "whisper_ltv_decoder",
      "whisper_ltv_tokenizer",
      "whisper_ltv_preprocessor",
      "whisper_ltv_config",
      "whisper_ltv_gen_config",
      "silero_vad",
    ],
    settings: { stt: "whisper-large-v3-turbo", vad: "" },
  },
];

export const LLM_CHOICES: ModelChoice[] = [
  {
    id: "qwen3-4b",
    label: "Qwen3 4B",
    selectLabel: "Qwen3 4B — small, tool-capable",
    description:
      "Good balance of speed and tool-use quality on CPU. Best pick for real-time voice response on mid-range hardware.",
    traits: ["Small", "Tool-capable", "CPU"],
    assetIds: ["qwen3_4b_gguf"],
    settings: { llm: "llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf" },
  },
  {
    id: "qwen3-8b",
    label: "Qwen3 8B",
    selectLabel: "Qwen3 8B — better reasoning",
    description:
      "Stronger reasoning and instruction following than 4B. Comfortable on 16 GB RAM. Noticeably slower on CPU.",
    traits: ["Better reasoning", "16 GB RAM", "Slower"],
    assetIds: ["qwen3_8b_gguf"],
    settings: { llm: "llm/Qwen3-8B-Q4_K_M.gguf" },
  },
  {
    id: "qwen3-30b-a3b",
    label: "Qwen3 30B-A3B",
    selectLabel: "Qwen3 30B-A3B — MoE, fast inference",
    description:
      "Mixture-of-Experts with 3B active parameters. Full 30B quality at the inference cost of a ~3B dense model. Best quality-per-token for voice use.",
    traits: ["MoE", "3B active", "32 GB RAM"],
    assetIds: ["qwen3_30b_a3b_gguf"],
    settings: { llm: "llm/Qwen3-30B-A3B-Q4_K_M.gguf" },
  },
  {
    id: "qwen3-32b",
    label: "Qwen3 32B",
    selectLabel: "Qwen3 32B — highest quality",
    description:
      "Dense 32B model. Best overall quality but requires 32+ GB RAM and a fast CPU or GPU. Expect slower voice response.",
    traits: ["Highest quality", "32 GB RAM", "Slow on CPU"],
    assetIds: ["qwen3_32b_gguf"],
    settings: { llm: "llm/Qwen3-32B-Q4_K_M.gguf" },
  },
];

export const TTS_CHOICES: ModelChoice[] = [
  {
    id: "kokoro",
    label: "Kokoro 82M",
    selectLabel: "Kokoro 82M — natural English voice",
    description:
      "High-quality English TTS at a moderate CPU cost. Downloads the model and the af_heart voice. Best default choice.",
    traits: ["Natural", "English", "Moderate CPU"],
    assetIds: ["kokoro_model", "kokoro_voice_af_heart"],
    settings: {
      tts_engine: "kokoro",
      tts_kokoro: "kokoro/model_quantized.onnx",
    },
  },
  {
    id: "chatterbox",
    label: "Chatterbox Turbo (~3.1 GB)",
    selectLabel: "Chatterbox Turbo — voice cloning, English",
    description:
      "MIT-licensed English voice cloning. ~3.1 GB total — each ONNX graph ships with a separate `.onnx_data` weight file that ORT auto-loads when present. After downloading, go to Voices to add a reference recording and activate Chatterbox.",
    traits: ["Voice cloning", "English", "MIT", "3.1 GB"],
    // The four ONNX graphs each ship as a `.onnx` (graph metadata,
    // ~1-2 MB) plus an `.onnx_data` sidecar (the actual tensor
    // weights, hundreds of MB to >1 GB). Without the sidecar files,
    // ORT can load the graph but every weight tensor is empty —
    // model produces noise. Listing both halves of each pair here
    // is what makes the bundle's "Active" badge actually mean
    // "model can run".
    assetIds: [
      "chatterbox_embed_tokens",
      "chatterbox_embed_tokens_data",
      "chatterbox_speech_encoder",
      "chatterbox_speech_encoder_data",
      "chatterbox_language_model",
      "chatterbox_language_model_data",
      "chatterbox_conditional_decoder",
      "chatterbox_conditional_decoder_data",
      "chatterbox_tokenizer",
    ],
    settings: { tts_engine: "chatterbox" },
  },
  {
    id: "chatterbox_multilingual",
    label: "Chatterbox Multilingual (~3.1 GB)",
    selectLabel: "Chatterbox Multilingual — multilingual cloning, slower",
    description:
      "MIT-licensed multilingual voice cloning across 23 languages (English, Spanish, French, German, Japanese, Chinese, Arabic, Hindi, and more). " +
      "Same four-ONNX shape as Turbo but the language_model is ~2× larger to cover the language range, so CPU-only inference runs at ~2-3× real-time on Apple Silicon — expect a few seconds of latency before each response. " +
      "Pick this when multilingual range matters; for English-only, Chatterbox-Turbo is the faster default.",
    traits: ["Voice cloning", "23 languages", "MIT", "3.1 GB", "Slower on CPU"],
    assetIds: [
      "chatterbox_mtl_tokenizer",
      "chatterbox_mtl_embed_tokens",
      "chatterbox_mtl_embed_tokens_data",
      "chatterbox_mtl_speech_encoder",
      "chatterbox_mtl_speech_encoder_data",
      "chatterbox_mtl_language_model",
      "chatterbox_mtl_language_model_data",
      "chatterbox_mtl_conditional_decoder",
      "chatterbox_mtl_conditional_decoder_data",
    ],
    settings: { tts_engine: "chatterbox_multilingual" },
  },
  {
    id: "qwen3_tts",
    label: "Qwen3-TTS Base (~6.3 GB)",
    selectLabel: "Qwen3-TTS — multilingual cloning, slower",
    description:
      "Apache-2.0 streaming voice cloning across 10 languages (English, Spanish, French, German, Portuguese, Italian, Japanese, Korean, Chinese, Russian). " +
      "Better cloning fidelity than Chatterbox in most cases, but the model is GPU-targeted upstream and CPU-only inference runs at ~4× real-time on Apple Silicon — expect noticeable latency before each response. " +
      "Pick this when multilingual range or cloning quality matters more than speed; otherwise Chatterbox-Turbo is the default English path.",
    traits: ["Voice cloning", "10 languages", "Apache 2.0", "6.3 GB", "Slower on CPU"],
    assetIds: [
      "qwen3_tts_speaker_encoder",
      "qwen3_tts_text_embed_proj",
      "qwen3_tts_codec_embed",
      "qwen3_tts_talker_prefill",
      "qwen3_tts_talker_step",
      "qwen3_tts_local_prefill",
      "qwen3_tts_local_step",
      "qwen3_tts_local_lm_head",
      "qwen3_tts_codec_decoder",
      "qwen3_tts_codec_decoder_dynamic",
      "qwen3_tts_vocab",
      "qwen3_tts_merges",
    ],
    settings: { tts_engine: "qwen3_tts" },
  },
  {
    id: "piper",
    label: "Piper Ukrainian medium",
    selectLabel: "Piper medium — fast, lightweight",
    description:
      "Fast legacy voice path. Lower quality than Kokoro, but quick to load and useful on weaker CPUs.",
    traits: ["Fast", "Lightweight", "Legacy"],
    assetIds: ["piper_voice", "piper_voice_config"],
    settings: {
      tts_engine: "piper",
      tts_piper: "piper/uk_UA-ukrainian_tts-medium/voice.onnx",
    },
  },
];

// All three sections live on the Models page — Models is the single
// home for "what files are on disk" and "which bundle is active."
export const ALL_SECTION_CONFIGS = [
  { sectionId: "stt", sectionLabel: "STT", label: "Speech to text", choices: STT_CHOICES },
  { sectionId: "llm", sectionLabel: "LLM", label: "Assistant", choices: LLM_CHOICES },
  { sectionId: "tts", sectionLabel: "TTS", label: "Text to speech", choices: TTS_CHOICES },
] as const;

export type SectionId = (typeof ALL_SECTION_CONFIGS)[number]["sectionId"];

/// Sections whose Apply button only downloads files (doesn't write
/// the bundle's `settings` patch or trigger an engine reinit).
/// Empty today — every section's Apply now both downloads AND
/// activates. The set is kept around so it's a one-line change to
/// take a section off the activation path again if needed.
export const DOWNLOAD_ONLY_SECTIONS = new Set<SectionId>();

// Build a static asset-id → sectionId map for routing progress events.
export const ASSET_SECTION_MAP = new Map<string, SectionId>();
ALL_SECTION_CONFIGS.forEach(({ sectionId, choices }) => {
  choices.forEach((choice) => {
    choice.assetIds.forEach((id) => ASSET_SECTION_MAP.set(id, sectionId));
  });
});

export function mustFind(choices: ModelChoice[], id: string): ModelChoice {
  return choices.find((c) => c.id === id) ?? choices[0];
}

export function choiceFromSetting(
  choices: ModelChoice[],
  setting: string,
): string {
  return (
    choices.find((c) =>
      Object.values(c.settings).some((v) => v === setting),
    )?.id ?? choices[0].id
  );
}

export function isChoiceActive(
  choice: ModelChoice,
  models: ModelSettings,
): boolean {
  return Object.entries(choice.settings).every(
    ([k, v]) => models[k as keyof ModelSettings] === v,
  );
}

export function formatBytes(bytes: number): string {
  if (bytes === 0) return "—";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  if (bytes < 1024 * 1024 * 1024)
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}
