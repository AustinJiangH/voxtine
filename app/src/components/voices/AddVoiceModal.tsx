// Modal: add a new voice from a user-uploaded reference clip.
//
// We accept .wav / .mp3 / .flac as MIME hints in the file picker but
// only WAV is wired through end-to-end for v1. mp3/flac selections
// surface a "WAV recommended" hint — the backend's magic-byte sniff
// will reject non-WAV bytes on submit, which is the loadbearing
// guard. Auto-conversion is a follow-up.
//
// Recording a clip directly in the app is deferred (see PR5
// "what's OUT"); we deliberately don't expose a record button here
// to avoid implying it's coming this milestone.

import { useState } from "react";
import {
  addVoiceFromUpload,
  type VoiceEngineKind,
  type VoiceManifest,
} from "../../lib/tauri";
import { CloseIcon } from "../chrome/icons";

interface Props {
  onClose: () => void;
  onCreated: (m: VoiceManifest) => void;
}

const ENGINE_OPTIONS: Array<{ value: VoiceEngineKind; label: string; hint: string }> = [
  {
    value: "chatterbox",
    label: "Chatterbox (cloning)",
    hint: "Clones the speaker from a 5–15 s reference. Needs an accurate transcript.",
  },
  {
    value: "chatterbox_multilingual",
    label: "Chatterbox Multilingual (cloning, 23 languages)",
    hint: "Clones the speaker from a 5–15 s reference. 23 languages supported. Transcript optional.",
  },
  {
    value: "qwen3_tts",
    label: "Qwen3-TTS (cloning, multilingual)",
    hint: "Clones the speaker from a 5–15 s reference. 10 languages supported. Transcript optional.",
  },
  {
    value: "kokoro",
    label: "Kokoro (preset)",
    hint: "Use the voice name as a Kokoro preset id (e.g. af_bella). Transcript optional.",
  },
  {
    value: "sine",
    label: "Sine (smoke test)",
    hint: "Synthesizer test tone. No real speech — useful for verifying the pipeline.",
  },
];

// Common-then-extra-Chatterbox-Multilingual languages. The 11
// originally listed entries cover the Qwen3-TTS overlap (10 langs)
// plus en-US / en-GB BCP-47 subtags. The next 14 cover
// Chatterbox-Multilingual's 23-language set: ar / hi / sw / tr / pl /
// nl / el / fi / he / id / ms / no / da. Engines that don't recognise
// a tag fall back to English at engine-build time with a warning.
const LANGUAGE_OPTIONS: Array<{ value: string; label: string }> = [
  { value: "en", label: "English" },
  { value: "en-US", label: "English (US)" },
  { value: "en-GB", label: "English (UK)" },
  { value: "es", label: "Spanish" },
  { value: "fr", label: "French" },
  { value: "de", label: "German" },
  { value: "it", label: "Italian" },
  { value: "pt", label: "Portuguese" },
  { value: "ja", label: "Japanese" },
  { value: "ko", label: "Korean" },
  { value: "zh", label: "Chinese" },
  // Chatterbox Multilingual additions:
  { value: "ar", label: "Arabic" },
  { value: "hi", label: "Hindi" },
  { value: "sw", label: "Swahili" },
  { value: "tr", label: "Turkish" },
  { value: "pl", label: "Polish" },
  { value: "nl", label: "Dutch" },
  { value: "el", label: "Greek" },
  { value: "fi", label: "Finnish" },
  { value: "he", label: "Hebrew" },
  { value: "id", label: "Indonesian" },
  { value: "ms", label: "Malay" },
  { value: "no", label: "Norwegian" },
  { value: "da", label: "Danish" },
];

export function AddVoiceModal({ onClose, onCreated }: Props) {
  const [name, setName] = useState("");
  const [transcript, setTranscript] = useState("");
  const [engine, setEngine] = useState<VoiceEngineKind>("chatterbox");
  const [language, setLanguage] = useState<string>("en");
  const [file, setFile] = useState<File | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fileNameLooksWav =
    file !== null && file.name.toLowerCase().endsWith(".wav");
  const transcriptRequired = engine === "chatterbox";
  const canSubmit =
    !submitting &&
    name.trim().length > 0 &&
    file !== null &&
    (!transcriptRequired || transcript.trim().length > 0);

  const onSubmit = async () => {
    if (!canSubmit || !file) return;
    // Pre-flight size check — backend caps at 50 MB but failing fast
    // here saves a multi-second base64-encoded IPC roundtrip on a fat
    // upload. Voice refs are typically 100KB–1MB.
    const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;
    if (file.size > MAX_UPLOAD_BYTES) {
      setError(
        `File is ${(file.size / (1024 * 1024)).toFixed(1)} MB — the limit is 50 MB. Trim the clip; references should be under 30 s.`,
      );
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const buf = await file.arrayBuffer();
      const m = await addVoiceFromUpload({
        name: name.trim(),
        audioBytes: new Uint8Array(buf),
        transcript: transcript.trim(),
        engine,
        language: language || null,
      });
      onCreated(m);
    } catch (e) {
      console.error("add voice failed", e);
      setError(String(e));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <ModalShell onClose={onClose} title="Add voice">
      <div className="flex flex-col gap-4">
        <Field
          label="Name"
          hint="What you'll call this voice in the picker. For Kokoro, this is the preset voice id."
        >
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Morgan"
            className="w-full px-3 py-2 rounded-[8px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[13px] text-[var(--color-text-primary)] focus:border-[var(--color-accent)] focus:outline-none focus:ring-2 focus:ring-[var(--color-accent-soft)]"
          />
        </Field>

        <Field label="Engine">
          <select
            value={engine}
            onChange={(e) => setEngine(e.target.value as VoiceEngineKind)}
            className="w-full px-3 py-2 rounded-[8px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[13px] focus:border-[var(--color-accent)] focus:outline-none focus:ring-2 focus:ring-[var(--color-accent-soft)]"
          >
            {ENGINE_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
          <p className="m-0 mt-1 text-[11px] text-[var(--color-text-tertiary)]">
            {ENGINE_OPTIONS.find((o) => o.value === engine)?.hint}
          </p>
        </Field>

        <Field
          label="Reference audio"
          hint="A short (5–15 s) clip of the voice you want to clone. WAV recommended."
        >
          <input
            type="file"
            accept=".wav,.mp3,.flac,audio/wav,audio/x-wav,audio/mpeg,audio/flac"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="text-[12px] text-[var(--color-text-secondary)] file:mr-3 file:px-3 file:py-1.5 file:rounded-[8px] file:border-0 file:text-[12px] file:font-medium file:bg-[var(--color-accent-soft)] file:text-[var(--color-accent)] hover:file:bg-[var(--color-accent-soft)] cursor-pointer"
          />
          {file && !fileNameLooksWav && (
            <p className="m-0 mt-1 text-[11px] text-[var(--color-warn)]">
              {file.name} doesn't end in .wav — only WAV files are supported in
              v1. Convert to WAV (e.g. via Audacity) first.
            </p>
          )}
          {file && fileNameLooksWav && (
            <p className="m-0 mt-1 text-[11px] text-[var(--color-text-tertiary)]">
              {file.name} ({formatBytes(file.size)})
            </p>
          )}
        </Field>

        <Field
          label={transcriptRequired ? "Transcript (required)" : "Transcript"}
          hint={
            transcriptRequired
              ? "Type exactly what's said in the reference clip. Cloning quality depends on transcript accuracy."
              : "Optional. Used by some engines as a hint; ignored by Kokoro presets."
          }
        >
          <textarea
            value={transcript}
            onChange={(e) => setTranscript(e.target.value)}
            placeholder={
              transcriptRequired
                ? "The quick brown fox jumps over the lazy dog."
                : ""
            }
            rows={3}
            className="w-full px-3 py-2 rounded-[8px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[13px] text-[var(--color-text-primary)] focus:border-[var(--color-accent)] focus:outline-none focus:ring-2 focus:ring-[var(--color-accent-soft)] resize-y leading-snug font-[inherit]"
          />
        </Field>

        <Field label="Language">
          <select
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
            className="w-full px-3 py-2 rounded-[8px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[13px] focus:border-[var(--color-accent)] focus:outline-none focus:ring-2 focus:ring-[var(--color-accent-soft)]"
          >
            {LANGUAGE_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
        </Field>

        {error && (
          <p className="m-0 text-[12px] text-[var(--color-danger)]">
            {error}
          </p>
        )}

        <div className="flex items-center justify-end gap-2 mt-2">
          <button
            onClick={onClose}
            disabled={submitting}
            className="px-3.5 py-1.5 rounded-[10px] text-[12px] font-medium text-[var(--color-text-secondary)] hover:bg-[var(--color-accent-soft)] disabled:opacity-50"
          >
            Cancel
          </button>
          <button
            onClick={onSubmit}
            disabled={!canSubmit}
            className="px-4 py-1.5 rounded-[10px] text-[12px] font-medium bg-[var(--color-accent)] text-white hover:bg-[var(--color-accent-hover)] disabled:opacity-50"
          >
            {submitting ? "Saving…" : "Save voice"}
          </button>
        </div>
      </div>
    </ModalShell>
  );
}

// ---- Shared modal primitives ------------------------------------

export function ModalShell({
  title,
  onClose,
  children,
}: {
  title: string;
  onClose: () => void;
  children: React.ReactNode;
}) {
  return (
    <div
      className="fixed inset-0 z-[200] flex items-center justify-center p-6"
      onMouseDown={(e) => {
        // Click-on-backdrop closes; clicks inside the dialog don't.
        if (e.target === e.currentTarget) onClose();
      }}
      style={{ backgroundColor: "rgba(0, 0, 0, 0.4)" }}
    >
      <div
        className="glass-1 max-w-[560px] w-full rounded-[16px] flex flex-col overflow-hidden"
        style={{
          // Cap height so the modal scrolls internally on small
          // windows rather than overflowing the viewport.
          maxHeight: "calc(100vh - 48px)",
        }}
      >
        <header className="flex items-center justify-between px-5 py-3 border-b border-[var(--color-hairline)]">
          <h3 className="m-0 text-[16px] font-semibold">{title}</h3>
          <button
            onClick={onClose}
            className="p-1 rounded-[6px] text-[var(--color-text-tertiary)] hover:bg-[var(--color-accent-soft)] hover:text-[var(--color-text-secondary)]"
            title="Close"
          >
            <CloseIcon />
          </button>
        </header>
        <div className="flex-1 overflow-y-auto p-5">{children}</div>
      </div>
    </div>
  );
}

export function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="flex flex-col gap-1.5">
      <label className="text-[12px] uppercase tracking-[0.06em] font-semibold text-[var(--color-text-tertiary)]">
        {label}
      </label>
      {hint && (
        <p className="m-0 -mt-0.5 mb-1 text-[11px] text-[var(--color-text-tertiary)] leading-snug">
          {hint}
        </p>
      )}
      {children}
    </div>
  );
}

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}
