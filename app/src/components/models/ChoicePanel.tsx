// Single model-section card on the Models page. Shows the section
// label as a small badge, a select dropdown of choices, an Active /
// Downloaded indicator or a Use / Download action button, the
// chosen bundle's description, and tone-classified trait chips.
//
// Layered design (top to bottom, decreasing visual weight):
//   1. Section label + selector + state badge / action — the row
//      that anchors which pipeline stage and what's currently picked.
//   2. Description prose.
//   3. Trait chips. Tiered by tone:
//        - "strength" (fastest / accurate / MoE / cloning) →
//          accent-tinted, more saturated.
//        - "caveat" (RAM requirements / slow on CPU) →
//          warn-tinted so the user notices resource costs before
//          committing.
//        - default → muted neutral.

import type { ModelDownloadProgress } from "../../lib/tauri";
import { GlassSelect } from "../ui/GlassControls";
import { type ModelChoice, formatBytes, mustFind } from "./catalog";

interface ChoicePanelProps {
  label: string;
  value: string;
  choices: ModelChoice[];
  missingCount: number;
  isActive: boolean;
  /// True for sections whose Apply only downloads — no settings
  /// patch, no engine reinit.
  downloadOnly: boolean;
  downloading: boolean;
  progress: ModelDownloadProgress | null;
  error: string;
  onChange: (v: string) => void;
  onApply: () => void;
}

export function ChoicePanel({
  label,
  value,
  choices,
  missingCount,
  isActive,
  downloadOnly,
  downloading,
  progress,
  error,
  onChange,
  onApply,
}: ChoicePanelProps) {
  const choice = mustFind(choices, value);
  const fullyDownloaded = missingCount === 0;
  const showActiveBadge = !downloadOnly && isActive && fullyDownloaded;
  const showDownloadedBadge = downloadOnly && fullyDownloaded;

  return (
    <section className="rounded-[10px] border border-[var(--color-hairline)] bg-[var(--color-surface-0)] p-4">
      <div className="mb-3 flex items-center gap-3">
        <span className="shrink-0 rounded-[4px] bg-[var(--color-hairline)] px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-[0.08em] text-[var(--color-text-secondary)]">
          {label}
        </span>
        <div className="min-w-0 flex-1">
          <GlassSelect
            value={value}
            onChange={onChange}
            options={choices.map((item) => ({
              value: item.id,
              label: item.selectLabel,
            }))}
          />
        </div>
        {showActiveBadge ? (
          <span className="shrink-0 inline-flex items-center gap-1 rounded-[6px] bg-[color-mix(in_oklab,var(--color-ok)_16%,transparent)] px-2 py-1 text-[11px] font-semibold text-[var(--color-ok)]">
            <span className="w-1.5 h-1.5 rounded-full bg-[var(--color-ok)]" />
            Active
          </span>
        ) : showDownloadedBadge ? (
          <span className="shrink-0 rounded-[6px] bg-[var(--color-hairline)] px-2 py-1 text-[11px] font-medium text-[var(--color-text-tertiary)]">
            Downloaded
          </span>
        ) : (
          <button
            onClick={onApply}
            disabled={downloading}
            className="shrink-0 rounded-[6px] bg-[var(--color-accent)] px-3 py-1.5 text-[12px] font-semibold text-white hover:bg-[var(--color-accent-hover)] disabled:opacity-50"
            title={
              isActive && missingCount > 0
                ? "Selected — but files are missing. Click to download."
                : missingCount > 0
                  ? "Download the files for this choice"
                  : "Switch to this choice"
            }
          >
            {downloading
              ? "Downloading…"
              : missingCount > 0
                ? `Download${isActive ? ` (${missingCount} missing)` : ""}`
                : "Use"}
          </button>
        )}
      </div>

      <p className="m-0 text-[13px] leading-relaxed text-[var(--color-text-secondary)]">
        {choice.description}
      </p>

      <div className="mt-3 flex flex-wrap gap-1.5">
        {choice.traits.map((trait) => (
          <TraitChip key={trait} trait={trait} />
        ))}
      </div>

      {downloading && (
        <div className="mt-4">
          <div className="h-1.5 overflow-hidden rounded-[999px] bg-[var(--color-hairline)]">
            <div
              className="h-full rounded-[999px] bg-[var(--color-accent)] transition-[width] duration-200"
              style={{
                width: progress
                  ? `${Math.round(
                      progress.bytesTotal > 0
                        ? (progress.bytesDownloaded / progress.bytesTotal) * 100
                        : (progress.completed / Math.max(progress.total, 1)) * 100,
                    )}%`
                  : "0%",
              }}
            />
          </div>
          <p className="m-0 mt-1.5 text-[12px] text-[var(--color-text-secondary)]">
            {progress ? (
              <>
                {progress.state}: {progress.label}
                {progress.bytesTotal > 0 && (
                  <span className="ml-2 text-[var(--color-text-tertiary)]">
                    {formatBytes(progress.bytesDownloaded)} /{" "}
                    {formatBytes(progress.bytesTotal)}
                  </span>
                )}
              </>
            ) : (
              "Starting download…"
            )}
          </p>
        </div>
      )}

      {error && (
        <p className="m-0 mt-2 text-[12px] text-[var(--color-danger)]">
          {error}
        </p>
      )}
    </section>
  );
}

/// Trait classification. Strengths read in accent blue; caveats
/// (RAM requirements, "slow on CPU") read in warn yellow so the
/// user notices resource costs before committing. Everything else
/// is a muted neutral pill.
function classifyTrait(trait: string): "strength" | "caveat" | "default" {
  if (/\b(slow|slower|RAM|legacy)\b/i.test(trait)) return "caveat";
  if (
    /^(fastest|fast|accurate|highest quality|better reasoning|natural|moe|voice cloning|tool-capable)/i.test(
      trait,
    )
  )
    return "strength";
  return "default";
}

function TraitChip({ trait }: { trait: string }) {
  const tone = classifyTrait(trait);
  const cls =
    tone === "strength"
      ? "bg-[var(--color-accent-soft)] text-[var(--color-accent)] border-transparent"
      : tone === "caveat"
        ? "bg-[color-mix(in_oklab,var(--color-warn)_14%,transparent)] text-[var(--color-warn)] border-transparent"
        : "bg-transparent text-[var(--color-text-tertiary)] border-[var(--color-hairline)]";
  return (
    <span
      className={`rounded-[5px] border px-1.5 py-0.5 text-[10.5px] font-medium uppercase tracking-[0.04em] ${cls}`}
    >
      {trait}
    </span>
  );
}
