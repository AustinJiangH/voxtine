// Big mic button. Sits at the bottom of the Talk page. State drives
// color/glow/icon and the ripple/spin/pulse animations defined in
// `index.css`. `audioLevel` (0–1) scales the active outer ring so
// the button visibly reacts to the user's voice.

import { MicIcon, StopIcon } from "../ui/icons";

// Single source of truth for mic states + their per-state UI data.
// Adding a state means adding one entry here; everything (label,
// button class, the MicState type, the `mic-state-*` CSS modifier)
// derives from this object.
const MIC_STATES = {
  uninitialized: {
    label: "Getting ready…",
    buttonClass:
      "bg-[var(--color-surface-1)] text-[var(--color-text-tertiary)] border-[var(--color-hairline)]",
  },
  loading: {
    label: "Loading…",
    buttonClass:
      "bg-[var(--color-surface-1)] text-[var(--color-text-tertiary)] border-[var(--color-hairline)]",
  },
  ready: {
    label: "Tap the mic to talk",
    buttonClass:
      "bg-[var(--color-accent)] text-white border-transparent shadow-[inset_0_1px_0_rgba(255,255,255,0.3),var(--shadow-orb)] hover:bg-[var(--color-accent-hover)]",
  },
  listening: {
    label: "Listening…",
    buttonClass:
      "bg-[var(--color-accent)] text-white border-transparent shadow-[inset_0_1px_0_rgba(255,255,255,0.3),var(--shadow-orb)]",
  },
  thinking: {
    label: "Thinking…",
    buttonClass:
      "bg-[var(--color-surface-1)] text-[var(--color-accent)] border-[var(--color-hairline)]",
  },
  speaking: {
    label: "Speaking…",
    buttonClass:
      "bg-[var(--color-accent)] text-white border-transparent",
  },
  error: {
    label: "Something went wrong",
    buttonClass: "bg-[var(--color-danger)] text-white border-transparent",
  },
} as const;

export type MicState = keyof typeof MIC_STATES;

interface Props {
  state: MicState;
  audioLevel?: number;
  pending?: boolean;
  onClick: () => void;
  caption?: string;
}

export function MicButton({ state, audioLevel = 0, pending, onClick, caption }: Props) {
  const meta = MIC_STATES[state];
  const isActive = state === "listening" || state === "speaking" || state === "thinking";
  const disabled =
    pending ||
    state === "loading" ||
    state === "uninitialized" ||
    state === "error";

  // Map level (0–1) to ring scale (1.0–1.35) for the listening state.
  const ringScale = 1 + Math.min(0.35, Math.max(0, audioLevel) * 0.35);

  return (
    <div className={`flex flex-col items-center gap-4 py-6 mic-state-${state}`}>
      <div className="text-[13px] text-[var(--color-text-secondary)] font-medium h-[18px] tracking-[0.01em]">
        {caption ?? meta.label}
      </div>
      <button
        onClick={onClick}
        disabled={disabled}
        aria-label={isActive ? "End conversation" : "Start conversation"}
        className={`relative w-24 h-24 rounded-full border flex items-center justify-center transition-[background,color,transform,box-shadow] duration-[240ms] ease-[cubic-bezier(0.16,1,0.3,1)] backdrop-blur-[20px] [-webkit-backdrop-filter:blur(20px)_saturate(180%)] [backdrop-filter:blur(20px)_saturate(180%)] hover:enabled:scale-[1.03] active:enabled:scale-[0.97] disabled:opacity-50 disabled:cursor-not-allowed shadow-[inset_0_1px_0_var(--color-highlight-top),var(--shadow-2)] ${meta.buttonClass}`}
      >
        <span
          className="mic-ring mic-ring--outer"
          style={{ transform: `translate(-50%, -50%) scale(${ringScale})` }}
        />
        <span className="mic-ring mic-ring--mid" />
        <span className="mic-ring mic-ring--inner" />
        <span className="relative z-[2] flex items-center justify-center">
          {isActive ? (
            <StopIcon width={28} height={28} />
          ) : (
            <MicIcon width={28} height={28} />
          )}
        </span>
      </button>
    </div>
  );
}
