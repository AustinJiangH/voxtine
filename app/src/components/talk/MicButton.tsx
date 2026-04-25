// Big mic button. Sits at the bottom of the Talk page. State drives:
//   - color / glow
//   - inner ripple count + speed
//   - icon (mic vs stop)
//   - click handler (start vs end)
//
// audioLevel (0–1) drives the active outer ring scale during
// listening so the button visibly reacts to the user's voice.

import { MicIcon, StopIcon } from "../chrome/icons";
import "./MicButton.css";

export type MicState =
  | "uninitialized"
  | "loading"
  | "ready"
  | "listening"
  | "thinking"
  | "speaking"
  | "error";

interface Props {
  state: MicState;
  audioLevel?: number;
  pending?: boolean;
  onClick: () => void;
  /** Optional caption above the button — e.g. "Click to start" */
  caption?: string;
}

const STATE_LABEL: Record<MicState, string> = {
  uninitialized: "Initialize first",
  loading: "Loading…",
  ready: "Tap to start",
  listening: "Listening…",
  thinking: "Thinking…",
  speaking: "Speaking…",
  error: "Engine error",
};

export function MicButton({ state, audioLevel = 0, pending, onClick, caption }: Props) {
  const isActive = state === "listening" || state === "speaking" || state === "thinking";
  const disabled = pending || state === "loading" || state === "uninitialized" || state === "error";

  // Map level (0–1) to ring scale (1.0–1.35). Constants kept here, not
  // in CSS, because they need to feed an inline style on the ring.
  const ringScale = 1 + Math.min(0.35, Math.max(0, audioLevel) * 0.35);

  return (
    <div className="mic">
      <div className="mic__caption">{caption ?? STATE_LABEL[state]}</div>
      <button
        className={`mic__button mic__button--${state}`}
        onClick={onClick}
        disabled={disabled}
        aria-label={isActive ? "End conversation" : "Start conversation"}
      >
        {/* Animated outer ring(s). Scale + opacity are state-driven. */}
        <span
          className="mic__ring mic__ring--outer"
          style={{ transform: `translate(-50%, -50%) scale(${ringScale})` }}
        />
        <span className="mic__ring mic__ring--mid" />
        <span className="mic__ring mic__ring--inner" />
        <span className="mic__core">
          {isActive ? <StopIcon width={28} height={28} /> : <MicIcon width={28} height={28} />}
        </span>
      </button>
    </div>
  );
}
