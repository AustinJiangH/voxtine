// Talk page — main view. Layout:
//   ┌──────────────────────────────────────────┐
//   │   ConversationLog (scrolls)              │
//   │                                          │
//   ├──────────────────────────────────────────┤
//   │              [ MicButton ]               │
//   └──────────────────────────────────────────┘

import { useCallback, useMemo } from "react";
import { useEngineCtx } from "../../hooks/EngineProvider";
import type { ConversationState } from "../../hooks/useEvents";
import { VoicePicker } from "../voices/VoicePicker";
import type { MicState } from "./MicButton";
import { MicButton } from "./MicButton";
import { ConversationLog } from "./ConversationLog";

export function TalkPage({
  onGoToModels,
}: {
  /** App-shell hook: switches the visible page to the Models view.
   * Used by the "models not ready" banner so the user can navigate
   * to the Models page in one click. */
  onGoToModels?: () => void;
} = {}) {
  // Initialization is handled at the App level (auto-fires on mount
  // when modelGate.requiredAllPresent is true). The mic button here
  // is purely start/end.
  const { engine, conversation, modelGate } = useEngineCtx();
  const { start, end, pending } = engine;
  const { entries, partial, audioLevel, status } = conversation;

  // Models-not-ready banner: visible only when the gate has probed
  // (`ready`) AND something required is missing. We don't show it on
  // the brief tick before the gate's first probe lands — that would
  // flash the banner on every cold start while we're still checking.
  const modelsNotReady = modelGate.ready && !modelGate.requiredAllPresent;

  const micState: MicState = useMemo(
    () => deriveMicState(status, partial),
    [status, partial],
  );

  const onMicClick = useCallback(async () => {
    if (status.kind === "ready") {
      await start();
      return;
    }
    if (status.kind === "active") {
      await end();
      return;
    }
    // uninitialized / loading / error — nothing to do; auto-init is
    // running, status will progress on its own.
  }, [status, start, end]);

  const caption = (() => {
    if (status.kind === "uninitialized") return "Preparing engine…";
    if (status.kind === "loading") return `${status.phase} · ${status.pct}%`;
    if (status.kind === "error") return status.message;
    if (status.kind === "ready") return "Tap to start talking";
    if (status.kind === "active") {
      if (micState === "thinking") return "Thinking…";
      if (micState === "speaking") return "Speaking…";
      return "Listening…";
    }
    return undefined;
  })();

  return (
    // The Talk page fills its parent (the main panel). Conversation
    // scrolls underneath; mic button floats above it at the bottom.
    <div className="flex-1 flex flex-col min-h-0 relative">
      {/* Floating voice picker. Hidden when the library is empty
       * (the picker self-hides) so a fresh install doesn't show an
       * empty control. Positioned top-right so it doesn't clash
       * with the conversation log's flow. */}
      <div className="absolute top-3 right-4 z-10 pointer-events-auto">
        <VoicePicker />
      </div>
      {modelsNotReady && (
        <div className="absolute top-3 left-4 right-32 z-10 pointer-events-auto">
          <div className="rounded-[8px] border border-[var(--color-warn)] bg-[var(--color-warn)]/10 px-3 py-2.5 flex items-center gap-3">
            <div className="min-w-0 flex-1">
              <p className="m-0 text-[13px] font-medium">
                Required models aren't downloaded yet.
              </p>
              <p className="m-0 mt-0.5 text-[12px] text-[var(--color-text-secondary)]">
                The engine can't start until you download the models for
                your chosen STT / LLM / TTS.
              </p>
            </div>
            {onGoToModels && (
              <button
                onClick={onGoToModels}
                className="shrink-0 rounded-[6px] bg-[var(--color-accent)] px-3 py-1.5 text-[12px] font-medium text-white hover:bg-[var(--color-accent-hover)]"
              >
                Open Models
              </button>
            )}
          </div>
        </div>
      )}
      <ConversationLog
        entries={entries}
        partial={partial}
        emptyHint={
          status.kind === "uninitialized" || status.kind === "loading"
            ? "Loading models — first run takes a few seconds."
            : status.kind === "ready"
              ? "Models warm. Tap the mic to start a conversation."
              : status.kind === "error"
                ? `Engine error: ${status.message}`
                : undefined
        }
      />
      {/* Floating mic dock — absolutely positioned so the conversation
       * scrolls underneath. Slight backdrop fade at the dock's top
       * edge so bubbles don't read as "behind glass" abruptly. */}
      <div className="absolute left-0 right-0 bottom-0 flex justify-center pointer-events-none pb-5">
        <div className="pointer-events-auto">
          <MicButton
            state={micState}
            audioLevel={audioLevel}
            pending={pending}
            onClick={onMicClick}
            caption={caption}
          />
        </div>
      </div>
    </div>
  );
}

function deriveMicState(
  status: ConversationState["status"],
  partial: string,
): MicState {
  switch (status.kind) {
    case "uninitialized":
      return "uninitialized";
    case "loading":
      return "loading";
    case "ready":
      return "ready";
    case "error":
      return "error";
    case "active":
      if (partial) return "listening";
      return "listening";
  }
}
