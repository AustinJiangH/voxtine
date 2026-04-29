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

export function TalkPage() {
  // Initialization is handled at the App level (auto-fires on mount).
  // The mic button here is purely start/end.
  const { engine, conversation } = useEngineCtx();
  const { start, end, pending } = engine;
  const { entries, partial, audioLevel, status } = conversation;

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
