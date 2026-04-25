// Talk page — main view. Layout:
//   ┌──────────────────────────────────────────┐
//   │   ConversationLog (scrolls)              │
//   │                                          │
//   ├──────────────────────────────────────────┤
//   │              [ MicButton ]               │
//   └──────────────────────────────────────────┘

import { useCallback, useMemo } from "react";
import { useEngine } from "../../hooks/useEngine";
import { useConversation } from "../../hooks/useEvents";
import type { MicState } from "./MicButton";
import { MicButton } from "./MicButton";
import { ConversationLog } from "./ConversationLog";

export function TalkPage() {
  // Initialization is handled at the App level (auto-fires on mount).
  // The mic button here is purely start/end.
  const { start, end, pending } = useEngine();
  const { entries, partial, audioLevel, status } = useConversation();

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
    <div className="flex-1 flex flex-col min-h-0 pt-5">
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
      <div className="flex-shrink-0 flex justify-center px-6 pt-2 pb-6">
        <MicButton
          state={micState}
          audioLevel={audioLevel}
          pending={pending}
          onClick={onMicClick}
          caption={caption}
        />
      </div>
    </div>
  );
}

function deriveMicState(
  status: ReturnType<typeof useConversation>["status"],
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
