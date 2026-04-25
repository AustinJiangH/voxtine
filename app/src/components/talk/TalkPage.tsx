// Talk page — main view. Layout:
//   ┌──────────────────────────────────────────┐
//   │                                          │
//   │       [ ConversationLog (scrolls) ]      │
//   │                                          │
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
import "./TalkPage.css";

export function TalkPage() {
  const { initialize, start, end, pending } = useEngine();
  const { entries, partial, audioLevel, status } = useConversation();

  const micState: MicState = useMemo(() => deriveMicState(status, partial), [status, partial]);

  const onMicClick = useCallback(async () => {
    if (status.kind === "uninitialized") {
      await initialize({
        greeting: "Hi, how can I help you today?",
        fillerEnabled: true,
      });
      return;
    }
    if (status.kind === "ready") {
      await start();
      return;
    }
    if (status.kind === "active") {
      await end();
      return;
    }
    // loading / error: ignore
  }, [status, initialize, start, end]);

  const caption = (() => {
    if (status.kind === "uninitialized") return "Tap to load engine";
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
    <div className="talk">
      <ConversationLog
        entries={entries}
        partial={partial}
        emptyHint={
          status.kind === "uninitialized"
            ? "Tap the microphone to load models. The first run takes a few seconds."
            : status.kind === "ready"
              ? "Models warm. Tap the mic to start a conversation."
              : undefined
        }
      />
      <div className="talk__dock">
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
      // partial transcript means user is currently speaking
      if (partial) return "listening";
      // No specific signal for "thinking" vs "speaking" yet — surface
      // "listening" as the steady state during active. A future
      // enhancement: drive thinking/speaking via TtsSynthesisStarted /
      // TtsChunkReady events tracked in the conversation reducer.
      return "listening";
  }
}
