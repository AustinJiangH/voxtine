// Talk page — main view. Layout:
//   ┌──────────────────────────────────────────┐
//   │   ConversationLog (scrolls)              │
//   │                                          │
//   ├──────────────────────────────────────────┤
//   │              [ MicButton ]               │
//   └──────────────────────────────────────────┘

import { useCallback, useEffect, useMemo, useState } from "react";
import { useEngineCtx } from "../../hooks/EngineProvider";
import type { ConversationState } from "../../hooks/useEvents";
import { checkMicPermission, type MicPermission } from "../../lib/tauri";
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

  const [micPerm, setMicPerm] = useState<MicPermission | null>(null);

  useEffect(() => {
    checkMicPermission().then(setMicPerm).catch(() => {});
  }, []);

  // Re-check when engine errors — could be a fresh denial.
  useEffect(() => {
    if (status.kind === "error") {
      checkMicPermission().then(setMicPerm).catch(() => {});
    }
  }, [status.kind]);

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
      {(micPerm === "denied" || micPerm === "restricted") && (
        <div className="mx-4 mt-4 flex items-center gap-3 rounded-[10px] border border-[var(--color-danger)] bg-[var(--color-danger)]/8 px-4 py-3">
          <div className="flex-1 min-w-0">
            <p className="m-0 text-[13px] font-medium text-[var(--color-danger)]">
              Microphone access required
            </p>
            <p className="m-0 mt-0.5 text-[12px] text-[var(--color-text-secondary)]">
              {micPerm === "restricted"
                ? "Microphone access is restricted by your organisation or parental controls."
                : "Voixtin needs microphone access to hear you. System Settings has been opened — enable access, then restart the app."}
            </p>
          </div>
          {micPerm === "denied" && (
            <button
              onClick={() => checkMicPermission().then(setMicPerm)}
              className="shrink-0 rounded-[6px] border border-[var(--color-danger)] px-3 py-1.5 text-[11px] font-medium text-[var(--color-danger)] hover:bg-[var(--color-danger)]/10"
            >
              Open Settings
            </button>
          )}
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
