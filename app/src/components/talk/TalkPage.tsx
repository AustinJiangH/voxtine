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
import { VoicePicker } from "../voices/VoicePicker";
import { ModalShell } from "../voices/AddVoiceModal";
import type { MicState } from "./MicButton";
import { MicButton } from "./MicButton";
import { ConversationLog } from "./ConversationLog";

export function TalkPage({
  onGoToModels,
}: {
  /** App-shell hook: switches the visible page to the Models view.
   * Used by the missing-models dialog so the user can navigate to
   * the Models page in one click. */
  onGoToModels?: () => void;
} = {}) {
  // Initialization is handled at the App level (auto-fires on mount
  // when modelGate.requiredAllPresent is true). The mic button here
  // is purely start/end.
  const { engine, conversation, modelGate } = useEngineCtx();
  const { start, end, pending } = engine;
  const { entries, partial, audioLevel, status } = conversation;

  // Missing-models dialog: visible only when the gate has probed
  // (`ready`) AND something required isn't on disk. Tracked with a
  // local "dismissed" flag so the user can close it to look around;
  // it re-arms when the gate's `requiredAllPresent` flips back to
  // false (e.g. they delete a model on the Models page and come
  // back) and on initial mount.
  const modelsNotReady = modelGate.ready && !modelGate.requiredAllPresent;
  const [dialogDismissed, setDialogDismissed] = useState(false);
  // If the gate flips to "all present" (e.g. download completed
  // while user was on Models page), reset the dismiss state so the
  // dialog re-arms next time models go missing.
  useEffect(() => {
    if (modelGate.requiredAllPresent && dialogDismissed) {
      setDialogDismissed(false);
    }
  }, [modelGate.requiredAllPresent, dialogDismissed]);
  const showMissingModelsDialog = modelsNotReady && !dialogDismissed;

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
      {showMissingModelsDialog && (
        <MissingModelsDialog
          onClose={() => setDialogDismissed(true)}
          onGoToModels={onGoToModels}
        />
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

/// Centered dialog shown when the user lands on Talk but at least
/// one required model isn't downloaded. Reuses `ModalShell` for the
/// glass styling + click-backdrop-to-close pattern that
/// `AddVoiceModal` / `VoiceboxImportModal` already use, so the look
/// matches the rest of the app.
///
/// Dismissable: the user can close to look around (Settings, etc.)
/// even though the engine can't start. Re-arms automatically on
/// next render if the gate is still failing — see
/// `dialogDismissed` reset in `TalkPage`.
function MissingModelsDialog({
  onClose,
  onGoToModels,
}: {
  onClose: () => void;
  onGoToModels?: () => void;
}) {
  return (
    <ModalShell title="Models not ready" onClose={onClose}>
      <div className="flex flex-col gap-4">
        <p className="m-0 text-[14px] leading-relaxed text-[var(--color-text-secondary)]">
          The engine can't start until the models for your chosen
          STT, LLM, and TTS are downloaded. Open the Models page to
          pick what you want and download anything missing.
        </p>
        <div className="flex items-center justify-end gap-2">
          <button
            onClick={onClose}
            className="rounded-[6px] border border-[var(--color-hairline)] px-3 py-1.5 text-[12px] text-[var(--color-text-secondary)] hover:border-[var(--color-text-secondary)]"
          >
            Not now
          </button>
          {onGoToModels && (
            <button
              onClick={onGoToModels}
              className="rounded-[6px] bg-[var(--color-accent)] px-3 py-1.5 text-[12px] font-medium text-white hover:bg-[var(--color-accent-hover)]"
            >
              Open Models
            </button>
          )}
        </div>
      </div>
    </ModalShell>
  );
}
