// Side-effect-only component: fires `engine_initialize` on first
// mount when the engine is uninitialized AND every required model is
// already on disk. Lives as its own component so React's StrictMode
// double-mount doesn't trip the auto-init logic — the
// `useRef(false)` gate persists across the synthetic unmount.
//
// Pre-flight gate: `useModelGate` queries `model_cache_status` from
// the backend. If `required_all_present` is false, this component
// does NOT initialize the engine. The user is routed to the Models
// page (in App.tsx) where they download what's missing and click
// Apply — that triggers `modelGate.refresh()` which re-runs the
// gate; once everything's present this effect runs and warms the
// engine.
//
// The empty-config call relies on the backend merging with
// persisted settings (see `app/src-tauri/src/commands.rs ::
// engine_initialize`). User-saved greeting / system prompt / filler
// take effect on app launch automatically.

import { useEffect, useRef } from "react";
import { useEngineCtx } from "./EngineProvider";

export function AutoInit() {
  const { engine, conversation, modelGate } = useEngineCtx();
  const initFired = useRef(false);

  useEffect(() => {
    if (initFired.current) return;
    if (conversation.status.kind !== "uninitialized") return;
    // Gate not yet probed: wait. The first model_cache_status RTT
    // is sub-50 ms in practice; the user won't notice the delay.
    if (!modelGate.ready) return;
    // Gate says required models are missing: don't init. App.tsx
    // routes the user to the Models page; once they download +
    // click Apply, modelGate.refresh() flips this flag and the
    // effect re-runs.
    if (!modelGate.requiredAllPresent) return;

    initFired.current = true;
    engine.initialize({}).catch((e) => {
      // The backend already pushes EngineStatus::Error on failure;
      // we just log here. The Settings page surfaces the message.
      console.error("auto-initialize failed", e);
    });
  }, [
    conversation.status.kind,
    engine,
    modelGate.ready,
    modelGate.requiredAllPresent,
  ]);

  return null;
}
