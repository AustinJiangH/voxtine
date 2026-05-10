// Side-effect-only hook: fires `engine_initialize` on first
// invocation when the engine is uninitialized AND every required
// model is already on disk. The `useRef(false)` gate persists
// across React StrictMode's synthetic unmount-remount.
//
// Pre-flight gate: `useModelGate` queries `model_cache_status` from
// the backend. If `required_all_present` is false, this hook does
// NOT initialize the engine. The user is routed to the Models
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
import { ENGINE_STATUS_KIND } from "../lib/tauri";
import { useEngineCtx } from "./EngineProvider";

export function useAutoInit() {
  const { engine, conversation, modelGate } = useEngineCtx();
  const initFired = useRef(false);

  useEffect(() => {
    if (initFired.current) return;
    if (conversation.status.kind !== ENGINE_STATUS_KIND.Uninitialized) return;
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
}
