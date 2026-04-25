// Side-effect-only component: fires `engine_initialize` on first
// mount when the engine is uninitialized. Lives as its own
// component so React's StrictMode double-mount doesn't trip the
// auto-init logic — the `useRef(false)` gate persists across the
// synthetic unmount, and isolating this in a sibling component
// keeps the cognitive surface tiny.
//
// The empty-config call relies on the backend merging with
// persisted settings (see `app/src-tauri/src/commands.rs ::
// engine_initialize`). User-saved greeting / system prompt / filler
// take effect on app launch automatically.

import { useEffect, useRef } from "react";
import { useEngineCtx } from "./EngineProvider";

export function AutoInit() {
  const { engine, conversation } = useEngineCtx();
  const initFired = useRef(false);

  useEffect(() => {
    if (initFired.current) return;
    if (conversation.status.kind !== "uninitialized") return;
    initFired.current = true;
    engine.initialize({}).catch((e) => {
      // The backend already pushes EngineStatus::Error on failure;
      // we just log here. The Settings page surfaces the message.
      console.error("auto-initialize failed", e);
    });
  }, [conversation.status.kind, engine]);

  return null;
}
