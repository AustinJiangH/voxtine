// Engine command wrapper. Single hook the UI calls into for
// initialize / start / end. Tracks `pending` so buttons can disable
// while a command is in flight.

import { useCallback, useEffect, useState } from "react";
import {
  EngineConfig,
  EngineStatus,
  endConversation as endCmd,
  getEngineStatus,
  initializeEngine,
  startConversation as startCmd,
} from "../lib/tauri";

export type EngineHook = ReturnType<typeof useEngine>;

export function useEngine() {
  const [pending, setPending] = useState(false);
  const [bootStatus, setBootStatus] = useState<EngineStatus>({
    kind: "uninitialized",
  });

  // One-shot status read on mount so a refresh doesn't lose state.
  useEffect(() => {
    let alive = true;
    getEngineStatus()
      .then((s) => alive && setBootStatus(s))
      .catch(() => {
        /* status read failure is non-fatal; the listener will pick it up */
      });
    return () => {
      alive = false;
    };
  }, []);

  const initialize = useCallback(async (config: EngineConfig = {}) => {
    setPending(true);
    try {
      await initializeEngine(config);
    } finally {
      setPending(false);
    }
  }, []);

  const start = useCallback(async () => {
    setPending(true);
    try {
      await startCmd();
    } finally {
      setPending(false);
    }
  }, []);

  const end = useCallback(async () => {
    setPending(true);
    try {
      await endCmd();
    } finally {
      setPending(false);
    }
  }, []);

  return { pending, bootStatus, initialize, start, end };
}
