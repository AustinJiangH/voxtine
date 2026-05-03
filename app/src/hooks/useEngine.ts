// Engine command wrapper. Single hook the UI calls into for
// initialize / start / end. Tracks `pending` so buttons can disable
// while a command is in flight.

import { useCallback, useState } from "react";
import {
  EngineConfig,
  endConversation as endCmd,
  initializeEngine,
  startConversation as startCmd,
} from "../lib/tauri";

export type EngineHook = ReturnType<typeof useEngine>;

export function useEngine() {
  const [pending, setPending] = useState(false);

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

  return { pending, initialize, start, end };
}
