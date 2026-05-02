// Pre-flight model check that gates engine auto-init.
//
// On mount we ask the backend whether every required model is on
// disk (`required_all_present`). When it isn't, the app should:
//   1. Skip `engine_initialize` — warming an engine that can't load
//      its models hangs the UI in a loading state with no clear
//      next step.
//   2. Route the user to the Models page so they can download what's
//      missing, and surface the missing items prominently there.
//   3. After the user downloads what's needed and clicks Apply, the
//      gate flips and AutoInit becomes active.
//
// Why a hook (not a hard-coded check inside AutoInit): the Models
// page also needs the live status to render the missing-asset list +
// enable/disable the Apply button. One source of truth.

import { useCallback, useEffect, useRef, useState } from "react";
import { getModelCacheStatus, type ModelCacheStatus } from "../lib/tauri";

export type ModelGateState = {
  /** Latest cache-status snapshot. `null` until the first probe lands. */
  status: ModelCacheStatus | null;
  /** True once the first probe has resolved (success or error). The
   * UI gates auto-init AND auto-redirect on this; until the probe
   * lands we don't know whether to warm up or redirect. */
  ready: boolean;
  /** Re-probe the backend. Call after a download completes to flip
   * the gate without a page reload. */
  refresh: () => Promise<void>;
  /** Convenience: `status?.required_all_present ?? false`. */
  requiredAllPresent: boolean;
};

export function useModelGate(): ModelGateState {
  const [status, setStatus] = useState<ModelCacheStatus | null>(null);
  const [ready, setReady] = useState(false);
  const inFlight = useRef(false);

  const refresh = useCallback(async () => {
    if (inFlight.current) return;
    inFlight.current = true;
    try {
      const next = await getModelCacheStatus();
      setStatus(next);
    } catch (e) {
      // If the IPC fails entirely, fall back to "engine MAY start" so
      // the app doesn't get stuck on the Models page forever — the
      // engine itself will surface a clearer error if it really
      // can't load its models. This is the "fail open" path.
      console.error("model_cache_status failed:", e);
    } finally {
      inFlight.current = false;
      setReady(true);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  return {
    status,
    ready,
    refresh,
    requiredAllPresent: status?.required_all_present ?? false,
  };
}
