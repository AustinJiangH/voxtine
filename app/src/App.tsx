// Minimal proof-of-loop UI. Three buttons + a status line + an event
// log. Real visual design (Liquid Glass) lands in
// `feat/voixtin-app-tokens`; this file exists to verify the engine
// embed works end-to-end inside Tauri.

import { useEffect, useState } from "react";
import {
  EngineEvent,
  EngineStatus,
  endConversation,
  getEngineStatus,
  initializeEngine,
  listenEngineEvents,
  listenEngineStatus,
  startConversation,
} from "./lib/tauri";

const MAX_EVENTS = 200;

export default function App() {
  const [status, setStatus] = useState<EngineStatus>({ kind: "uninitialized" });
  const [events, setEvents] = useState<EngineEvent[]>([]);
  const [busy, setBusy] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  // Subscribe on mount.
  useEffect(() => {
    let alive = true;
    const unsubscribers: Array<() => void> = [];

    (async () => {
      try {
        const s = await getEngineStatus();
        if (alive) setStatus(s);
      } catch (e) {
        console.error("engine_status failed", e);
      }
      const us = await listenEngineStatus((s) => alive && setStatus(s));
      const ue = await listenEngineEvents((e) => {
        if (!alive) return;
        setEvents((prev) => {
          const next = [...prev, e];
          return next.length > MAX_EVENTS
            ? next.slice(next.length - MAX_EVENTS)
            : next;
        });
      });
      unsubscribers.push(us, ue);
    })();

    return () => {
      alive = false;
      unsubscribers.forEach((u) => u());
    };
  }, []);

  const onInitialize = async () => {
    setBusy(true);
    setErrorBanner(null);
    try {
      await initializeEngine({
        greeting: "Hi, how can I help you today?",
        fillerEnabled: true,
      });
    } catch (e) {
      setErrorBanner(`Initialize failed: ${e}`);
    } finally {
      setBusy(false);
    }
  };

  const onStart = async () => {
    setBusy(true);
    setErrorBanner(null);
    try {
      await startConversation();
    } catch (e) {
      setErrorBanner(`Start failed: ${e}`);
    } finally {
      setBusy(false);
    }
  };

  const onEnd = async () => {
    setBusy(true);
    setErrorBanner(null);
    try {
      await endConversation();
    } catch (e) {
      setErrorBanner(`End failed: ${e}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        height: "100vh",
        padding: 24,
        gap: 16,
        boxSizing: "border-box",
      }}
    >
      <header style={{ display: "flex", alignItems: "baseline", gap: 16 }}>
        <h1 style={{ margin: 0, fontSize: 22, fontWeight: 600 }}>Voixtin</h1>
        <StatusPill status={status} />
      </header>

      {errorBanner && (
        <div
          style={{
            padding: "8px 12px",
            background: "rgba(255, 59, 48, 0.15)",
            border: "1px solid rgba(255, 59, 48, 0.4)",
            borderRadius: 8,
            fontSize: 13,
          }}
        >
          {errorBanner}
        </div>
      )}

      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        <button
          onClick={onInitialize}
          disabled={busy || isInitialized(status)}
          className="primary"
        >
          Initialize engine
        </button>
        <button
          onClick={onStart}
          disabled={busy || status.kind !== "ready"}
        >
          Start conversation
        </button>
        <button onClick={onEnd} disabled={busy || status.kind !== "active"}>
          End conversation
        </button>
        <button onClick={() => setEvents([])} disabled={events.length === 0}>
          Clear events
        </button>
      </div>

      <section
        style={{
          flex: 1,
          minHeight: 0,
          display: "flex",
          flexDirection: "column",
          border: "1px solid rgba(255,255,255,0.08)",
          borderRadius: 8,
          background: "rgba(255,255,255,0.02)",
        }}
      >
        <div
          style={{
            padding: "8px 12px",
            borderBottom: "1px solid rgba(255,255,255,0.08)",
            fontSize: 12,
            color: "rgba(255,255,255,0.55)",
            display: "flex",
            justifyContent: "space-between",
          }}
        >
          <span>Engine events</span>
          <span>
            {events.length} event{events.length === 1 ? "" : "s"}
          </span>
        </div>
        <div
          style={{
            flex: 1,
            overflowY: "auto",
            padding: "8px 12px",
            fontSize: 12,
          }}
        >
          {events.length === 0 ? (
            <div style={{ color: "rgba(255,255,255,0.35)", fontStyle: "italic" }}>
              No events yet. Initialize the engine and start a conversation.
            </div>
          ) : (
            events
              .slice()
              .reverse()
              .map((ev, i) => (
                <div
                  key={events.length - 1 - i}
                  style={{
                    padding: "4px 0",
                    borderBottom: "1px solid rgba(255,255,255,0.04)",
                  }}
                >
                  <code style={{ color: "#79c0ff" }}>{ev.type}</code>
                  <code
                    style={{
                      marginLeft: 8,
                      color: "rgba(255,255,255,0.65)",
                    }}
                  >
                    {summarize(ev)}
                  </code>
                </div>
              ))
          )}
        </div>
      </section>
    </div>
  );
}

function isInitialized(s: EngineStatus): boolean {
  return s.kind === "ready" || s.kind === "active" || s.kind === "loading";
}

function StatusPill({ status }: { status: EngineStatus }) {
  const color = {
    uninitialized: "rgba(255,255,255,0.35)",
    loading: "#ff9f0a",
    ready: "#30d158",
    active: "#0a84ff",
    error: "#ff453a",
  }[status.kind];

  const label =
    status.kind === "loading"
      ? `loading: ${status.phase} (${status.pct}%)`
      : status.kind === "error"
        ? `error: ${status.message}`
        : status.kind;

  return (
    <span
      style={{
        fontSize: 12,
        color,
        padding: "2px 10px",
        borderRadius: 999,
        background: "rgba(255,255,255,0.04)",
        border: `1px solid ${color}`,
      }}
    >
      {label}
    </span>
  );
}

// Compact one-line summary of an EngineEvent — picks out the most
// useful field per variant. Falls back to a JSON snippet for unknown
// types.
function summarize(ev: EngineEvent): string {
  const drop = new Set(["type", "at"]);
  const interesting: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(ev)) {
    if (!drop.has(k)) interesting[k] = v;
  }
  const keys = Object.keys(interesting);
  if (keys.length === 0) return "";
  if (keys.length === 1) {
    const v = interesting[keys[0]];
    return `${keys[0]}=${formatValue(v)}`;
  }
  return JSON.stringify(interesting).slice(0, 200);
}

function formatValue(v: unknown): string {
  if (typeof v === "string") return v.length > 80 ? v.slice(0, 80) + "…" : v;
  if (typeof v === "number") return String(v);
  if (typeof v === "boolean") return String(v);
  return JSON.stringify(v);
}
