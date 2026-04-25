// Thin wrapper around the Tauri JS API so component code doesn't
// import `@tauri-apps/api` directly. Makes mocking + future protocol
// changes (e.g. swapping Tauri commands for a WebSocket protocol if
// we ever spin up a daemon) a single-file change.

import { invoke } from "@tauri-apps/api/core";
import { listen, UnlistenFn } from "@tauri-apps/api/event";

export type EngineStatus =
  | { kind: "uninitialized" }
  | { kind: "loading"; phase: string; pct: number }
  | { kind: "ready" }
  | { kind: "active" }
  | { kind: "error"; message: string };

export type EngineConfig = {
  systemPrompt?: string;
  greeting?: string;
  fillerEnabled?: boolean;
};

// Mirrors `EngineEvent` in core/src/event.rs (serde tag = "type",
// rename_all = "snake_case"). Loose typing — we don't need to enumerate
// every variant for the proof-of-loop UI; we just stringify them in
// the event log. A typed map per variant lands when the orb + HUD
// components need it.
export type EngineEvent = {
  type: string;
  at?: number;
  // Event-specific fields are passed through as-is.
  [key: string]: unknown;
};

export async function getEngineStatus(): Promise<EngineStatus> {
  return invoke("engine_status");
}

export async function initializeEngine(config: EngineConfig): Promise<void> {
  return invoke("engine_initialize", { config });
}

export async function startConversation(): Promise<void> {
  return invoke("start_conversation");
}

export async function endConversation(): Promise<void> {
  return invoke("end_conversation");
}

export async function listenEngineStatus(
  fn: (s: EngineStatus) => void,
): Promise<UnlistenFn> {
  return listen<EngineStatus>("voixtin:status", (e) => fn(e.payload));
}

export async function listenEngineEvents(
  fn: (e: EngineEvent) => void,
): Promise<UnlistenFn> {
  return listen<EngineEvent>("voixtin:event", (e) => fn(e.payload));
}

// ---- Settings ---------------------------------------------------
//
// Persisted to <platform-config-dir>/voixtin/settings.toml. The
// engine reads these on each `initialize` call (so changes take
// effect on next initialize / app restart, not mid-session).

export type AppSettings = {
  greeting: string;
  system_prompt: string;
  filler_enabled: boolean;
};

export async function getSettings(): Promise<AppSettings> {
  return invoke("get_settings");
}

export async function updateSettings(settings: AppSettings): Promise<void> {
  return invoke("update_settings", { settings });
}
