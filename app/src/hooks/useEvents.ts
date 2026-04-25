// Event subscription + reducer.
//
// Raw `EngineEvent`s arrive at high rate (SpeechProbability fires
// ~50/s). The view doesn't want to render every probability tick — it
// wants higher-level "what happened in this conversation" entries.
// This hook subscribes to the raw stream and produces a derived
// `ConversationEntry[]` that's easy to render as a chat log.

import { useEffect, useMemo, useState } from "react";
import {
  EngineEvent,
  EngineStatus,
  listenEngineEvents,
  listenEngineStatus,
} from "../lib/tauri";

export type EntryRole =
  | "user_partial"
  | "user_final"
  | "assistant_streaming"
  | "assistant_sentence"
  | "tool_call"
  | "tool_result"
  | "interruption"
  | "system";

export interface ConversationEntry {
  id: string;
  role: EntryRole;
  text: string;
  /** Engine wall-clock millis or `Date.now()` if absent. */
  at: number;
  meta?: Record<string, unknown>;
}

export interface ConversationState {
  entries: ConversationEntry[];
  /** Live probability 0–1 from the latest SpeechProbability. */
  audioLevel: number;
  /** Convenience: most recent partial transcript text (gray bubble). */
  partial: string;
  /** Engine-level status. */
  status: EngineStatus;
}

const INITIAL: ConversationState = {
  entries: [],
  audioLevel: 0,
  partial: "",
  status: { kind: "uninitialized" },
};

let nextId = 0;
const id = () => `${Date.now().toString(36)}-${(nextId++).toString(36)}`;

function reduce(state: ConversationState, ev: EngineEvent): ConversationState {
  switch (ev.type) {
    case "speech_probability":
      return { ...state, audioLevel: Number(ev.value ?? 0) };

    case "speech_started":
      return {
        ...state,
        partial: "",
        entries: appendIfNew(state.entries, {
          id: id(),
          role: "system",
          text: "Listening…",
          at: numberOr(ev.at),
        }),
      };

    case "partial_transcript":
      return { ...state, partial: stringOr(ev.text) };

    case "final_transcript": {
      const text = stringOr(ev.text);
      if (!text.trim()) return state;
      return {
        ...state,
        partial: "",
        entries: [
          ...state.entries,
          {
            id: id(),
            role: "user_final",
            text,
            at: numberOr(ev.at),
          },
        ],
      };
    }

    case "speech_ended":
      // SpeechEnded fires before the FinalTranscript; visual cue
      // comes through the orb state, not a log entry. No-op.
      return state;

    case "llm_token": {
      // Streaming text grows the latest assistant_streaming entry.
      const text = stringOr(ev.text);
      if (!text) return state;
      const last = state.entries[state.entries.length - 1];
      if (last && last.role === "assistant_streaming") {
        const updated = { ...last, text: last.text + text };
        return {
          ...state,
          entries: [...state.entries.slice(0, -1), updated],
        };
      }
      return {
        ...state,
        entries: [
          ...state.entries,
          {
            id: id(),
            role: "assistant_streaming",
            text,
            at: numberOr(ev.at),
            meta: { turn_id: ev.turn_id },
          },
        ],
      };
    }

    case "llm_sentence": {
      // Promote the streaming entry to a final sentence (or append a
      // fresh one if no streaming entry — backends that emit sentence-
      // only without tokens land here).
      //
      // Trailing-punctuation sentences ("." / "?" alone) and empty
      // sentences are common artefacts of the LLM's sentence
      // segmenter — they should NOT create a new bubble. Instead
      // append the punctuation to the previous assistant entry,
      // dropping it entirely if there isn't one.
      const text = stringOr(ev.text);
      if (!text || !text.trim()) return state;
      const last = state.entries[state.entries.length - 1];

      // Detect "this sentence is just punctuation / fragment" — no
      // letters, no digits, just symbols/whitespace. Append rather
      // than create a new entry.
      const looksLikeFragment = !/[\p{L}\p{N}]/u.test(text);

      if (last && last.role === "assistant_streaming") {
        return {
          ...state,
          entries: [
            ...state.entries.slice(0, -1),
            { ...last, role: "assistant_sentence", text },
          ],
        };
      }

      if (
        looksLikeFragment &&
        last &&
        (last.role === "assistant_sentence" ||
          last.role === "assistant_streaming")
      ) {
        // Glue this fragment onto the previous assistant message.
        const merged = last.text.endsWith(text)
          ? last.text
          : `${last.text}${text}`;
        return {
          ...state,
          entries: [
            ...state.entries.slice(0, -1),
            { ...last, text: merged },
          ],
        };
      }

      // Fragment with no previous assistant entry to glue onto —
      // safest to drop.
      if (looksLikeFragment) return state;

      return {
        ...state,
        entries: [
          ...state.entries,
          {
            id: id(),
            role: "assistant_sentence",
            text,
            at: numberOr(ev.at),
            meta: { turn_id: ev.turn_id },
          },
        ],
      };
    }

    case "llm_tool_call": {
      const call = (ev.call ?? {}) as Record<string, unknown>;
      return {
        ...state,
        entries: [
          ...state.entries,
          {
            id: id(),
            role: "tool_call",
            text: `${stringOr(call.name) || "tool"}(${stringOr(call.arguments)})`,
            at: numberOr(ev.at),
            meta: { call },
          },
        ],
      };
    }

    case "mcp_dispatch_completed": {
      return {
        ...state,
        entries: [
          ...state.entries,
          {
            id: id(),
            role: "tool_result",
            text: `${stringOr(ev.tool)} → ${ev.result_bytes ?? "?"}B (${ev.duration_ms ?? "?"}ms)`,
            at: numberOr(ev.at),
            meta: ev,
          },
        ],
      };
    }

    case "mcp_dispatch_failed": {
      return {
        ...state,
        entries: [
          ...state.entries,
          {
            id: id(),
            role: "tool_result",
            text: `${stringOr(ev.tool)} failed: ${stringOr(ev.error)}`,
            at: numberOr(ev.at),
            meta: ev,
          },
        ],
      };
    }

    case "llm_finished": {
      const reason = (ev.reason as Record<string, unknown> | undefined)?.type;
      if (reason === "aborted") {
        return {
          ...state,
          entries: [
            ...state.entries,
            {
              id: id(),
              role: "interruption",
              text: "Interrupted",
              at: numberOr(ev.at),
            },
          ],
        };
      }
      return state;
    }

    default:
      return state;
  }
}

function stringOr(v: unknown, fallback = ""): string {
  return typeof v === "string" ? v : fallback;
}

function numberOr(v: unknown, fallback = Date.now()): number {
  return typeof v === "number" ? v : fallback;
}

function appendIfNew(
  entries: ConversationEntry[],
  next: ConversationEntry,
): ConversationEntry[] {
  // Avoid spamming "Listening…" entries on rapid SpeechStarted bursts.
  const last = entries[entries.length - 1];
  if (last && last.role === "system" && last.text === next.text) return entries;
  return [...entries, next];
}

const MAX_ENTRIES = 500;

export function useConversation(): ConversationState & {
  clear: () => void;
} {
  const [state, setState] = useState<ConversationState>(INITIAL);

  useEffect(() => {
    let alive = true;
    const offs: Array<() => void> = [];

    (async () => {
      const offEv = await listenEngineEvents((ev) => {
        if (!alive) return;
        setState((s) => {
          const next = reduce(s, ev);
          if (next.entries.length > MAX_ENTRIES) {
            return {
              ...next,
              entries: next.entries.slice(next.entries.length - MAX_ENTRIES),
            };
          }
          return next;
        });
      });
      const offSt = await listenEngineStatus((status) => {
        if (!alive) return;
        setState((s) => ({ ...s, status }));
      });
      offs.push(offEv, offSt);
    })();

    return () => {
      alive = false;
      offs.forEach((o) => o());
    };
  }, []);

  return useMemo(
    () => ({
      ...state,
      clear: () => setState((s) => ({ ...s, entries: [], partial: "" })),
    }),
    [state],
  );
}
