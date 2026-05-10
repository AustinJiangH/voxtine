// Event subscription + reducer.
//
// Raw `EngineEvent`s arrive at high rate (SpeechProbability fires
// ~50/s). The view doesn't want to render every probability tick — it
// wants higher-level "what happened in this conversation" entries.
// This hook subscribes to the raw stream and produces a derived
// `ConversationEntry[]` that's easy to render as a chat log.

import { useEffect, useMemo, useState } from "react";
import {
  ENGINE_STATUS_KIND,
  EngineEvent,
  EngineStatus,
  listenEngineEvents,
  listenEngineStatus,
} from "../lib/tauri";

// Conversation-entry role kinds. Centralized as a const so the
// reducer (12 case arms below) and the renderer (ConversationLog,
// 8 arms) reference values by name instead of retyping the literal
// strings — a typo like `role: "asssistant_thinking"` is currently
// silent.
export const ENTRY_ROLE = {
  UserPartial: "user_partial",
  UserFinal: "user_final",
  AssistantThinking: "assistant_thinking",
  AssistantStreaming: "assistant_streaming",
  AssistantSentence: "assistant_sentence",
  ToolCall: "tool_call",
  ToolResult: "tool_result",
  Interruption: "interruption",
  System: "system",
} as const;
export type EntryRole = (typeof ENTRY_ROLE)[keyof typeof ENTRY_ROLE];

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

    case "tts_synthesis_started": {
      // Greeting (or any other engine-spoken audio that bypasses
      // the LLM) is sent through the TTS worker without an
      // `LlmSentence` event preceding it. The bot bubble would
      // otherwise never appear in the log even though the user
      // hears the audio.
      //
      // Detection: if no recent assistant entry exists for this
      // turn_id, this audio came from the engine itself (greeting
      // today; could be other paths later). Add a synthetic
      // assistant entry so the log reflects what the user heard.
      //
      // Normal LLM turns: the `llm_sentence` reducer above already
      // created the entry, so we'd find a match and skip.
      const text = stringOr(ev.sentence);
      if (!text || !text.trim()) return state;
      // Skip if the event has no turn_id at all — without it we
      // can't safely decide "is this a duplicate of an existing
      // bubble?" and would risk false-positive synthetic entries.
      // Today every engine emit-site sets turn_id; this is
      // belt-and-braces.
      if (typeof ev.turn_id !== "number") return state;
      const turnId = ev.turn_id;
      const hasMatch = state.entries.some(
        (e) =>
          (e.role === "assistant_streaming" ||
            e.role === "assistant_sentence") &&
          sameTurn(e.meta, turnId),
      );
      if (hasMatch) return state;
      return {
        ...state,
        entries: [
          ...state.entries,
          {
            id: id(),
            role: "assistant_sentence",
            text,
            at: numberOr(ev.at),
            meta: { turn_id: turnId, source: "engine" },
          },
        ],
      };
    }

    case "llm_thinking_delta": {
      // Reasoning text streams from the LLM before its final answer
      // (Qwen3 <think>...</think> blocks). Render in a separate
      // muted bubble so the user can see the model's reasoning
      // without it being mistaken for the answer. TTS skips it
      // entirely on the engine side, so this is UI-only.
      const text = stringOr(ev.text);
      if (!text) return state;
      const turnId = numberOr(ev.turn_id, 0);
      const last = state.entries[state.entries.length - 1];
      if (
        last &&
        last.role === "assistant_thinking" &&
        sameTurn(last.meta, turnId)
      ) {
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
            role: "assistant_thinking",
            text,
            at: numberOr(ev.at),
            meta: { turn_id: turnId },
          },
        ],
      };
    }

    case "llm_token": {
      // Streaming text grows the latest assistant_streaming entry.
      // Only when the entry's turn_id matches — otherwise this token
      // is from a new turn and we start a fresh entry.
      const text = stringOr(ev.text);
      if (!text) return state;
      const turnId = numberOr(ev.turn_id, 0);
      const last = state.entries[state.entries.length - 1];
      if (
        last &&
        last.role === "assistant_streaming" &&
        sameTurn(last.meta, turnId)
      ) {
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
            meta: { turn_id: turnId },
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
      //
      // Critical: only promote / glue when turn_id matches the last
      // entry. If a sentence from turn N arrives after turn N+1's
      // streaming has begun (rare but possible with barge-in), we
      // must NOT overwrite N+1's text.
      const text = stringOr(ev.text);
      if (!text || !text.trim()) return state;
      const turnId = numberOr(ev.turn_id, 0);
      const last = state.entries[state.entries.length - 1];

      const looksLikeFragment = !/[\p{L}\p{N}]/u.test(text);

      if (
        last &&
        last.role === "assistant_streaming" &&
        sameTurn(last.meta, turnId)
      ) {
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
          last.role === "assistant_streaming") &&
        sameTurn(last.meta, turnId)
      ) {
        // Glue this fragment onto the previous assistant message of
        // the same turn.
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

      // Fragment with no same-turn previous entry to glue onto —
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
            meta: { turn_id: turnId },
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

/// True iff `meta.turn_id` equals `turnId`. Defensive — some
/// non-LLM events have no turn_id at all and shouldn't accidentally
/// "match" by both being undefined.
function sameTurn(
  meta: Record<string, unknown> | undefined,
  turnId: number,
): boolean {
  if (!meta) return false;
  const m = meta.turn_id;
  if (typeof m !== "number") return false;
  return m === turnId;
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
        setState((s) => {
          // Engine restart (Ready/Active → Loading) means a new engine
          // is being built. The new engine's `turn_id` counters start
          // fresh from 0, so an LlmSentence/TtsSynthesisStarted with
          // turn_id=N from the new engine collides with leftover
          // entries the previous engine left in the log: the greeting
          // bubble for turn_id=0 is silently suppressed by the
          // tts_synthesis_started reducer's "already-have-an-entry-
          // for-this-turn" guard. Drop the entries on the transition
          // so the new engine paints onto an empty log.
          //
          // Initial Uninitialized → Loading is also covered (entries
          // are already empty so the clear is a no-op), and Loading
          // → Loading just refreshes the in-flight phase string.
          const wasLive =
            s.status.kind === ENGINE_STATUS_KIND.Ready ||
            s.status.kind === ENGINE_STATUS_KIND.Active;
          if (wasLive && status.kind === ENGINE_STATUS_KIND.Loading) {
            return { ...s, status, entries: [], partial: "" };
          }
          return { ...s, status };
        });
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
