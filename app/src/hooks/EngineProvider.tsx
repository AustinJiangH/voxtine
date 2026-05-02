// Single instance of the engine + conversation state for the whole
// app, shared via React context. Without this, every component that
// calls `useEngine()` or `useConversation()` opens its own listener
// on the Tauri event channels and runs its own reducer — wasteful,
// and worse, the reducers can drift if events ever arrive in
// different orders to the two listeners.
//
// Also owns the `useModelGate` instance so AutoInit and the Models
// page share a single source of truth for "is engine boot allowed".
//
// Usage: wrap the app once in `<EngineProvider>` (App.tsx); read
// state anywhere via `useEngineCtx()`.

import { createContext, useContext, type ReactNode } from "react";
import { useConversation, type ConversationState } from "./useEvents";
import { useEngine, type EngineHook } from "./useEngine";
import { useModelGate, type ModelGateState } from "./useModelGate";

interface EngineCtxValue {
  conversation: ConversationState & { clear: () => void };
  engine: EngineHook;
  modelGate: ModelGateState;
}

const EngineCtx = createContext<EngineCtxValue | null>(null);

export function EngineProvider({ children }: { children: ReactNode }) {
  const conversation = useConversation();
  const engine = useEngine();
  const modelGate = useModelGate();
  return (
    <EngineCtx.Provider value={{ conversation, engine, modelGate }}>
      {children}
    </EngineCtx.Provider>
  );
}

export function useEngineCtx(): EngineCtxValue {
  const v = useContext(EngineCtx);
  if (!v) {
    throw new Error(
      "useEngineCtx must be used inside <EngineProvider>",
    );
  }
  return v;
}
