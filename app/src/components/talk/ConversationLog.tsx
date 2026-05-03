// Scrollable conversation log. Renders the reduced ConversationEntry
// list as bubbles + annotations.

import { useEffect, useRef } from "react";
import type { ConversationEntry } from "../../hooks/useEvents";
import { AlertIcon, WrenchIcon } from "../chrome/icons";

interface Props {
  entries: ConversationEntry[];
  partial: string;
  emptyHint?: string;
}

export function ConversationLog({ entries, partial, emptyHint }: Props) {
  const scroller = useRef<HTMLDivElement>(null);

  // Auto-scroll only when the user is already near the bottom.
  useEffect(() => {
    const el = scroller.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (distanceFromBottom < 120) {
      el.scrollTop = el.scrollHeight;
    }
  }, [entries.length, partial]);

  const isEmpty = entries.length === 0 && !partial;

  return (
    <div
      ref={scroller}
      // Conversation lays out directly on the main panel — no
      // inner card. Bottom padding clears the floating mic button.
      className="flex-1 min-h-0 overflow-y-auto flex flex-col gap-2.5 px-8 pt-6 pb-[140px]"
    >
      {isEmpty && (
        <div className="m-auto text-center text-sm text-[var(--color-text-tertiary)] max-w-[320px] italic">
          {emptyHint ??
            "Tap the microphone to start. Your conversation will appear here."}
        </div>
      )}
      {entries.map((entry) => (
        <Entry key={entry.id} entry={entry} />
      ))}
      {partial && (
        <Row align="right">
          <Bubble role="user" partial>
            {partial}
          </Bubble>
        </Row>
      )}
    </div>
  );
}

function Entry({ entry }: { entry: ConversationEntry }) {
  switch (entry.role) {
    case "user_final":
    case "user_partial":
      return (
        <Row align="right">
          <Bubble role="user" partial={entry.role === "user_partial"}>
            {entry.text}
          </Bubble>
        </Row>
      );

    case "assistant_thinking":
      return (
        <Row align="left">
          <ThinkingBubble>{entry.text}</ThinkingBubble>
        </Row>
      );

    case "assistant_streaming":
    case "assistant_sentence":
      return (
        <Row align="left">
          <Bubble
            role="assistant"
            streaming={entry.role === "assistant_streaming"}
          >
            {entry.text}
          </Bubble>
        </Row>
      );

    case "tool_call":
      return (
        <Row align="center">
          <Chip variant="tool">
            <WrenchIcon width={12} height={12} />
            <span>{entry.text}</span>
          </Chip>
        </Row>
      );

    case "tool_result":
      return (
        <Row align="center">
          <Chip variant="result">
            <span>{entry.text}</span>
          </Chip>
        </Row>
      );

    case "interruption":
      return (
        <Row align="center">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-[11px] uppercase tracking-[0.05em] font-semibold text-[var(--color-warn)] bg-[rgba(255,149,0,0.12)]">
            <AlertIcon width={12} height={12} />
            <span>{entry.text}</span>
          </div>
        </Row>
      );

    case "system":
    default:
      return (
        <Row align="center">
          <div className="text-[11px] text-[var(--color-text-tertiary)] tracking-[0.04em] uppercase px-2 py-0.5">
            {entry.text}
          </div>
        </Row>
      );
  }
}

function Row({
  align,
  children,
}: {
  align: "left" | "right" | "center";
  children: React.ReactNode;
}) {
  const justify =
    align === "right"
      ? "justify-end"
      : align === "center"
        ? "justify-center"
        : "justify-start";
  return <div className={`flex w-full ${justify}`}>{children}</div>;
}

function Bubble({
  role,
  partial,
  streaming,
  children,
}: {
  role: "user" | "assistant";
  partial?: boolean;
  streaming?: boolean;
  children: React.ReactNode;
}) {
  const base =
    "max-w-[70%] px-3.5 py-2.5 text-sm leading-5 break-words border whitespace-pre-wrap shadow-[var(--shadow-1)]";

  const roleClass =
    role === "user"
      ? "bg-[var(--color-accent)] text-white border-transparent rounded-[16px] rounded-br-[6px]"
      : "bg-[var(--color-surface-1)] text-[var(--color-text-primary)] border-[var(--color-hairline)] rounded-[16px] rounded-bl-[6px]";

  const partialClass = partial ? "opacity-55 italic" : "";
  const streamingClass = streaming
    ? "border-[var(--color-accent)] shadow-[var(--shadow-1),inset_3px_0_0_var(--color-accent)]"
    : "";

  return (
    <div className={`${base} ${roleClass} ${partialClass} ${streamingClass}`}>
      {children}
    </div>
  );
}

function ThinkingBubble({ children }: { children: React.ReactNode }) {
  // Reasoning content from `<think>` blocks. Visually distinct from
  // the answer bubble: muted text, italic, dashed border, and a
  // small "Thinking" label so the user can tell it's not the
  // assistant's actual reply.
  return (
    <div className="max-w-[70%] rounded-[16px] rounded-bl-[6px] border border-dashed border-[var(--color-hairline)] bg-[var(--color-surface-0)] px-3.5 py-2.5">
      <div className="mb-1 text-[10px] uppercase tracking-[0.06em] font-semibold text-[var(--color-text-tertiary)]">
        Thinking
      </div>
      <div className="text-[13px] italic leading-[1.45] text-[var(--color-text-secondary)] whitespace-pre-wrap break-words">
        {children}
      </div>
    </div>
  );
}

function Chip({
  variant,
  children,
}: {
  variant: "tool" | "result";
  children: React.ReactNode;
}) {
  const variantClass =
    variant === "tool"
      ? "text-[var(--color-accent)] bg-[var(--color-accent-soft)] border-transparent"
      : "text-[var(--color-text-secondary)] bg-[var(--color-surface-1)] border-[var(--color-hairline)]";
  return (
    <div
      className={`inline-flex items-center gap-2 px-2.5 py-1 rounded-full text-[11px] font-mono border ${variantClass}`}
    >
      {children}
    </div>
  );
}
