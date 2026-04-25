// Scrollable conversation log. Renders the reduced ConversationEntry
// list from `useConversation` as bubbles + annotations.
//
//   user_final / user_partial → right-aligned bubble (partial = ghost)
//   assistant_streaming / assistant_sentence → left bubble
//   tool_call / tool_result → centered annotation chip
//   interruption → centered "—— interrupted ——" rule
//   system → centered subtle text

import { useEffect, useRef } from "react";
import type { ConversationEntry } from "../../hooks/useEvents";
import { AlertIcon, WrenchIcon } from "../chrome/icons";
import "./ConversationLog.css";

interface Props {
  entries: ConversationEntry[];
  partial: string;
  emptyHint?: string;
}

export function ConversationLog({ entries, partial, emptyHint }: Props) {
  const scroller = useRef<HTMLDivElement>(null);

  // Auto-scroll to bottom when new entries arrive — but only if the
  // user is already near the bottom, so we don't yank them away
  // mid-scroll-up.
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
    <div className="convo glass" ref={scroller}>
      {isEmpty && (
        <div className="convo__empty">
          {emptyHint ?? "Tap the microphone to start. Your conversation will appear here."}
        </div>
      )}
      {entries.map((entry) => (
        <Entry key={entry.id} entry={entry} />
      ))}
      {partial && (
        <div className="convo__row right">
          <div className="convo__bubble convo__bubble--user convo__bubble--partial">
            {partial}
          </div>
        </div>
      )}
    </div>
  );
}

function Entry({ entry }: { entry: ConversationEntry }) {
  switch (entry.role) {
    case "user_final":
    case "user_partial":
      return (
        <div className="convo__row right">
          <div
            className={`convo__bubble convo__bubble--user ${
              entry.role === "user_partial" ? "convo__bubble--partial" : ""
            }`}
          >
            {entry.text}
          </div>
        </div>
      );

    case "assistant_streaming":
    case "assistant_sentence":
      return (
        <div className="convo__row left">
          <div
            className={`convo__bubble convo__bubble--assistant ${
              entry.role === "assistant_streaming" ? "convo__bubble--streaming" : ""
            }`}
          >
            {entry.text}
          </div>
        </div>
      );

    case "tool_call":
      return (
        <div className="convo__row center">
          <div className="convo__chip convo__chip--tool">
            <WrenchIcon width={12} height={12} />
            <span>{entry.text}</span>
          </div>
        </div>
      );

    case "tool_result":
      return (
        <div className="convo__row center">
          <div className="convo__chip convo__chip--result">
            <span>{entry.text}</span>
          </div>
        </div>
      );

    case "interruption":
      return (
        <div className="convo__row center">
          <div className="convo__rule">
            <AlertIcon width={12} height={12} />
            <span>{entry.text}</span>
          </div>
        </div>
      );

    case "system":
    default:
      return (
        <div className="convo__row center">
          <div className="convo__system">{entry.text}</div>
        </div>
      );
  }
}
