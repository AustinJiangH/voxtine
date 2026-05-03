// Shared modal primitives. Used by AddVoiceModal, VoiceboxImportModal,
// and TalkPage's missing-models dialog.
//
//   - ModalShell: centered dialog with click-backdrop-to-close,
//     viewport-capped scroll, header bar with close button.
//   - Field: labelled form-row layout (uppercase label + optional
//     hint + slotted control).

import { CloseIcon } from "./icons";

export function ModalShell({
  title,
  onClose,
  children,
}: {
  title: string;
  onClose: () => void;
  children: React.ReactNode;
}) {
  return (
    <div
      className="fixed inset-0 z-[200] flex items-center justify-center p-6"
      onMouseDown={(e) => {
        // Click-on-backdrop closes; clicks inside the dialog don't.
        if (e.target === e.currentTarget) onClose();
      }}
      style={{ backgroundColor: "rgba(0, 0, 0, 0.4)" }}
    >
      <div
        className="glass-1 max-w-[560px] w-full rounded-[16px] flex flex-col overflow-hidden"
        style={{
          // Cap height so the modal scrolls internally on small
          // windows rather than overflowing the viewport.
          maxHeight: "calc(100vh - 48px)",
        }}
      >
        <header className="flex items-center justify-between px-5 py-3 border-b border-[var(--color-hairline)]">
          <h3 className="m-0 text-[16px] font-semibold">{title}</h3>
          <button
            onClick={onClose}
            className="p-1 rounded-[6px] text-[var(--color-text-tertiary)] hover:bg-[var(--color-accent-soft)] hover:text-[var(--color-text-secondary)]"
            title="Close"
          >
            <CloseIcon />
          </button>
        </header>
        <div className="flex-1 overflow-y-auto p-5">{children}</div>
      </div>
    </div>
  );
}

export function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="flex flex-col gap-1.5">
      <label className="text-[12px] uppercase tracking-[0.06em] font-semibold text-[var(--color-text-tertiary)]">
        {label}
      </label>
      {hint && (
        <p className="m-0 -mt-0.5 mb-1 text-[11px] text-[var(--color-text-tertiary)] leading-snug">
          {hint}
        </p>
      )}
      {children}
    </div>
  );
}
