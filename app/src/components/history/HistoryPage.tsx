// History page placeholder.

export function HistoryPage() {
  return (
    <div className="flex-1 flex items-start justify-center p-10 overflow-y-auto">
      <div className="glass max-w-[560px] w-full p-9 rounded-[28px]">
        <h2 className="m-0 mb-2 text-[22px] font-semibold">History</h2>
        <p className="text-[var(--color-text-secondary)] text-sm m-0">
          Past conversations will appear here once persistence ships.
          Pin transcripts you want to keep; everything else rolls off.
        </p>
      </div>
    </div>
  );
}
