// History page placeholder. Will list past conversations once we
// persist them.

import "../settings/Placeholder.css";

export function HistoryPage() {
  return (
    <div className="placeholder">
      <div className="placeholder__sheet glass">
        <h2>History</h2>
        <p className="placeholder__sub">
          Past conversations will appear here once persistence ships.
          Pin transcripts you want to keep; everything else rolls off.
        </p>
      </div>
    </div>
  );
}
