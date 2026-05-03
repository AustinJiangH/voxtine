// MCP servers editor. Lists every configured stdio MCP server with
// inline editing for command + args + env + working dir + enabled
// toggle. The settings page wraps this in a debounced auto-save so
// each keystroke doesn't issue a write.

import type { AppSettings } from "../../lib/tauri";
import { Toggle } from "./Toggle";

export function McpServersEditor({
  servers,
  onChange,
}: {
  servers: AppSettings["mcp"]["servers"];
  onChange: (servers: AppSettings["mcp"]["servers"]) => void;
}) {
  const addServer = () => {
    onChange([
      ...servers,
      {
        name: `server-${servers.length + 1}`,
        command: "npx",
        args: [],
        env: {},
        working_dir: null,
        enabled: true,
      },
    ]);
  };
  const updateAt = (
    i: number,
    patch: Partial<AppSettings["mcp"]["servers"][number]>,
  ) => {
    onChange(servers.map((s, idx) => (idx === i ? { ...s, ...patch } : s)));
  };
  const removeAt = (i: number) => {
    onChange(servers.filter((_, idx) => idx !== i));
  };

  return (
    <div className="flex flex-col gap-3">
      {servers.length === 0 && (
        <div className="text-[12px] text-[var(--color-text-tertiary)] italic">
          No MCP servers configured.
        </div>
      )}
      {servers.map((s, i) => (
        <div
          key={i}
          className="p-3 rounded-[10px] border border-[var(--color-hairline)] bg-[var(--color-surface-0)] flex flex-col gap-2.5"
        >
          <div className="flex items-center gap-2">
            <input
              type="text"
              value={s.name}
              onChange={(e) => updateAt(i, { name: e.target.value })}
              placeholder="server name"
              className="flex-1 px-2 py-1 rounded-[6px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[13px] font-medium"
            />
            <Toggle
              checked={s.enabled}
              onChange={(v) => updateAt(i, { enabled: v })}
            />
            <button
              onClick={() => removeAt(i)}
              title="Remove server"
              className="px-2 py-1 rounded-[6px] text-[12px] text-[var(--color-text-tertiary)] hover:text-[var(--color-danger)] hover:bg-[rgba(255,59,48,0.1)]"
            >
              Remove
            </button>
          </div>
          <McpFieldRow label="Command">
            <input
              type="text"
              value={s.command}
              onChange={(e) => updateAt(i, { command: e.target.value })}
              placeholder="npx"
              className="w-full px-2 py-1.5 rounded-[6px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[12px] font-mono"
            />
          </McpFieldRow>
          <McpFieldRow
            label="Args"
            hint="One argument per line. Paths with spaces stay intact."
          >
            <textarea
              value={s.args.join("\n")}
              onChange={(e) =>
                updateAt(i, {
                  args: e.target.value
                    .split("\n")
                    .map((a) => a.trim())
                    .filter((a) => a.length > 0),
                })
              }
              placeholder={
                "-y\n@modelcontextprotocol/server-filesystem\n/some/path with spaces"
              }
              rows={Math.max(3, s.args.length + 1)}
              className="w-full px-2 py-1.5 rounded-[6px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[12px] font-mono leading-snug resize-y"
            />
          </McpFieldRow>
          <McpFieldRow
            label="Env"
            hint="One KEY=VALUE per line. Used for API keys (GITHUB_TOKEN, etc.)."
          >
            <textarea
              value={Object.entries(s.env || {})
                .map(([k, v]) => `${k}=${v}`)
                .join("\n")}
              onChange={(e) =>
                updateAt(i, { env: parseEnvLines(e.target.value) })
              }
              placeholder="GITHUB_TOKEN=ghp_…"
              rows={2}
              className="w-full px-2 py-1.5 rounded-[6px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[12px] font-mono leading-snug resize-y"
            />
          </McpFieldRow>
          <McpFieldRow label="Cwd" hint="Override working directory. Empty = inherit.">
            <input
              type="text"
              value={s.working_dir ?? ""}
              onChange={(e) =>
                updateAt(i, {
                  working_dir:
                    e.target.value.trim() === "" ? null : e.target.value,
                })
              }
              placeholder=""
              className="w-full px-2 py-1.5 rounded-[6px] bg-[var(--color-surface-0)] border border-[var(--color-hairline)] text-[12px] font-mono"
            />
          </McpFieldRow>
        </div>
      ))}
      <button
        onClick={addServer}
        className="self-start px-3 py-1.5 rounded-[8px] text-[12px] font-medium border border-[var(--color-hairline)] hover:border-[var(--color-accent)] hover:bg-[var(--color-accent-soft)] hover:text-[var(--color-accent)]"
      >
        + Add server
      </button>
    </div>
  );
}

function McpFieldRow({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="grid grid-cols-[80px_1fr] gap-2 items-start">
      <div className="pt-1.5">
        <div className="text-[11px] text-[var(--color-text-tertiary)] uppercase tracking-wide font-medium">
          {label}
        </div>
        {hint && (
          <div className="text-[10px] text-[var(--color-text-tertiary)] mt-0.5 leading-tight">
            {hint}
          </div>
        )}
      </div>
      {children}
    </div>
  );
}

function parseEnvLines(s: string): Record<string, string> {
  // Each line is `KEY=VALUE`. Empty lines and lines without `=`
  // are skipped (so partial typing doesn't blow up the editor).
  const out: Record<string, string> = {};
  for (const line of s.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const eq = trimmed.indexOf("=");
    if (eq < 0) continue;
    const key = trimmed.slice(0, eq).trim();
    const value = trimmed.slice(eq + 1);
    if (key) out[key] = value;
  }
  return out;
}
