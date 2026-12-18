import { CheckCircle2, CircleAlert, Copy, Lock } from "lucide-react";

import type { Artifact } from "../core/types";
import { Badge, cx } from "../ui/kit";

const statusView = {
  ready: { tone: "ok", icon: CheckCircle2, label: "Ready", color: "text-emerald-400" },
  missing: { tone: "warn", icon: CircleAlert, label: "Missing", color: "text-amber-400" },
  locked: { tone: "bad", icon: Lock, label: "Locked", color: "text-rose-400" },
} as const;

export function ArtifactList({ artifacts }: { artifacts: Artifact[] }) {
  return (
    <ul className="space-y-2">
      {artifacts.map((a) => {
        const view = statusView[a.status];
        return (
          <li key={a.id} className="flex items-start gap-3 rounded-xl border border-line/60 px-3 py-2.5">
            <view.icon className={cx("mt-0.5 h-4 w-4 shrink-0", view.color)} />
            <div className="min-w-0 flex-1">
              <p className="truncate text-sm font-medium">{a.label}</p>
              <p className="truncate text-xs text-muted">{a.status === "ready" ? a.detail : a.hint ?? a.detail}</p>
            </div>
            {a.status !== "ready" && a.hint && (
              <button onClick={() => navigator.clipboard.writeText(a.hint!)} title="Copy command" className="rounded-md p-1 text-muted hover:bg-white/10 hover:text-fg">
                <Copy className="h-3.5 w-3.5" />
              </button>
            )}
            <Badge tone={view.tone}>{view.label}</Badge>
          </li>
        );
      })}
    </ul>
  );
}
