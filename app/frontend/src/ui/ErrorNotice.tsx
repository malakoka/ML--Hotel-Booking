import { Copy, TriangleAlert } from "lucide-react";

import type { ApiError } from "../core/api";
import { Card } from "./kit";

/** Friendly state for any backend error; shows the fix command when an artifact is missing. */
export function ErrorNotice({ error, title = "Something went wrong" }: { error: ApiError; title?: string }) {
  return (
    <Card className="border-amber-500/30">
      <div className="flex items-start gap-3">
        <TriangleAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
        <div className="min-w-0">
          <p className="font-medium">{error.status === 503 ? "Not available on this machine yet" : title}</p>
          <p className="mt-1 text-sm text-muted">{error.message}</p>
          {error.hint && (
            <button
              onClick={() => navigator.clipboard.writeText(error.hint!)}
              className="mt-3 inline-flex max-w-full items-center gap-2 rounded-lg bg-black/30 px-3 py-2 font-mono text-xs text-fg"
              title="Copy command"
            >
              <span className="truncate">{error.hint}</span>
              <Copy className="h-3.5 w-3.5 shrink-0 text-muted" />
            </button>
          )}
        </div>
      </div>
    </Card>
  );
}
