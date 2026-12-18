import { BadgeCheck, Ban, Crosshair, Minus } from "lucide-react";
import { useMemo, useState } from "react";

import { useApi } from "../../core/api";
import { Card, CardTitle, Skeleton, cx } from "../../ui/kit";

type State = "used" | "excluded" | "target" | "unused";
const TASKS = ["regression", "classification", "clustering"] as const;
type Task = (typeof TASKS)[number];

interface Audit {
  columns: { name: string; reason: string; audit: { availability: string; risk: string; meaning: string } | null; tasks: Record<Task, State> }[];
  safeguards: { title: string; detail: string }[];
}

const view: Record<State, { label: string; classes: string; icon: typeof Ban }> = {
  used: { label: "Used", classes: "bg-emerald-500/15 text-emerald-400 ring-emerald-500/30", icon: BadgeCheck },
  excluded: { label: "Excluded", classes: "bg-rose-500/15 text-rose-400 ring-rose-500/30", icon: Ban },
  target: { label: "Target", classes: "bg-sky-500/15 text-sky-300 ring-sky-400/40", icon: Crosshair },
  unused: { label: "Not selected", classes: "bg-white/5 text-muted ring-line", icon: Minus },
};

export default function LeakagePage() {
  const audit = useApi<Audit>("/leakage/audit");
  const [only, setOnly] = useState<State | "all">("all");

  const counts = useMemo(() => {
    const result = Object.fromEntries(TASKS.map((t) => [t, { used: 0, excluded: 0, target: 0, unused: 0 }])) as Record<Task, Record<State, number>>;
    audit.data?.columns.forEach((c) => TASKS.forEach((t) => result[t][c.tasks[t]]++));
    return result;
  }, [audit.data]);

  if (!audit.data) return <Skeleton className="h-[34rem]" />;

  const rows = audit.data.columns.filter((c) => only === "all" || TASKS.some((t) => c.tasks[t] === only));

  return (
    <div className="space-y-4 pb-6">
      <div className="grid gap-4 md:grid-cols-3">
        {TASKS.map((task, i) => (
          <Card key={task} delay={i * 0.05}>
            <h3 className="text-sm font-semibold tracking-wide text-muted uppercase">{task}</h3>
            <div className="mt-3 flex items-baseline gap-2">
              <span className="text-4xl font-semibold tabular-nums">{counts[task].used}</span>
              <span className="text-sm text-muted">columns used</span>
            </div>
            <p className="mt-1 text-xs text-muted">
              {counts[task].excluded} excluded{counts[task].target ? " · 1 target" : ""}{counts[task].unused ? ` · ${counts[task].unused} not selected` : ""}
            </p>
          </Card>
        ))}
      </div>

      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        {audit.data.safeguards.map((s, i) => (
          <Card key={s.title} delay={0.15 + i * 0.04}>
            <p className="flex items-center gap-2 font-medium"><BadgeCheck className="h-4 w-4 shrink-0 text-emerald-400" />{s.title}</p>
            <p className="mt-2 text-sm text-muted">{s.detail}</p>
          </Card>
        ))}
      </div>

      <Card>
        <CardTitle
          hint={
            <div className="glass inline-flex gap-1 rounded-lg p-0.5 text-xs">
              {(["all", "used", "excluded", "target"] as const).map((key) => (
                <button key={key} onClick={() => setOnly(key)} className={cx("rounded-md px-2.5 py-1 capitalize", only === key ? "bg-accent/20 text-accent" : "text-muted hover:text-fg")}>{key}</button>
              ))}
            </div>
          }
        >
          Column usage by task
        </CardTitle>
        <div className="scroll-thin max-h-[34rem] overflow-auto">
          <table className="w-full min-w-[44rem] text-left text-sm">
            <thead className="sticky top-0 bg-bg/90 text-xs text-muted uppercase backdrop-blur">
              <tr><th className="py-2 pr-4">Column</th>{TASKS.map((t) => <th key={t} className="pr-3">{t}</th>)}<th>Why</th></tr>
            </thead>
            <tbody>
              {rows.map((c) => (
                <tr key={c.name} className="border-t border-line/50 align-top">
                  <td className="py-2.5 pr-4 font-medium">{c.name}</td>
                  {TASKS.map((t) => {
                    const v = view[c.tasks[t]];
                    return (
                      <td key={t} className="pr-3 py-2">
                        <span className={cx("inline-flex items-center gap-1 whitespace-nowrap rounded-full px-2 py-0.5 text-xs ring-1", v.classes)}><v.icon className="h-3 w-3" />{v.label}</span>
                      </td>
                    );
                  })}
                  <td className="py-2.5 text-xs text-muted">
                    {c.audit?.meaning && <p className="text-fg/80">{c.audit.meaning}</p>}
                    {c.reason && <p>{c.reason}</p>}
                    {c.audit && <p className="mt-0.5">Availability: {c.audit.availability}. Risk: {c.audit.risk}.</p>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
