import { Crown } from "lucide-react";
import { useMemo, useState } from "react";

import { useApi } from "../../core/api";
import { Chart, palette, useChartTheme } from "../../ui/chart";
import { Badge, Card, CardTitle, Skeleton, cx } from "../../ui/kit";

interface Column { key: string; label: string; fmt: "pct" | "sec" | "num" | "int"; best: "max" | "min" | null }
interface Row { group: string; variant: string; selected: boolean; values: Record<string, number | null> }
interface Comparison {
  available: boolean;
  reason?: string;
  title: string;
  columns: Column[];
  rows: Row[];
  default_metric: string;
  notes: string[];
  source?: string;
}

const format = (value: number | null | undefined, fmt: Column["fmt"]) => {
  if (value === null || value === undefined) return "—";
  if (fmt === "pct") return `${(value * 100).toFixed(1)}%`;
  if (fmt === "sec") return value < 10 ? `${value.toFixed(2)}s` : `${value.toFixed(0)}s`;
  if (fmt === "int") return String(Math.round(value));
  return value.toFixed(3);
};

export default function ComparisonPage() {
  const tasks = useApi<{ id: string; title: string }[]>("/comparison/tasks");
  const [task, setTask] = useState("classification");

  return (
    <div className="space-y-4 pb-6">
      <div className="glass inline-flex gap-1 rounded-xl p-1">
        {tasks.data?.map((t) => (
          <button
            key={t.id}
            onClick={() => setTask(t.id)}
            className={cx("rounded-lg px-4 py-1.5 text-sm font-medium transition", task === t.id ? "bg-accent/20 text-accent" : "text-muted hover:text-fg")}
          >
            {t.title}
          </button>
        ))}
      </div>
      <TaskView key={task} task={task} />
    </div>
  );
}

function TaskView({ task }: { task: string }) {
  const result = useApi<Comparison>(`/comparison/${task}`);
  const [metric, setMetric] = useState<string | null>(null);

  if (result.isLoading) return <Skeleton className="h-96" />;
  if (!result.data?.available) {
    return <Card><CardTitle>Not available</CardTitle><p className="text-sm text-muted">{result.data?.reason ?? result.error?.message}</p></Card>;
  }

  const data = result.data;
  const active = metric ?? data.default_metric;

  return (
    <>
      <MetricChart data={data} metric={active} onMetric={setMetric} />
      <ResultsTable data={data} />
      <ul className="space-y-1 px-1 text-xs text-muted">
        {data.notes.map((note) => <li key={note}>• {note}</li>)}
        {data.source && <li>• Source: {data.source}</li>}
      </ul>
    </>
  );
}

function MetricChart({ data, metric, onMetric }: { data: Comparison; metric: string; onMetric: (m: string) => void }) {
  const theme = useChartTheme();
  const column = data.columns.find((c) => c.key === metric) ?? data.columns[0];
  const groups = useMemo(() => [...new Set(data.rows.map((r) => r.group))], [data]);
  const variants = useMemo(() => [...new Set(data.rows.map((r) => r.variant))], [data]);

  const option = useMemo(
    () => ({
      color: palette,
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, ...theme.tooltip, valueFormatter: (v: number) => format(v, column.fmt) },
      legend: { top: 0, textStyle: { color: theme.text } },
      grid: { left: 8, right: 8, top: 36, bottom: 8, containLabel: true },
      xAxis: { type: "category", data: groups, axisLabel: { color: theme.text, interval: 0 } },
      yAxis: { type: "value", axisLabel: { color: theme.text }, splitLine: { lineStyle: { color: theme.grid } } },
      series: variants.map((variant) => ({
        name: variant,
        type: "bar",
        itemStyle: { borderRadius: [6, 6, 0, 0] },
        data: groups.map((group) => data.rows.find((r) => r.group === group && r.variant === variant)?.values[column.key] ?? null),
      })),
    }),
    [data, column, groups, variants, theme],
  );

  return (
    <Card>
      <CardTitle
        hint={
          <select
            value={metric}
            onChange={(e) => onMetric(e.target.value)}
            className="rounded-lg border border-line bg-transparent px-2 py-1 text-xs outline-none"
          >
            {data.columns.map((c) => <option key={c.key} value={c.key} className="bg-slate-900">{c.label}</option>)}
          </select>
        }
      >
        {data.title} · {column.label}
      </CardTitle>
      <Chart option={option} height={300} />
    </Card>
  );
}

function ResultsTable({ data }: { data: Comparison }) {
  const best = useMemo(() => {
    const result: Record<string, number> = {};
    for (const column of data.columns) {
      if (!column.best) continue;
      const values = data.rows.map((r) => r.values[column.key]).filter((v): v is number => v !== null && v !== undefined);
      if (values.length) result[column.key] = column.best === "max" ? Math.max(...values) : Math.min(...values);
    }
    return result;
  }, [data]);

  return (
    <Card>
      <div className="scroll-thin overflow-x-auto">
        <table className="w-full min-w-[40rem] text-left text-sm">
          <thead className="text-xs text-muted uppercase">
            <tr>
              <th className="py-2 pr-4">Model</th>
              <th className="pr-4">Setting</th>
              {data.columns.map((c) => <th key={c.key} className="px-2 text-right">{c.label}</th>)}
            </tr>
          </thead>
          <tbody>
            {data.rows.map((row) => (
              <tr key={`${row.group}-${row.variant}`} className={cx("border-t border-line/50", row.selected && "bg-accent/10")}>
                <td className="py-2.5 pr-4 font-medium">
                  {row.group}
                  {row.selected && <Crown className="ml-2 inline h-3.5 w-3.5 text-accent" />}
                </td>
                <td className="pr-4"><Badge tone={row.selected ? "ok" : "neutral"}>{row.variant}</Badge></td>
                {data.columns.map((c) => {
                  const value = row.values[c.key];
                  const isBest = c.best && value !== null && value !== undefined && value === best[c.key];
                  return (
                    <td key={c.key} className={cx("px-2 text-right tabular-nums", isBest ? "font-semibold text-accent" : "text-muted")}>
                      {format(value, c.fmt)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
