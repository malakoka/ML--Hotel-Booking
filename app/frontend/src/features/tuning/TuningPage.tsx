import { ArrowUpRight, Crown } from "lucide-react";
import { useMemo, useState } from "react";

import { useApi } from "../../core/api";
import { Chart, useChartTheme } from "../../ui/chart";
import { Badge, Card, CardTitle, Skeleton, cx } from "../../ui/kit";

type Params = Record<string, unknown>;
interface Trial { params: Params; score: number; std: number | null; extra: Record<string, number>; selected: boolean }
interface Model {
  id: string;
  name: string;
  method: string;
  metric: string;
  better?: "max" | "min";
  space: Record<string, unknown[]>;
  fixed: Params;
  best: Params;
  best_score: number;
  baseline_score: number;
  seconds: number;
  trials: Trial[];
}
interface Tuning { available: boolean; reason?: string; models: Model[]; notes: string[] }

const show = (value: unknown) => (value === null ? "None" : typeof value === "number" ? String(Number(value.toPrecision(4))) : String(value));
const seconds = (s: number) => (s >= 90 ? `${(s / 60).toFixed(1)} min` : `${s.toFixed(1)} s`);
const bestFirst = (model: Model) => (a: Trial, b: Trial) => (model.better === "min" ? a.score - b.score : b.score - a.score);
const improvement = (m: Model) => (m.better === "min" ? m.baseline_score - m.best_score : m.best_score - m.baseline_score);

export default function TuningPage() {
  const tasks = useApi<{ id: string; title: string }[]>("/tuning/tasks");
  const [task, setTask] = useState("classification");

  return (
    <div className="space-y-4 pb-6">
      <div className="glass inline-flex gap-1 rounded-xl p-1">
        {tasks.data?.map((t) => (
          <button key={t.id} onClick={() => setTask(t.id)} className={cx("rounded-lg px-4 py-1.5 text-sm font-medium transition", task === t.id ? "bg-accent/20 text-accent" : "text-muted hover:text-fg")}>
            {t.title}
          </button>
        ))}
      </div>
      <TaskView key={task} task={task} />
    </div>
  );
}

function TaskView({ task }: { task: string }) {
  const result = useApi<Tuning>(`/tuning/${task}`);
  const [chosen, setChosen] = useState(0);

  if (result.isLoading) return <Skeleton className="h-96" />;
  if (!result.data?.available) {
    return <Card><CardTitle>Not available</CardTitle><p className="text-sm text-muted">{result.data?.reason ?? result.error?.message}</p></Card>;
  }

  const model = result.data.models[Math.min(chosen, result.data.models.length - 1)];

  return (
    <>
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {result.data.models.map((m, i) => (
          <button key={m.id} onClick={() => setChosen(i)} className="text-left">
            <Card className={cx("transition hover:bg-white/[0.07]", i === chosen && "ring-2 ring-accent")}>
              <div className="flex items-center justify-between">
                <h3 className="font-semibold">{m.name}</h3>
                <Badge>{m.method}</Badge>
              </div>
              <div className="mt-3 flex items-end gap-2">
                <span className="text-2xl font-semibold tabular-nums">{m.best_score.toFixed(3)}</span>
                <span className="mb-1 inline-flex items-center text-xs text-muted">
                  from {m.baseline_score.toFixed(3)}
                  <Delta delta={improvement(m)} />
                </span>
              </div>
              <p className="mt-1 text-xs text-muted">{m.trials.length} trials · {seconds(m.seconds)}</p>
            </Card>
          </button>
        ))}
      </div>

      <ModelDetail model={model} />

      <ul className="space-y-1 px-1 text-xs text-muted">{result.data.notes.map((n) => <li key={n}>• {n}</li>)}</ul>
    </>
  );
}

function Delta({ delta }: { delta: number }) {
  const up = delta >= 0;
  return (
    <span className={cx("ml-2 inline-flex items-center rounded-full px-1.5 py-0.5 font-medium", up ? "bg-emerald-500/15 text-emerald-400" : "bg-rose-500/15 text-rose-400")}>
      <ArrowUpRight className={cx("h-3 w-3", !up && "rotate-90")} />
      {up ? "+" : ""}{delta.toFixed(3)}
    </span>
  );
}

function ModelDetail({ model }: { model: Model }) {
  return (
    <div className="grid gap-4 xl:grid-cols-5">
      <div className="space-y-4 xl:col-span-2">
        <Card>
          <CardTitle>Best configuration</CardTitle>
          <div className="flex flex-wrap gap-2">
            {Object.entries(model.best).map(([k, v]) => (
              <span key={k} className="rounded-lg bg-accent/15 px-3 py-1.5 font-mono text-xs ring-1 ring-accent/30">
                <span className="text-muted">{k} </span>{show(v)}
              </span>
            ))}
          </div>
          <p className="mt-3 text-xs text-muted">Optimised for: {model.metric}</p>
        </Card>

        <Card>
          <CardTitle>Search space</CardTitle>
          <dl className="space-y-3">
            {Object.entries(model.space).map(([name, values]) => (
              <div key={name}>
                <dt className="font-mono text-xs text-muted">{name}</dt>
                <dd className="mt-1 flex flex-wrap gap-1.5">
                  {values.map((v, i) => (
                    <Badge key={i} tone={show(v) === show(model.best[name]) ? "ok" : "neutral"}>{show(v)}</Badge>
                  ))}
                </dd>
              </div>
            ))}
          </dl>
          {Object.keys(model.fixed).length > 0 && (
            <p className="mt-4 border-t border-line/60 pt-3 text-xs text-muted">
              Fixed: {Object.entries(model.fixed).map(([k, v]) => `${k}=${show(v)}`).join(", ")}
            </p>
          )}
        </Card>
      </div>

      <div className="space-y-4 xl:col-span-3">
        <TrialsChart model={model} />
        <TrialsTable model={model} />
      </div>
    </div>
  );
}

function TrialsChart({ model }: { model: Model }) {
  const theme = useChartTheme();
  const sorted = useMemo(() => [...model.trials].sort(bestFirst(model)), [model]);

  const option = useMemo(
    () => ({
      tooltip: {
        trigger: "item",
        ...theme.tooltip,
        formatter: (p: { dataIndex: number }) => {
          const t = sorted[p.dataIndex];
          const lines = Object.entries(t.params).map(([k, v]) => `${k}: ${show(v)}`);
          const extras = Object.entries(t.extra).map(([k, v]) => `${k}: ${show(v)}`);
          return `<b>${t.score.toFixed(4)}</b>${t.std ? ` ± ${t.std.toFixed(4)}` : ""}<br/>${[...lines, ...extras].join("<br/>")}`;
        },
      },
      grid: { left: 8, right: 8, top: 16, bottom: 36, containLabel: true },
      xAxis: { type: "category", data: sorted.map((_, i) => i + 1), name: "Trials, best first", nameLocation: "middle", nameGap: 28, nameTextStyle: { color: theme.text }, axisLabel: { color: theme.text } },
      yAxis: { type: "value", scale: true, axisLabel: { color: theme.text }, splitLine: { lineStyle: { color: theme.grid } } },
      series: [
        {
          type: "bar",
          data: sorted.map((t) => ({ value: t.score, itemStyle: { color: t.selected ? "#f59e0b" : "#8b5cf6", opacity: t.selected ? 1 : 0.55, borderRadius: [4, 4, 0, 0] } })),
          markLine: { silent: true, symbol: "none", lineStyle: { color: "#22d3ee", type: "dashed" }, label: { color: theme.text, formatter: "baseline" }, data: [{ yAxis: model.baseline_score }] },
        },
      ],
    }),
    [sorted, model, theme],
  );

  return (
    <Card>
      <CardTitle>Every trial</CardTitle>
      <Chart option={option} height={280} />
    </Card>
  );
}

function TrialsTable({ model }: { model: Model }) {
  const [all, setAll] = useState(false);
  const sorted = useMemo(() => [...model.trials].sort(bestFirst(model)), [model]);
  const rows = all ? sorted : sorted.slice(0, 6);
  const extraKeys = Object.keys(sorted[0]?.extra ?? {});

  return (
    <Card>
      <CardTitle hint={sorted.length > 6 && <button onClick={() => setAll(!all)} className="text-xs text-accent">{all ? "Show top 6" : `Show all ${sorted.length}`}</button>}>Trials</CardTitle>
      <div className="scroll-thin overflow-x-auto">
        <table className="w-full min-w-[32rem] text-left text-xs">
          <thead className="text-muted uppercase">
            <tr><th className="py-2 pr-3">#</th><th className="pr-3">Parameters</th><th className="pr-3 text-right">Score</th>{extraKeys.map((k) => <th key={k} className="pr-3 text-right">{k.replace("_", " ")}</th>)}</tr>
          </thead>
          <tbody>
            {rows.map((t, i) => (
              <tr key={i} className={cx("border-t border-line/50", t.selected && "bg-accent/10")}>
                <td className="py-2 pr-3 text-muted">{i + 1}{t.selected && <Crown className="ml-1 inline h-3 w-3 text-accent" />}</td>
                <td className="pr-3 font-mono">{Object.entries(t.params).filter(([k]) => k !== "n_jobs").map(([k, v]) => `${k}=${show(v)}`).join("  ")}</td>
                <td className="pr-3 text-right tabular-nums">{t.score.toFixed(4)}{t.std ? <span className="text-muted"> ±{t.std.toFixed(3)}</span> : null}</td>
                {extraKeys.map((k) => <td key={k} className="pr-3 text-right tabular-nums text-muted">{show(t.extra[k])}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
