import { Search, ShieldAlert, Target } from "lucide-react";
import { useMemo, useState } from "react";

import { useApi } from "../../core/api";
import { Chart, palette, useChartTheme } from "../../ui/chart";
import { Card, CardTitle, Skeleton, cx } from "../../ui/kit";

interface Column { name: string; kind: "number" | "category"; missing: number; target: boolean; note: string }
interface Bin { label: string; count: number; cancel_rate: number; adr: number }
interface Detail {
  name: string;
  kind: "number" | "category";
  unique: number;
  missing: number;
  bins: Bin[];
  stats?: { mean: number; median: number; std: number; min: number; max: number };
  capped_at?: number;
  excluded_above?: number;
  shown?: number;
}

type Measure = "cancel_rate" | "adr";

export default function ExplorerPage() {
  const columns = useApi<Column[]>("/explorer/columns");
  const [selected, setSelected] = useState("LeadTime");
  const [query, setQuery] = useState("");

  const visible = useMemo(
    () => (columns.data ?? []).filter((c) => c.name.toLowerCase().includes(query.toLowerCase())),
    [columns.data, query],
  );
  const current = columns.data?.find((c) => c.name === selected);

  return (
    <div className="grid gap-4 pb-6 lg:grid-cols-4">
      <Card className="lg:col-span-1 lg:self-start">
        <div className="mb-3 flex items-center gap-2 rounded-lg border border-line bg-white/5 px-3 py-2">
          <Search className="h-4 w-4 text-muted" />
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Find a column" className="w-full bg-transparent text-sm outline-none placeholder:text-muted" />
        </div>
        {!columns.data && <Skeleton className="h-96" />}
        <ul className="scroll-thin max-h-[32rem] space-y-0.5 overflow-y-auto">
          {visible.map((c) => (
            <li key={c.name}>
              <button
                onClick={() => setSelected(c.name)}
                className={cx("flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-sm transition", c.name === selected ? "bg-accent/15 text-fg ring-1 ring-accent/40" : "text-muted hover:bg-white/5 hover:text-fg")}
              >
                <span className="truncate">{c.name}</span>
                {c.target && <Target className="ml-auto h-3.5 w-3.5 shrink-0 text-accent" />}
                {!c.target && c.note && <ShieldAlert className="ml-auto h-3.5 w-3.5 shrink-0 text-amber-400" />}
              </button>
            </li>
          ))}
        </ul>
        <p className="mt-3 flex items-center gap-1.5 text-xs text-muted"><ShieldAlert className="h-3.5 w-3.5 text-amber-400" /> kept out of the models</p>
      </Card>

      <div className="space-y-4 lg:col-span-3">
        {current && <Detail key={selected} column={current} />}
      </div>
    </div>
  );
}

function Detail({ column }: { column: Column }) {
  const detail = useApi<Detail>(`/explorer/column/${column.name}`);
  const [measure, setMeasure] = useState<Measure>("cancel_rate");

  if (!detail.data) return <Skeleton className="h-[30rem]" />;
  const data = detail.data;

  return (
    <>
      {column.note && (
        <Card className="border-amber-500/30">
          <p className="flex items-start gap-2 text-sm">
            {column.target ? <Target className="mt-0.5 h-4 w-4 shrink-0 text-accent" /> : <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />}
            <span><span className="font-medium">{column.target ? "Target. " : "Excluded from modelling. "}</span><span className="text-muted">{column.note}</span></span>
          </p>
        </Card>
      )}

      <Card>
        <CardTitle
          hint={
            <div className="glass inline-flex gap-1 rounded-lg p-0.5 text-xs">
              {([["cancel_rate", "Cancellation rate"], ["adr", "Mean ADR"]] as const).map(([key, label]) => (
                <button key={key} onClick={() => setMeasure(key)} className={cx("rounded-md px-2.5 py-1", measure === key ? "bg-accent/20 text-accent" : "text-muted hover:text-fg")}>{label}</button>
              ))}
            </div>
          }
        >
          {data.name}
        </CardTitle>
        <DistributionChart data={data} measure={measure} />
        {data.kind === "number" && data.excluded_above ? (
          <p className="mt-2 text-xs text-muted">Chart capped at {data.capped_at} to keep the long tail from flattening it ({data.excluded_above.toLocaleString()} larger values not drawn).</p>
        ) : null}
        {data.kind === "category" && data.unique > (data.shown ?? 0) && (
          <p className="mt-2 text-xs text-muted">Showing the {data.shown} most common of {data.unique.toLocaleString()} values.</p>
        )}
      </Card>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Fact label="Distinct values" value={data.unique.toLocaleString()} />
        <Fact label="Missing" value={data.missing.toLocaleString()} />
        {data.stats ? (
          <>
            <Fact label="Mean" value={String(data.stats.mean)} />
            <Fact label="Median" value={String(data.stats.median)} />
            <Fact label="Std. dev." value={String(data.stats.std)} />
            <Fact label="Min" value={String(data.stats.min)} />
            <Fact label="Max" value={String(data.stats.max)} />
          </>
        ) : (
          <Fact label="Kind" value="Categorical" />
        )}
      </div>
    </>
  );
}

function Fact({ label, value }: { label: string; value: string }) {
  return (
    <Card className="!p-4">
      <p className="text-[10px] tracking-wider text-muted uppercase">{label}</p>
      <p className="mt-1 text-xl font-semibold tabular-nums">{value}</p>
    </Card>
  );
}

function DistributionChart({ data, measure }: { data: Detail; measure: Measure }) {
  const theme = useChartTheme();
  const isRate = measure === "cancel_rate";

  const option = useMemo(
    () => ({
      color: [palette[0], palette[2]],
      tooltip: { trigger: "axis", ...theme.tooltip },
      legend: { top: 0, textStyle: { color: theme.text } },
      grid: { left: 8, right: 8, top: 36, bottom: 8, containLabel: true },
      xAxis: { type: "category", data: data.bins.map((b) => b.label), axisLabel: { color: theme.text, hideOverlap: true } },
      yAxis: [
        { type: "value", name: "Bookings", nameTextStyle: { color: theme.text }, axisLabel: { color: theme.text }, splitLine: { lineStyle: { color: theme.grid } } },
        {
          type: "value",
          axisLabel: { color: theme.text, formatter: (v: number) => (isRate ? `${Math.round(v * 100)}%` : String(v)) },
          splitLine: { show: false },
          ...(isRate ? { min: 0, max: 1 } : {}),
        },
      ],
      series: [
        { name: "Bookings", type: "bar", data: data.bins.map((b) => b.count), itemStyle: { borderRadius: [5, 5, 0, 0], opacity: 0.85 } },
        {
          name: isRate ? "Cancellation rate" : "Mean ADR",
          type: "line",
          yAxisIndex: 1,
          smooth: true,
          symbolSize: 6,
          data: data.bins.map((b) => (isRate ? b.cancel_rate : b.adr)),
          tooltip: { valueFormatter: (v: number) => (isRate ? `${(v * 100).toFixed(1)}%` : v.toFixed(1)) },
        },
      ],
    }),
    [data, isRate, theme],
  );

  return <Chart option={option} height={360} />;
}
