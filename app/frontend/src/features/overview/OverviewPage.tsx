import { BadgeCheck, ExternalLink } from "lucide-react";
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";

import { useApi } from "../../core/api";
import type { Artifact } from "../../core/types";
import { ArtifactList } from "../../shared/ArtifactList";
import { Chart, useChartTheme } from "../../ui/chart";
import { AnimatedNumber, Badge, Card, CardTitle, Icon, Skeleton, Stat, cx } from "../../ui/kit";
import type { Dataset } from "./types";

const percent = (n: number) => `${(n * 100).toFixed(1)}%`;

export default function OverviewPage() {
  const dataset = useApi<Dataset>("/overview/dataset");
  const artifacts = useApi<Artifact[]>("/overview/artifacts");

  if (dataset.isLoading) {
    return (
      <div className="grid gap-4 md:grid-cols-4">
        {Array.from({ length: 4 }, (_, i) => <Skeleton key={i} className="h-32" />)}
        <Skeleton className="h-80 md:col-span-4" />
      </div>
    );
  }

  if (dataset.isError || !dataset.data?.available) {
    return (
      <Card>
        <CardTitle>Dataset unavailable</CardTitle>
        <p className="text-sm text-muted">{dataset.data?.reason ?? dataset.error?.message}. Run <code>python prepare.py</code> first.</p>
      </Card>
    );
  }

  const data = dataset.data;

  return (
    <div className="grid grid-cols-1 gap-4 pb-6 md:grid-cols-2 xl:grid-cols-4">
      <Card className="xl:col-span-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <p className="text-xs font-semibold tracking-[0.2em] text-muted uppercase">City Hotel · H2</p>
            <h2 className="text-gradient mt-1 text-3xl font-semibold tracking-tight md:text-4xl">Hotel booking demand</h2>
            <p className="mt-2 max-w-xl text-sm text-muted">
              Cancellation, ADR and segmentation modelling on {data.rows.toLocaleString()} bookings arriving {data.period.from} to {data.period.to}.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={data.source_verified ? "ok" : "warn"}>
              <BadgeCheck className="h-3.5 w-3.5" /> {data.source_verified ? "Source SHA-256 verified" : "Source not verified"}
            </Badge>
            <a href={data.article_url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-xs text-muted hover:text-fg">
              Dataset paper <ExternalLink className="h-3 w-3" />
            </a>
          </div>
        </div>
      </Card>

      <Stat label="Bookings" icon="BedDouble" delay={0.05} sub="Original City Hotel records">
        <AnimatedNumber value={data.rows} />
      </Stat>
      <Stat label="Columns" icon="Columns3" delay={0.1} sub={`${data.columns.filter((c) => c.kind === "text").length} categorical, ${data.columns.filter((c) => c.kind === "number").length} numeric`}>
        <AnimatedNumber value={data.columns.length} />
      </Stat>
      <Stat label="Cancellation rate" icon="CalendarX2" delay={0.15} sub="Share of bookings canceled">
        <AnimatedNumber value={data.cancel_rate * 100} format={(n) => `${n.toFixed(1)}%`} />
      </Stat>
      <Stat label="Mean ADR" icon="Banknote" delay={0.2} sub={`Median ${data.adr.median.toFixed(1)}`}>
        <AnimatedNumber value={data.adr.mean} format={(n) => n.toFixed(1)} />
      </Stat>

      <SelectedModels />

      <MonthlyCard data={data} />
      <SegmentsCard data={data} />
      <SplitCard data={data} />
      <ArtifactsCard artifacts={artifacts.data} loading={artifacts.isLoading} />
      <SchemaCard data={data} />
    </div>
  );
}

interface SelectedTile {
  task: string;
  icon: string;
  accent: string;
  link: string;
  model: string;
  headline: { label: string; value: string };
  facts: [string, string][];
  note: string;
}

function SelectedModels() {
  const tiles = useApi<SelectedTile[]>("/overview/selected");
  if (!tiles.data?.length) return null;

  return (
    <div className="grid gap-4 md:grid-cols-3 md:col-span-2 xl:col-span-4">
      {tiles.data.map((t, i) => (
        <Link key={t.task} to={t.link} data-accent={t.accent} className="block">
          <Card delay={0.22 + i * 0.05} className="group relative h-full overflow-hidden transition hover:bg-white/[0.07]">
            <div className="absolute -top-10 -right-10 h-32 w-32 rounded-full bg-accent/20 blur-2xl" />
            <div className="relative flex items-center justify-between text-muted">
              <span className="text-xs font-semibold tracking-wider uppercase">{t.task}</span>
              <Icon name={t.icon} className="h-4 w-4 text-accent" />
            </div>
            <p className="relative mt-2 font-semibold">{t.model}</p>
            <div className="relative mt-3 flex items-baseline gap-2">
              <span className="text-gradient text-4xl font-semibold tabular-nums">{t.headline.value}</span>
              <span className="text-xs text-muted">{t.headline.label}</span>
            </div>
            <dl className="relative mt-3 grid grid-cols-3 gap-2 text-center">
              {t.facts.map(([label, value]) => (
                <div key={label} className="rounded-lg border border-line/60 px-1 py-1.5">
                  <dt className="text-[9px] tracking-wider text-muted uppercase">{label}</dt>
                  <dd className="text-sm font-semibold tabular-nums">{value}</dd>
                </div>
              ))}
            </dl>
            <p className="relative mt-3 text-xs text-muted">{t.note}</p>
          </Card>
        </Link>
      ))}
    </div>
  );
}

function MonthlyCard({ data }: { data: Dataset }) {
  const theme = useChartTheme();
  const option = useMemo(
    () => ({
      color: [theme.palette[0], theme.palette[2]],
      tooltip: { trigger: "axis", ...theme.tooltip },
      legend: { top: 0, textStyle: { color: theme.text } },
      grid: { left: 8, right: 8, top: 36, bottom: 8, containLabel: true },
      xAxis: { type: "category", data: data.monthly.map((m) => m.month), axisLabel: { color: theme.text }, axisLine: { lineStyle: { color: theme.grid } } },
      yAxis: [
        { type: "value", axisLabel: { color: theme.text }, splitLine: { lineStyle: { color: theme.grid } } },
        { type: "value", axisLabel: { color: theme.text, formatter: (v: number) => `${v * 100}%` }, splitLine: { show: false }, min: 0, max: 1 },
      ],
      series: [
        { name: "Bookings", type: "bar", data: data.monthly.map((m) => m.bookings), itemStyle: { borderRadius: [6, 6, 0, 0], opacity: 0.85 } },
        { name: "Cancellation rate", type: "line", yAxisIndex: 1, smooth: true, symbolSize: 6, data: data.monthly.map((m) => m.cancel_rate) },
      ],
    }),
    [data, theme],
  );

  return (
    <Card delay={0.25} className="md:col-span-2 xl:col-span-3">
      <CardTitle>Bookings and cancellations by arrival month</CardTitle>
      <Chart option={option} height={300} />
    </Card>
  );
}

function SegmentsCard({ data }: { data: Dataset }) {
  const theme = useChartTheme();
  const option = useMemo(
    () => ({
      color: theme.palette,
      tooltip: { trigger: "item", ...theme.tooltip },
      series: [
        {
          type: "pie",
          radius: ["55%", "80%"],
          itemStyle: { borderRadius: 8, borderColor: "transparent", borderWidth: 3 },
          label: { show: false },
          data: data.segments.map((s) => ({ name: s.name, value: s.bookings })),
        },
      ],
    }),
    [data, theme],
  );

  return (
    <Card delay={0.3}>
      <CardTitle>Market segments</CardTitle>
      <Chart option={option} height={190} />
      <ul className="mt-2 space-y-1.5 text-xs">
        {data.segments.slice(0, 5).map((s, i) => (
          <li key={s.name} className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full" style={{ background: theme.palette[i % theme.palette.length] }} />
            <span className="text-muted">{s.name}</span>
            <span className="ml-auto tabular-nums">{percent(s.bookings / data.rows)}</span>
          </li>
        ))}
      </ul>
    </Card>
  );
}

function SplitCard({ data }: { data: Dataset }) {
  const split = data.split;
  const parts = [
    { key: "train", label: "Train", color: "bg-accent" },
    { key: "validation", label: "Validation", color: "bg-accent-2" },
    { key: "test", label: "Test (reserved)", color: "bg-amber-400" },
  ] as const;

  return (
    <Card delay={0.35}>
      <CardTitle hint={split && <Badge>seed {split.seed}</Badge>}>Shared split</CardTitle>
      {split ? (
        <>
          <div className="flex h-3 overflow-hidden rounded-full">
            {parts.map((p) => (
              <div key={p.key} className={p.color} style={{ width: `${(split.rows[p.key] / data.rows) * 100}%` }} />
            ))}
          </div>
          <ul className="mt-4 space-y-2 text-sm">
            {parts.map((p) => (
              <li key={p.key} className="flex items-center gap-2">
                <span className={cx("h-2 w-2 rounded-full", p.color)} />
                <span className="text-muted">{p.label}</span>
                <span className="ml-auto tabular-nums">{split.rows[p.key].toLocaleString()}</span>
              </li>
            ))}
          </ul>
          <p className="mt-3 text-xs text-muted">Grouped by identical input vectors, so duplicates never straddle partitions.</p>
        </>
      ) : (
        <p className="text-sm text-muted">Split metadata not found.</p>
      )}
    </Card>
  );
}

function ArtifactsCard({ artifacts, loading }: { artifacts?: Artifact[]; loading: boolean }) {
  return (
    <Card delay={0.4} className="md:col-span-2">
      <CardTitle>Artifact health</CardTitle>
      {loading && <Skeleton className="h-40" />}
      {artifacts && <ArtifactList artifacts={artifacts} />}
    </Card>
  );
}
function SchemaCard({ data }: { data: Dataset }) {
  const [onlyMissing, setOnlyMissing] = useState(false);
  const rows = onlyMissing ? data.columns.filter((c) => c.missing > 0) : data.columns;

  return (
    <Card delay={0.45} className="md:col-span-2 xl:col-span-4">
      <CardTitle
        hint={
          <label className="flex cursor-pointer items-center gap-2 text-xs text-muted">
            <input type="checkbox" checked={onlyMissing} onChange={(e) => setOnlyMissing(e.target.checked)} className="accent-[var(--accent)]" />
            Only columns with missing values
          </label>
        }
      >
        Schema
      </CardTitle>
      <div className="scroll-thin max-h-72 overflow-auto">
        <table className="w-full text-left text-sm">
          <thead className="sticky top-0 bg-bg/90 text-xs text-muted uppercase backdrop-blur">
            <tr><th className="py-2 pr-4">Column</th><th className="pr-4">Type</th><th className="pr-4 text-right">Unique</th><th className="text-right">Missing</th></tr>
          </thead>
          <tbody>
            {rows.map((c) => (
              <tr key={c.name} className="border-t border-line/50">
                <td className="py-2 pr-4 font-medium">{c.name}</td>
                <td className="pr-4"><Badge>{c.kind}</Badge></td>
                <td className="pr-4 text-right tabular-nums text-muted">{c.unique.toLocaleString()}</td>
                <td className={cx("text-right tabular-nums", c.missing ? "text-amber-400" : "text-muted")}>{c.missing}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
