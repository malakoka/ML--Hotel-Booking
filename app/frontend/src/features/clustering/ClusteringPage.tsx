import { Loader2, MapPin } from "lucide-react";
import { useMemo, useState } from "react";

import { useApi, usePost } from "../../core/api";
import { BookingForm, type Booking } from "../../shared/BookingForm";
import { Chart, palette, useChartTheme } from "../../ui/chart";
import { ErrorNotice } from "../../ui/ErrorNotice";
import { Badge, Card, CardTitle, Skeleton, cx } from "../../ui/kit";

interface Segment {
  cluster: number;
  name: string;
  blurb: string;
  bookings: number;
  fraction: number;
  lead_time_median_days: number;
  total_nights_median: number;
  adults_mean: number;
  children_mean: number;
  MarketSegment_mode: string;
  MarketSegment_mode_fraction: number;
  rules: { rule: string; precision: number; recall: number; jaccard: number }[];
}

interface Summary {
  available: boolean;
  reason?: string;
  segments: Segment[];
  comparison: Record<string, number | string>[];
  total: number;
}

interface Found { cluster: number; name: string; blurb: string; x: number; y: number }

export default function ClusteringPage() {
  const summary = useApi<Summary>("/clustering/summary");
  const [booking, setBooking] = useState<Booking>({});
  const segment = usePost<Found, { booking: Booking }>("/clustering/segment");

  if (summary.isLoading) return <Skeleton className="h-96" />;
  if (!summary.data?.available) {
    return <Card><CardTitle>Not available</CardTitle><p className="text-sm text-muted">{summary.data?.reason ?? summary.error?.message}</p></Card>;
  }

  return (
    <div className="space-y-4 pb-6">
      <div className="grid gap-4 md:grid-cols-3">
        {summary.data.segments.map((s, i) => <SegmentCard key={s.cluster} segment={s} color={palette[i % palette.length]} active={segment.data?.cluster === s.cluster} />)}
      </div>

      <ClusterMap segments={summary.data.segments} found={segment.data} />

      <KSelection />

      <div className="grid gap-4 xl:grid-cols-5">
        <div className="xl:col-span-3"><BookingForm schemaPath="/clustering/schema" onChange={setBooking} /></div>
        <div className="space-y-4 xl:col-span-2">
          <Card>
            <CardTitle>Segment finder</CardTitle>
            <p className="text-sm text-muted">Describe a booking to see which discovered segment it falls into and where it lands on the map.</p>
            <button
              onClick={() => segment.mutate({ booking })}
              disabled={segment.isPending || !Object.keys(booking).length}
              className="mt-4 inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-accent to-accent-2 px-5 py-2.5 text-sm font-semibold text-slate-950 shadow-lg shadow-accent/25 transition hover:brightness-110 disabled:opacity-60"
            >
              {segment.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <MapPin className="h-4 w-4" />}
              Find segment
            </button>
            {segment.data && (
              <div className="mt-5 rounded-xl border border-line/60 p-4">
                <Badge tone="ok">Cluster {segment.data.cluster}</Badge>
                <p className="mt-2 text-lg font-semibold">{segment.data.name}</p>
                <p className="mt-1 text-sm text-muted">{segment.data.blurb}</p>
              </div>
            )}
          </Card>
          {segment.error && <ErrorNotice error={segment.error} title="Could not assign a segment" />}
          <Comparison rows={summary.data.comparison} />
        </div>
      </div>

      <Figures />
    </div>
  );
}

function SegmentCard({ segment, color, active }: { segment: Segment; color: string; active: boolean }) {
  return (
    <Card className={cx("relative overflow-hidden transition", active && "ring-2 ring-accent")}>
      <div className="absolute inset-x-0 top-0 h-1" style={{ background: color }} />
      <div className="flex items-center justify-between">
        <h3 className="text-lg font-semibold">{segment.name}</h3>
        <Badge>{(segment.fraction * 100).toFixed(1)}%</Badge>
      </div>
      <p className="mt-1 min-h-10 text-sm text-muted">{segment.blurb}</p>
      <dl className="mt-4 grid grid-cols-3 gap-2 text-center">
        <Fact label="Bookings" value={segment.bookings.toLocaleString()} />
        <Fact label="Lead time" value={`${segment.lead_time_median_days}d`} />
        <Fact label="Nights" value={String(segment.total_nights_median)} />
      </dl>
      {segment.rules[0] && (
        <p className="mt-4 text-xs text-muted">
          Closest simple rule: <span className="font-mono text-fg">{segment.rules[0].rule}</span> ({(segment.rules[0].jaccard * 100).toFixed(0)}% overlap)
        </p>
      )}
    </Card>
  );
}

function Fact({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-line/60 px-2 py-2">
      <dt className="text-[10px] tracking-wider text-muted uppercase">{label}</dt>
      <dd className="mt-0.5 font-semibold tabular-nums">{value}</dd>
    </div>
  );
}

function ClusterMap({ segments, found }: { segments: Segment[]; found?: Found }) {
  const scatter = useApi<{ explained: number[]; points: [number, number, number][] }>("/clustering/scatter");
  const theme = useChartTheme();

  const option = useMemo(() => {
    if (!scatter.data) return {};
    const series: object[] = segments.map((s, i) => ({
      name: s.name,
      type: "scatter",
      symbolSize: 4,
      large: true,
      itemStyle: { color: palette[i % palette.length], opacity: 0.55 },
      data: scatter.data!.points.filter((p) => p[2] === s.cluster).map((p) => [p[0], p[1]]),
    }));
    if (found) {
      series.push({
        name: "Your booking",
        type: "scatter",
        symbol: "pin",
        symbolSize: 38,
        itemStyle: { color: "#ffffff", borderColor: "#000", borderWidth: 1 },
        data: [[found.x, found.y]],
        z: 10,
      });
    }
    const [a, b] = scatter.data.explained;
    return {
      tooltip: { show: false },
      legend: { top: 0, textStyle: { color: theme.text } },
      grid: { left: 8, right: 8, top: 64, bottom: 36, containLabel: true },
      xAxis: { type: "value", name: `PC1 (${(a * 100).toFixed(1)}%)`, nameLocation: "middle", nameGap: 28, nameTextStyle: { color: theme.text }, axisLabel: { color: theme.text }, splitLine: { lineStyle: { color: theme.grid } } },
      yAxis: { type: "value", name: `PC2 (${(b * 100).toFixed(1)}%)`, nameLocation: "end", nameGap: 14, nameTextStyle: { color: theme.text, align: "left" }, axisLabel: { color: theme.text }, splitLine: { lineStyle: { color: theme.grid } } },
      series,
    };
  }, [scatter.data, segments, found, theme]);

  return (
    <Card>
      <CardTitle hint={scatter.data && <Badge>{scatter.data.points.length.toLocaleString()} sampled bookings</Badge>}>Cluster map</CardTitle>
      {scatter.isLoading && <Skeleton className="h-96" />}
      {scatter.error && <ErrorNotice error={scatter.error} title="Cluster map unavailable" />}
      {scatter.data && <Chart option={option} height={420} />}
    </Card>
  );
}

interface KRow {
  k: number;
  inertia: number;
  silhouette: number | null;
  silhouette_min: number | null;
  silhouette_max: number | null;
  davies_bouldin: number | null;
  init_ari: number | null;
  smallest_cluster: number;
  subsample_ari: number | null;
}

interface KSelectionData {
  available: boolean;
  rows: KRow[];
  training_rows: number;
  seeds: number;
  elbow_hints: { range_start: number; range_end: number; chord_hint_k: number }[];
  limitations: string[];
}

type KView = "elbow" | "silhouette" | "davies" | "stability";

function KSelection() {
  const data = useApi<KSelectionData>("/clustering/k-selection");
  const theme = useChartTheme();
  const [view, setView] = useState<KView>("silhouette");

  const option = useMemo(() => {
    if (!data.data?.available) return {};
    const rows = data.data.rows;
    const ks = rows.map((r) => String(r.k));
    const base = {
      tooltip: { trigger: "axis", ...theme.tooltip },
      legend: { top: 0, textStyle: { color: theme.text } },
      grid: { left: 8, right: 8, top: 36, bottom: 28, containLabel: true },
      xAxis: { type: "category", data: ks, name: "Clusters (k)", nameLocation: "middle", nameGap: 26, nameTextStyle: { color: theme.text }, axisLabel: { color: theme.text } },
      yAxis: { type: "value", scale: true, axisLabel: { color: theme.text }, splitLine: { lineStyle: { color: theme.grid } } },
    };
    const mark = { silent: true, symbol: "none", lineStyle: { color: "#f59e0b", type: "dashed" }, label: { color: theme.text, formatter: "k = 3 (baseline)" }, data: [{ xAxis: "3" }] };
    const line = (name: string, values: (number | null)[], color: string, extra = {}) => ({ name, type: "line", smooth: true, symbolSize: 7, data: values, itemStyle: { color }, ...extra });

    if (view === "elbow") return { ...base, series: [line("Inertia", rows.map((r) => r.inertia), palette[0], { markLine: mark })] };
    if (view === "davies") return { ...base, series: [line("Davies-Bouldin (lower is better)", rows.map((r) => r.davies_bouldin), palette[2], { markLine: mark })] };
    if (view === "stability") {
      return {
        ...base,
        yAxis: { ...base.yAxis, min: 0, max: 1 },
        series: [
          line("Across 5 initialisations", rows.map((r) => r.init_ari), palette[1], { markLine: mark }),
          line("80% subsamples (k=3,4 only)", rows.map((r) => r.subsample_ari), palette[3], { symbolSize: 11 }),
        ],
      };
    }
    return {
      ...base,
      series: [
        line("Silhouette (median)", rows.map((r) => r.silhouette), palette[0], { markLine: mark }),
        line("Best seed", rows.map((r) => r.silhouette_max), palette[1], { lineStyle: { type: "dotted" }, symbolSize: 4 }),
        line("Worst seed", rows.map((r) => r.silhouette_min), palette[4], { lineStyle: { type: "dotted" }, symbolSize: 4 }),
      ],
    };
  }, [data.data, view, theme]);

  if (!data.data?.available) return null;

  const notes: Record<KView, string> = {
    elbow: "Inertia always falls with k; the apparent elbow depends on the range searched (hints: " + data.data.elbow_hints.map((h) => `k≈${h.chord_hint_k} for 1–${h.range_end}`).join(", ") + ").",
    silhouette: "Higher is better. Scores stay low everywhere, so the clusters overlap rather than forming clean islands.",
    davies: "Lower is better. It improves as k grows, which favours splitting small groups.",
    stability: "Adjusted Rand index between repeated fits; 1.0 means identical groupings. k=4 is the least reproducible across initialisations.",
  };

  return (
    <Card>
      <CardTitle
        hint={
          <div className="glass inline-flex gap-1 rounded-lg p-0.5 text-xs">
            {([["silhouette", "Silhouette"], ["elbow", "Elbow"], ["davies", "Davies-Bouldin"], ["stability", "Stability"]] as const).map(([key, label]) => (
              <button key={key} onClick={() => setView(key)} className={cx("rounded-md px-2.5 py-1", view === key ? "bg-accent/20 text-accent" : "text-muted hover:text-fg")}>{label}</button>
            ))}
          </div>
        }
      >
        Choosing the number of clusters
      </CardTitle>
      <Chart option={option} height={300} />
      <p className="mt-2 text-sm text-muted">{notes[view]}</p>
      <p className="mt-1 text-xs text-muted">
        K-Means on {data.data.training_rows.toLocaleString()} training bookings, {data.data.seeds} seeds per k. {data.data.limitations[0]}
      </p>
    </Card>
  );
}

function Comparison({ rows }: { rows: Record<string, number | string>[] }) {
  if (!rows.length) return null;
  return (
    <Card>
      <CardTitle>Historical baseline vs selected</CardTitle>
      <table className="w-full text-sm">
        <thead className="text-xs text-muted uppercase">
          <tr><th className="text-left font-medium">Configuration</th><th className="text-right font-medium">Silhouette</th><th className="text-right font-medium">Davies-Bouldin</th></tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={String(r.configuration)} className="border-t border-line/50">
              <td className="py-1.5">{String(r.configuration).replace("_", " ")}</td>
              <td className="text-right tabular-nums">{Number(r.silhouette_without_babies).toFixed(3)}</td>
              <td className="text-right tabular-nums">{Number(r.davies_bouldin_without_babies).toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-xs text-muted">Scored without Babies on the same 3,000-booking sample.</p>
    </Card>
  );
}

function Figures() {
  const figures = useApi<{ name: string; label: string }[]>("/clustering/figures");
  const [current, setCurrent] = useState(0);
  if (!figures.data?.length) return null;
  const figure = figures.data[Math.min(current, figures.data.length - 1)];

  return (
    <Card>
      <CardTitle
        hint={
          <div className="flex gap-1">
            {figures.data.map((f, i) => (
              <button key={f.name} onClick={() => setCurrent(i)} className={cx("rounded-lg px-3 py-1 text-xs", i === current ? "bg-accent/20 text-accent" : "text-muted hover:text-fg")}>
                {f.label}
              </button>
            ))}
          </div>
        }
      >
        Figures
      </CardTitle>
      <img src={`/api/clustering/figure/${figure.name}`} alt={figure.label} className="mx-auto max-h-[32rem] w-full rounded-xl bg-white object-contain" />
    </Card>
  );
}
