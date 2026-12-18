import { BadgeCheck } from "lucide-react";
import { useMemo, useState } from "react";

import { useApi } from "../../core/api";
import { Chart, palette, useChartTheme } from "../../ui/chart";
import { AnimatedNumber, Card, CardTitle, Skeleton, Stat, cx } from "../../ui/kit";

interface Summary {
  available: boolean;
  reason?: string;
  train_rows: number;
  validation_rows: number;
  cv: string;
  pca: { encoded_features: number; components: number; explained_variance: number };
  spectrum: { component: number; variance: number; cumulative: number }[];
  runs: { model: string; features: string; inputs: number; cv_f1: number; cv_f1_std: number; cv_roc_auc: number; val_f1: number; val_roc_auc: number }[];
  checks: string[];
  figures: { name: string; label: string }[];
}

const NAMES: Record<string, string> = { logistic_regression: "Logistic Regression", gaussian_nb: "Gaussian Naive Bayes" };
const FEATURES = ["original", "pca", "lda"];

export default function DimensionalityPage() {
  const summary = useApi<Summary>("/dimensionality/summary");
  if (summary.isLoading) return <Skeleton className="h-96" />;
  if (!summary.data?.available) {
    return <Card><CardTitle>Not available</CardTitle><p className="text-sm text-muted">{summary.data?.reason ?? summary.error?.message}</p></Card>;
  }
  const s = summary.data;

  return (
    <div className="space-y-4 pb-6">
      <div className="grid gap-4 md:grid-cols-3">
        <Stat label="Encoded features" icon="Binary" sub="After one-hot encoding"><AnimatedNumber value={s.pca.encoded_features} /></Stat>
        <Stat label="PCA components kept" icon="Layers" delay={0.05} sub="Chosen to reach the variance target"><AnimatedNumber value={s.pca.components} /></Stat>
        <Stat label="Variance explained" icon="Percent" delay={0.1} sub={`${s.train_rows.toLocaleString()} training rows`}><AnimatedNumber value={s.pca.explained_variance * 100} format={(n) => `${n.toFixed(1)}%`} /></Stat>
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <Spectrum summary={s} />
        <RunsChart summary={s} />
      </div>

      <RunsTable summary={s} />

      <div className="grid gap-4 xl:grid-cols-3">
        <Figures summary={s} />
        <Card>
          <CardTitle>Integrity checks</CardTitle>
          <ul className="space-y-2 text-sm">
            {s.checks.map((c) => <li key={c} className="flex items-start gap-2"><BadgeCheck className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" /><span className="text-muted">{c}</span></li>)}
          </ul>
        </Card>
      </div>
    </div>
  );
}

function Spectrum({ summary }: { summary: Summary }) {
  const theme = useChartTheme();
  const kept = summary.pca.components;
  const option = useMemo(
    () => ({
      color: [palette[0], palette[1]],
      tooltip: { trigger: "axis", ...theme.tooltip, valueFormatter: (v: number) => `${(v * 100).toFixed(1)}%` },
      legend: { top: 0, textStyle: { color: theme.text } },
      grid: { left: 8, right: 8, top: 36, bottom: 28, containLabel: true },
      xAxis: { type: "category", data: summary.spectrum.map((p) => String(p.component)), name: "Component", nameLocation: "middle", nameGap: 26, nameTextStyle: { color: theme.text }, axisLabel: { color: theme.text, hideOverlap: true } },
      yAxis: { type: "value", max: 1, axisLabel: { color: theme.text, formatter: (v: number) => `${v * 100}%` }, splitLine: { lineStyle: { color: theme.grid } } },
      series: [
        { name: "Per component", type: "bar", data: summary.spectrum.map((p) => p.variance), itemStyle: { opacity: 0.7, borderRadius: [3, 3, 0, 0] } },
        {
          name: "Cumulative",
          type: "line",
          smooth: true,
          showSymbol: false,
          data: summary.spectrum.map((p) => p.cumulative),
          markLine: { silent: true, symbol: "none", lineStyle: { color: "#f59e0b", type: "dashed" }, label: { color: theme.text, formatter: `${kept} kept` }, data: [{ xAxis: String(kept) }] },
        },
      ],
    }),
    [summary, kept, theme],
  );

  return <Card><CardTitle>Explained variance</CardTitle><Chart option={option} height={320} /></Card>;
}

function RunsChart({ summary }: { summary: Summary }) {
  const theme = useChartTheme();
  const models = [...new Set(summary.runs.map((r) => r.model))];
  const option = useMemo(
    () => ({
      color: palette,
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, ...theme.tooltip, valueFormatter: (v: number) => `${(v * 100).toFixed(1)}%` },
      legend: { top: 0, textStyle: { color: theme.text } },
      grid: { left: 8, right: 8, top: 36, bottom: 8, containLabel: true },
      xAxis: { type: "category", data: models.map((m) => NAMES[m] ?? m), axisLabel: { color: theme.text } },
      yAxis: { type: "value", axisLabel: { color: theme.text, formatter: (v: number) => `${Math.round(v * 100)}%` }, splitLine: { lineStyle: { color: theme.grid } } },
      series: FEATURES.map((f) => ({
        name: f === "original" ? "Original" : f.toUpperCase(),
        type: "bar",
        itemStyle: { borderRadius: [5, 5, 0, 0] },
        data: models.map((m) => summary.runs.find((r) => r.model === m && r.features === f)?.cv_f1 ?? null),
      })),
    }),
    [summary, models, theme],
  );

  return <Card><CardTitle>CV F1: original vs PCA vs LDA</CardTitle><Chart option={option} height={320} /></Card>;
}

function RunsTable({ summary }: { summary: Summary }) {
  return (
    <Card>
      <CardTitle>Comparison</CardTitle>
      <div className="scroll-thin overflow-x-auto">
        <table className="w-full min-w-[36rem] text-left text-sm">
          <thead className="text-xs text-muted uppercase">
            <tr><th className="py-2 pr-4">Model</th><th className="pr-4">Features</th><th className="pr-4 text-right">Inputs</th><th className="pr-4 text-right">CV F1</th><th className="pr-4 text-right">CV ROC-AUC</th><th className="pr-4 text-right">Val F1</th><th className="text-right">Val ROC-AUC</th></tr>
          </thead>
          <tbody>
            {summary.runs.map((r) => (
              <tr key={`${r.model}-${r.features}`} className="border-t border-line/50">
                <td className="py-2.5 pr-4 font-medium">{NAMES[r.model] ?? r.model}</td>
                <td className="pr-4">{r.features === "original" ? "Original" : r.features.toUpperCase()}</td>
                <td className="pr-4 text-right tabular-nums text-muted">{r.inputs}</td>
                <td className="pr-4 text-right tabular-nums">{(r.cv_f1 * 100).toFixed(1)}% <span className="text-xs text-muted">±{(r.cv_f1_std * 100).toFixed(1)}</span></td>
                <td className="pr-4 text-right tabular-nums text-muted">{(r.cv_roc_auc * 100).toFixed(1)}%</td>
                <td className="pr-4 text-right tabular-nums text-muted">{(r.val_f1 * 100).toFixed(1)}%</td>
                <td className="text-right tabular-nums text-muted">{(r.val_roc_auc * 100).toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

function Figures({ summary }: { summary: Summary }) {
  const [current, setCurrent] = useState(0);
  if (!summary.figures.length) return null;
  const figure = summary.figures[Math.min(current, summary.figures.length - 1)];

  return (
    <Card className="xl:col-span-2">
      <CardTitle
        hint={
          <div className="flex gap-1">
            {summary.figures.map((f, i) => (
              <button key={f.name} onClick={() => setCurrent(i)} className={cx("rounded-lg px-3 py-1 text-xs", i === current ? "bg-accent/20 text-accent" : "text-muted hover:text-fg")}>{f.label}</button>
            ))}
          </div>
        }
      >
        Figures
      </CardTitle>
      <img src={`/api/dimensionality/figure/${figure.name}`} alt={figure.label} className="mx-auto max-h-[30rem] w-full rounded-xl bg-white object-contain" />
    </Card>
  );
}
