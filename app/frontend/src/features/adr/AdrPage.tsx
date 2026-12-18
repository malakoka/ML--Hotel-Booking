import { Loader2, Wand2 } from "lucide-react";
import { useMemo, useState } from "react";

import { useApi, usePost } from "../../core/api";
import { BookingForm, type Booking } from "../../shared/BookingForm";
import { Chart, useChartTheme } from "../../ui/chart";
import { ErrorNotice } from "../../ui/ErrorNotice";
import { AnimatedNumber, Badge, Card, CardTitle } from "../../ui/kit";

interface Prediction {
  model: string;
  adr: number;
  raw: number;
  clipped: boolean;
  base_value: number | null;
  contributions: { feature: string; impact: number }[];
}

interface Catalog {
  default: string;
  models: { id: string; label: string; deployed: boolean; available: boolean; cv_rmse: number; validation_rmse: number }[];
}

type Scores = { MAE: number; RMSE: number; R2: number };
interface ModelInfo {
  id: string;
  name: string;
  stage: string;
  deployed: boolean;
  changes: Record<string, unknown>;
  cv: Scores;
  validation: Scores;
  test: Scores | null;
  criterion: string;
}

const shortName = (key: string) => key.split("__").pop() ?? key;

export default function AdrPage() {
  const [booking, setBooking] = useState<Booking>({});
  const [chosen, setChosen] = useState<string | null>(null);
  const catalog = useApi<Catalog>("/adr/models");
  const modelId = chosen ?? catalog.data?.default;
  const info = useApi<ModelInfo>(`/adr/model?id=${modelId}`, { enabled: !!modelId });
  const predict = usePost<Prediction, { booking: Booking; model?: string }>("/adr/predict");

  return (
    <div className="grid gap-4 pb-6 xl:grid-cols-5">
      <div className="xl:col-span-3">
        <BookingForm schemaPath="/adr/schema" onChange={setBooking} />
      </div>

      <div className="space-y-4 xl:col-span-2">
        {catalog.error && <ErrorNotice error={catalog.error} />}

        <Card className="relative overflow-hidden">
          <div className="absolute -top-16 -right-16 h-48 w-48 rounded-full bg-accent/25 blur-3xl" />
          <CardTitle>Estimated ADR</CardTitle>
          <div className="relative text-6xl font-semibold tracking-tight">
            {predict.data ? <span className="text-gradient"><AnimatedNumber key={predict.data.adr} value={predict.data.adr} format={(n) => n.toFixed(2)} /></span> : <span className="text-muted/40">—</span>}
          </div>
          {predict.data?.clipped && (
            <p className="relative mt-2 text-xs text-amber-400">The model output {predict.data.raw.toFixed(2)}; a rate cannot be negative, so 0 is shown.</p>
          )}
          {predict.data && info.data && (
            <p className="relative mt-2 text-sm text-muted">Typical error about ±{info.data.cv.MAE.toFixed(1)} (cross-validated MAE).</p>
          )}

          {catalog.data && (
            <label className="relative mt-4 block text-xs text-muted">
              Model
              <select
                value={modelId}
                onChange={(e) => setChosen(e.target.value)}
                className="mt-1.5 w-full rounded-lg border border-line bg-white/5 px-3 py-2 text-sm text-fg outline-none focus:border-accent"
              >
                {catalog.data.models.map((m) => (
                  <option key={m.id} value={m.id} disabled={!m.available} className="bg-slate-900">{m.label}{m.deployed ? " · deployed" : ""}{m.available ? "" : " · not restored"}</option>
                ))}
              </select>
            </label>
          )}

          <button
            onClick={() => predict.mutate({ booking, model: modelId })}
            disabled={predict.isPending || !Object.keys(booking).length || !modelId}
            className="relative mt-4 inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-accent to-accent-2 px-5 py-2.5 text-sm font-semibold text-slate-950 shadow-lg shadow-accent/25 transition hover:brightness-110 disabled:opacity-60"
          >
            {predict.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Wand2 className="h-4 w-4" />}
            Predict ADR
          </button>
        </Card>

        {predict.error && <ErrorNotice error={predict.error} title="Could not predict" />}
        {predict.data && <Drivers prediction={predict.data} />}
        {info.data && <ModelCard info={info.data} />}
      </div>
    </div>
  );
}

function Drivers({ prediction }: { prediction: Prediction }) {
  const theme = useChartTheme();
  const rows = useMemo(() => [...prediction.contributions].reverse(), [prediction]);
  const option = useMemo(
    () => ({
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, ...theme.tooltip, valueFormatter: (v: number) => `${v > 0 ? "+" : ""}${v.toFixed(2)}` },
      grid: { left: 8, right: 24, top: 8, bottom: 8, containLabel: true },
      xAxis: { type: "value", axisLabel: { color: theme.text }, splitLine: { lineStyle: { color: theme.grid } } },
      yAxis: { type: "category", data: rows.map((r) => r.feature), axisLabel: { color: theme.text }, axisLine: { show: false } },
      series: [{ type: "bar", data: rows.map((r) => ({ value: r.impact, itemStyle: { color: r.impact >= 0 ? "#22d3ee" : "#f43f5e", borderRadius: 4 } })) }],
    }),
    [rows, theme],
  );

  if (!rows.length) {
    return (
      <Card>
        <CardTitle>What moved the estimate</CardTitle>
        <p className="text-sm text-muted">Per-feature explanations are available for the CatBoost models. Pick one in the model list to see them.</p>
      </Card>
    );
  }

  return (
    <Card>
      <CardTitle>What moved the estimate</CardTitle>
      <p className="mb-2 text-xs text-muted">Contribution to ADR versus the average booking ({prediction.base_value?.toFixed(1)}).</p>
      <Chart option={option} height={260} />
    </Card>
  );
}

function ModelCard({ info }: { info: ModelInfo }) {
  const rows: [string, Scores | null][] = [["Cross-validation", info.cv], ["Validation", info.validation], ["Test (reused holdout)", info.test]];
  const changes = Object.entries(info.changes);

  return (
    <Card>
      <CardTitle hint={info.deployed ? <Badge tone="ok">deployed</Badge> : <Badge>{info.stage}</Badge>}>Model</CardTitle>
      <p className="text-sm font-medium">{info.name} · {info.stage}</p>
      {changes.length > 0 && (
        <div className="mt-2 flex flex-wrap gap-1.5">
          {changes.map(([k, v]) => <span key={k} className="rounded-md bg-white/5 px-2 py-0.5 font-mono text-[11px] text-muted">{shortName(k)}={String(v)}</span>)}
        </div>
      )}
      <table className="mt-3 w-full text-sm">
        <thead className="text-xs text-muted uppercase"><tr><th className="text-left font-medium">Scores</th><th className="text-right font-medium">MAE</th><th className="text-right font-medium">RMSE</th><th className="text-right font-medium">R²</th></tr></thead>
        <tbody>
          {rows.map(([label, s]) => s && (
            <tr key={label} className="border-t border-line/50">
              <td className="py-1.5 text-muted">{label}</td>
              <td className="text-right tabular-nums">{s.MAE.toFixed(2)}</td>
              <td className="text-right tabular-nums">{s.RMSE.toFixed(2)}</td>
              <td className="text-right tabular-nums">{s.R2.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-3 text-xs text-muted">Deployment rule: {info.criterion}. RMSE is dominated by a few very large errors, so read it next to MAE.</p>
    </Card>
  );
}
