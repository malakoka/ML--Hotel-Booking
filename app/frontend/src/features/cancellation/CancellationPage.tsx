import { CalendarCheck, CalendarX2, Loader2, ShieldQuestion } from "lucide-react";
import { useMemo, useState } from "react";

import { useApi, usePost } from "../../core/api";
import { BookingForm, type Booking } from "../../shared/BookingForm";
import { Chart, useChartTheme } from "../../ui/chart";
import { ErrorNotice } from "../../ui/ErrorNotice";
import { Badge, Card, CardTitle, cx } from "../../ui/kit";

interface Prediction {
  canceled: boolean;
  label: string;
  probability: number;
  threshold: number;
}

interface ModelInfo {
  available: boolean;
  name: string;
  stage: string;
  criterion: string;
  threshold: number;
  cv_f1: number;
  validation: { f1: number; roc_auc: number };
  test: { accuracy: number; precision: number; recall: number; f1: number; roc_auc: number } | null;
  importance: { feature: string; importance: number }[];
}

const pct = (n: number) => `${(n * 100).toFixed(1)}%`;

export default function CancellationPage() {
  const [booking, setBooking] = useState<Booking>({});
  const predict = usePost<Prediction, { booking: Booking }>("/cancellation/predict");
  const info = useApi<ModelInfo>("/cancellation/model");

  return (
    <div className="grid gap-4 pb-6 xl:grid-cols-5">
      <div className="xl:col-span-3">
        <BookingForm schemaPath="/cancellation/schema" onChange={setBooking} />
      </div>

      <div className="space-y-4 xl:col-span-2">
        <Card>
          <CardTitle hint={predict.data && <Verdict prediction={predict.data} />}>Cancellation risk</CardTitle>
          <Gauge prediction={predict.data} threshold={info.data?.threshold ?? 0.5} />
          <button
            onClick={() => predict.mutate({ booking })}
            disabled={predict.isPending || !Object.keys(booking).length}
            className="mt-2 inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-accent to-accent-2 px-5 py-2.5 text-sm font-semibold text-slate-950 shadow-lg shadow-accent/25 transition hover:brightness-110 disabled:opacity-60"
          >
            {predict.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <ShieldQuestion className="h-4 w-4" />}
            Assess booking
          </button>
          <p className="mt-3 text-xs text-muted">
            An estimated probability from the frozen model, not a calibrated guarantee. A booking is flagged when the probability exceeds the decision threshold.
          </p>
        </Card>

        {predict.error && <ErrorNotice error={predict.error} title="Could not predict" />}
        {info.data?.available && <ModelCard info={info.data} />}
        {info.data?.available && <Importance info={info.data} />}
      </div>
    </div>
  );
}

function Verdict({ prediction }: { prediction: Prediction }) {
  return prediction.canceled ? (
    <Badge tone="bad"><CalendarX2 className="h-3.5 w-3.5" /> Likely to cancel</Badge>
  ) : (
    <Badge tone="ok"><CalendarCheck className="h-3.5 w-3.5" /> Likely to stay</Badge>
  );
}

function Gauge({ prediction, threshold }: { prediction?: Prediction; threshold: number }) {
  const theme = useChartTheme();
  const value = prediction ? prediction.probability * 100 : 0;

  const option = useMemo(
    () => ({
      series: [
        {
          type: "gauge",
          startAngle: 200,
          endAngle: -20,
          min: 0,
          max: 100,
          radius: "100%",
          axisLine: { lineStyle: { width: 18, color: [[threshold, "#10b981"], [1, "#f43f5e"]] } },
          progress: { show: false },
          pointer: { show: !!prediction, length: "62%", width: 5, itemStyle: { color: theme.text } },
          axisTick: { show: false },
          splitLine: { show: false },
          axisLabel: { color: theme.text, distance: 24, formatter: (v: number) => (v % 25 === 0 ? `${v}%` : "") },
          anchor: { show: !!prediction, size: 12, itemStyle: { color: theme.text } },
          detail: {
            valueAnimation: true,
            formatter: () => (prediction ? `${value.toFixed(1)}%` : "—"),
            color: theme.text,
            fontSize: 38,
            fontWeight: 600,
            offsetCenter: [0, "62%"],
          },
          data: [{ value }],
          animationDuration: 1200,
        },
      ],
    }),
    [value, threshold, prediction, theme],
  );

  return <Chart option={option} height={250} />;
}

function ModelCard({ info }: { info: ModelInfo }) {
  return (
    <Card>
      <CardTitle hint={<Badge>{info.stage}</Badge>}>Selected model</CardTitle>
      <p className="text-sm font-medium">{info.name} · threshold {info.threshold}</p>
      <p className="mt-1 text-xs text-muted">{info.criterion}</p>
      <dl className="mt-4 grid grid-cols-3 gap-3 text-center">
        <Metric label="CV F1" value={pct(info.cv_f1)} />
        <Metric label="Val F1" value={pct(info.validation.f1)} />
        <Metric label="Val ROC-AUC" value={pct(info.validation.roc_auc)} />
        {info.test && (
          <>
            <Metric label="Test F1" value={pct(info.test.f1)} />
            <Metric label="Test precision" value={pct(info.test.precision)} />
            <Metric label="Test recall" value={pct(info.test.recall)} />
          </>
        )}
      </dl>
    </Card>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className={cx("rounded-xl border border-line/60 px-2 py-2.5")}>
      <dt className="text-[10px] tracking-wider text-muted uppercase">{label}</dt>
      <dd className="mt-0.5 text-lg font-semibold tabular-nums">{value}</dd>
    </div>
  );
}

function Importance({ info }: { info: ModelInfo }) {
  const theme = useChartTheme();
  const rows = useMemo(() => [...info.importance].reverse(), [info]);
  const option = useMemo(
    () => ({
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, ...theme.tooltip },
      grid: { left: 8, right: 16, top: 4, bottom: 4, containLabel: true },
      xAxis: { type: "value", axisLabel: { color: theme.text }, splitLine: { lineStyle: { color: theme.grid } } },
      yAxis: { type: "category", data: rows.map((r) => r.feature), axisLabel: { color: theme.text }, axisLine: { show: false } },
      series: [{ type: "bar", data: rows.map((r) => r.importance), itemStyle: { color: "#f43f5e", borderRadius: 4 } }],
    }),
    [rows, theme],
  );

  return (
    <Card>
      <CardTitle>What the model relies on</CardTitle>
      <p className="mb-2 text-xs text-muted">Permutation importance on validation data (drop in F1 when a feature is shuffled).</p>
      <Chart option={option} height={230} />
    </Card>
  );
}
