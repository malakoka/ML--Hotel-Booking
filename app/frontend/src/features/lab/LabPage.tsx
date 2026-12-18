import { useQueryClient } from "@tanstack/react-query";
import { CircleCheck, CircleX, Loader2, Play } from "lucide-react";
import { useEffect, useRef } from "react";

import { useApi, usePost } from "../../core/api";
import type { Artifact } from "../../core/types";
import { ArtifactList } from "../../shared/ArtifactList";
import { ErrorNotice } from "../../ui/ErrorNotice";
import { Badge, Card, CardTitle, Skeleton } from "../../ui/kit";

interface Job {
  id: string;
  label: string;
  task: string;
  description: string;
  command: string;
  status: "idle" | "running" | "succeeded" | "failed";
  started: string | null;
  finished: string | null;
  exit_code: number | null;
  log: string[];
}

export default function LabPage() {
  const client = useQueryClient();
  const jobs = useApi<Job[]>("/lab/jobs");
  const running = jobs.data?.some((j) => j.status === "running") ?? false;
  const artifacts = useApi<Artifact[]>("/lab/artifacts");

  // Poll only while something runs, then refresh artifact health once it stops.
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => client.invalidateQueries({ queryKey: ["/lab/jobs"] }), 1000);
    return () => {
      clearInterval(timer);
      client.invalidateQueries({ queryKey: ["/lab/artifacts"] });
      client.invalidateQueries({ queryKey: ["/health"] });
    };
  }, [running, client]);

  return (
    <div className="grid gap-4 pb-6 xl:grid-cols-5">
      <div className="space-y-4 xl:col-span-3">
        {jobs.isLoading && <Skeleton className="h-64" />}
        {jobs.error && <ErrorNotice error={jobs.error} />}
        {jobs.data?.map((job) => <JobCard key={job.id} job={job} />)}
      </div>
      <Card className="xl:col-span-2 xl:self-start">
        <CardTitle>Local artifacts</CardTitle>
        {artifacts.data ? <ArtifactList artifacts={artifacts.data} /> : <Skeleton className="h-64" />}
        <p className="mt-4 text-xs text-muted">
          Trained files stay on this machine and are excluded from the submission ZIP. The app loads whatever is ready here.
        </p>
      </Card>
    </div>
  );
}

function JobCard({ job }: { job: Job }) {
  const client = useQueryClient();
  const run = usePost<Job>(`/lab/jobs/${job.id}/run`);
  const logRef = useRef<HTMLPreElement>(null);

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight });
  }, [job.log.length]);

  const start = () => run.mutate(undefined, { onSuccess: () => client.invalidateQueries({ queryKey: ["/lab/jobs"] }) });

  return (
    <Card>
      <CardTitle hint={<StatusBadge status={job.status} />}>{job.label}</CardTitle>
      <p className="text-sm text-muted">{job.description}</p>
      <p className="mt-2 font-mono text-xs text-muted">$ {job.command}</p>
      <button
        onClick={start}
        disabled={job.status === "running" || run.isPending}
        className="mt-4 inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-accent to-accent-2 px-4 py-2 text-sm font-semibold text-slate-950 shadow-lg shadow-accent/25 transition hover:brightness-110 disabled:opacity-60"
      >
        {job.status === "running" ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
        {job.status === "running" ? "Running…" : "Run"}
      </button>
      {run.error && <p className="mt-3 text-sm text-rose-400">{run.error.message}</p>}
      {job.log.length > 0 && (
        <pre ref={logRef} className="scroll-thin mt-4 max-h-56 overflow-auto rounded-xl bg-black/40 p-3 font-mono text-xs leading-relaxed text-emerald-200/90">
          {job.log.join("\n")}
        </pre>
      )}
    </Card>
  );
}

function StatusBadge({ status }: { status: Job["status"] }) {
  if (status === "running") return <Badge tone="warn"><Loader2 className="h-3 w-3 animate-spin" /> Running</Badge>;
  if (status === "succeeded") return <Badge tone="ok"><CircleCheck className="h-3 w-3" /> Succeeded</Badge>;
  if (status === "failed") return <Badge tone="bad"><CircleX className="h-3 w-3" /> Failed</Badge>;
  return <Badge>Idle</Badge>;
}
