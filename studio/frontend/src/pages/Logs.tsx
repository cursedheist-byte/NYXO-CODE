import { useState } from "react";
import { api, query } from "../lib/api";
import { useAsyncAction, usePolling } from "../lib/usePolling";
import { dateTime, percent, relative, statusTone, titleCase } from "../lib/format";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  JsonBlock,
  Modal,
  Notice,
  ProgressBar,
  Tabs,
} from "../components/ui";

type LogRow = {
  id: number;
  created_at: string;
  level: string;
  source: string;
  message: string;
  details: Record<string, unknown> | null;
  repository_id: string | null;
  job_id: string | null;
  run_id: string | null;
};

type JobRow = {
  id: string;
  kind: string;
  status: string;
  progress: number;
  message: string | null;
  params: Record<string, unknown> | null;
  result: Record<string, unknown> | null;
  error: string | null;
  cancel_requested: boolean;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
};

const PAGE_SIZE = 100;

export default function Logs() {
  const [tab, setTab] = useState<"logs" | "jobs">("logs");

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Tabs
          tabs={[
            { id: "logs", label: "Event logs" },
            { id: "jobs", label: "Background jobs" },
          ]}
          active={tab}
          onChange={setTab}
        />
        <p className="text-[11px] text-mute">
          Logs never contain environment variables, credentials, or repository file contents.
        </p>
      </div>
      {tab === "logs" ? <LogsTab /> : <JobsTab />}
    </div>
  );
}

function LogsTab() {
  const [level, setLevel] = useState("");
  const [source, setSource] = useState("");
  const [search, setSearch] = useState("");
  const [applied, setApplied] = useState({ level: "", source: "", search: "" });
  const [offset, setOffset] = useState(0);

  const logs = usePolling<{ total: number; limit: number; offset: number; items: LogRow[] }>(
    () =>
      api.get(
        `/api/logs${query({
          level: applied.level || null,
          source: applied.source || null,
          search: applied.search || null,
          limit: PAGE_SIZE,
          offset,
        })}`,
      ),
    8000,
    [applied.level, applied.source, applied.search, offset],
  );

  const apply = () => {
    setOffset(0);
    setApplied({ level, source: source.trim(), search: search.trim() });
  };

  const reset = () => {
    setLevel("");
    setSource("");
    setSearch("");
    setOffset(0);
    setApplied({ level: "", source: "", search: "" });
  };

  const total = logs.data?.total ?? 0;
  const page = Math.floor(offset / PAGE_SIZE) + 1;
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <Card
      title="Event log"
      subtitle="Structured events from ingestion, processing, datasets, training, checkpoints, and evaluation."
      actions={
        <button className="btn-ghost" onClick={() => logs.reload()}>
          Refresh
        </button>
      }
      padded={false}
    >
      <div className="border-b border-edge/60 px-5 py-3">
        <div className="grid gap-2 sm:grid-cols-[140px_1fr_1fr_auto_auto]">
          <select className="input" value={level} onChange={(event) => setLevel(event.target.value)}>
            <option value="">All levels</option>
            <option value="debug">Debug</option>
            <option value="info">Info</option>
            <option value="warning">Warning</option>
            <option value="error">Error</option>
          </select>
          <input
            className="input"
            placeholder="Source (e.g. training)"
            value={source}
            onChange={(event) => setSource(event.target.value)}
            onKeyDown={(event) => event.key === "Enter" && apply()}
          />
          <input
            className="input"
            placeholder="Search message"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            onKeyDown={(event) => event.key === "Enter" && apply()}
          />
          <button className="btn-primary" onClick={apply}>
            Apply
          </button>
          <button className="btn-ghost" onClick={reset}>
            Reset
          </button>
        </div>
      </div>

      <div className="p-5">
        <ErrorNote message={logs.error} />
        {!logs.data ? (
          <p className="text-xs text-mute">Loading logs…</p>
        ) : logs.data.items.length === 0 ? (
          <EmptyState title="No log entries match" hint="Adjust the filters or import a repository to generate events." />
        ) : (
          <div className="space-y-1.5">
            {logs.data.items.map((row) => (
              <div
                key={row.id}
                className={`rounded-lg border px-3 py-2 ${
                  row.level === "error"
                    ? "border-rose-500/25 bg-rose-500/5"
                    : row.level === "warning"
                      ? "border-amber-400/20 bg-amber-400/5"
                      : "border-edge/50 bg-ink/30"
                }`}
              >
                <div className="flex flex-wrap items-center gap-2 text-[11px]">
                  <Badge tone={row.level === "error" ? "bad" : row.level === "warning" ? "warn" : "neutral"}>
                    {row.level}
                  </Badge>
                  <span className="mono text-slate-300">{row.source}</span>
                  <span className="text-slate-200">{row.message}</span>
                  <span className="ml-auto text-[10px] text-mute" title={dateTime(row.created_at)}>
                    {relative(row.created_at)}
                  </span>
                </div>
                {(row.job_id || row.run_id || row.repository_id) && (
                  <div className="mt-1 flex flex-wrap gap-3 text-[10px] text-mute">
                    {row.repository_id && <span className="mono">repo {row.repository_id}</span>}
                    {row.job_id && <span className="mono">job {row.job_id}</span>}
                    {row.run_id && <span className="mono">run {row.run_id}</span>}
                  </div>
                )}
                {row.details && Object.keys(row.details).length > 0 && (
                  <details className="mt-1">
                    <summary className="cursor-pointer text-[10px] text-mute">details</summary>
                    <div className="mt-1">
                      <JsonBlock value={row.details} maxHeight={160} />
                    </div>
                  </details>
                )}
              </div>
            ))}
          </div>
        )}

        <div className="mt-4 flex items-center justify-between text-[11px] text-mute">
          <span>
            {total.toLocaleString()} entries · page {page} of {pages}
          </span>
          <div className="flex gap-2">
            <button
              className="btn-ghost"
              disabled={offset === 0}
              onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
            >
              Previous
            </button>
            <button
              className="btn-ghost"
              disabled={offset + PAGE_SIZE >= total}
              onClick={() => setOffset(offset + PAGE_SIZE)}
            >
              Next
            </button>
          </div>
        </div>
      </div>
    </Card>
  );
}

function JobsTab() {
  const [status, setStatus] = useState("");
  const jobs = usePolling<{ items: JobRow[] }>(
    () => api.get(`/api/jobs${query({ status: status || null, limit: 200 })}`),
    4000,
    [status],
  );
  const [selected, setSelected] = useState<JobRow | null>(null);
  const action = useAsyncAction();

  const cancel = async (job: JobRow) => {
    const result = await action.run(
      () => api.post(`/api/jobs/${job.id}/cancel`),
      "Cancellation requested; the job stops cooperatively.",
    );
    if (result) {
      setSelected(null);
      jobs.reload();
    }
  };

  const active = (jobs.data?.items ?? []).filter((job) => ["queued", "running", "pending"].includes(job.status));

  return (
    <div className="space-y-4">
      {action.message && <Notice tone="ok">{action.message}</Notice>}
      <ErrorNote message={action.error} />

      <Card
        title="Background jobs"
        subtitle={`${active.length} active · repository, dataset, training, evaluation, and tokenizer jobs share one cooperative runner.`}
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <select className="input !w-auto" value={status} onChange={(event) => setStatus(event.target.value)}>
              <option value="">All statuses</option>
              <option value="pending">Pending</option>
              <option value="running">Running</option>
              <option value="completed">Completed</option>
              <option value="failed">Failed</option>
              <option value="cancelled">Cancelled</option>
            </select>
            <button className="btn-ghost" onClick={() => jobs.reload()}>
              Refresh
            </button>
          </div>
        }
        padded={false}
      >
        <div className="p-5">
          <ErrorNote message={jobs.error} />
          {!jobs.data ? (
            <p className="text-xs text-mute">Loading jobs…</p>
          ) : jobs.data.items.length === 0 ? (
            <EmptyState title="No jobs" hint="Jobs are created when you import a repository, build a dataset, train, evaluate, or measure a tokenizer." />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead>
                  <tr className="border-b border-edge/60">
                    <th className="th">Job</th>
                    <th className="th">Status</th>
                    <th className="th">Progress</th>
                    <th className="th">Message</th>
                    <th className="th">Created</th>
                  </tr>
                </thead>
                <tbody>
                  {jobs.data.items.map((job) => (
                    <tr
                      key={job.id}
                      className="cursor-pointer border-b border-edge/30 transition last:border-0 hover:bg-white/[0.02]"
                      onClick={() => setSelected(job)}
                    >
                      <td className="td">
                        <p className="text-xs text-slate-200">{titleCase(job.kind)}</p>
                        <p className="mono text-[10px] text-mute">{job.id}</p>
                      </td>
                      <td className="td">
                        <Badge tone={statusTone(job.status)}>{titleCase(job.status)}</Badge>
                        {job.cancel_requested && <span className="ml-1 text-[10px] text-amber-300">cancelling</span>}
                      </td>
                      <td className="td">
                        <div className="flex min-w-[110px] items-center gap-2">
                          <ProgressBar value={job.progress} tone={statusTone(job.status)} />
                          <span className="mono w-10 text-right text-[10px] text-mute">{percent(job.progress, 0)}</span>
                        </div>
                      </td>
                      <td className="td max-w-[320px] truncate text-xs text-mute" title={job.message ?? ""}>
                        {job.message ?? "—"}
                      </td>
                      <td className="td text-xs text-mute">{relative(job.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </Card>

      {selected && (
        <Modal open onClose={() => setSelected(null)} title={`Job ${titleCase(selected.kind)}`} subtitle={<span className="mono">{selected.id}</span>}>
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone={statusTone(selected.status)}>{titleCase(selected.status)}</Badge>
              <span className="text-[11px] text-mute">progress {percent(selected.progress, 0)}</span>
              {selected.started_at && <span className="text-[11px] text-mute">started {relative(selected.started_at)}</span>}
              {selected.finished_at && <span className="text-[11px] text-mute">finished {relative(selected.finished_at)}</span>}
            </div>
            <ProgressBar value={selected.progress} tone={statusTone(selected.status)} />
            {selected.message && <p className="text-xs text-slate-300">{selected.message}</p>}
            {selected.error && <Notice tone="bad" title="Error">{selected.error}</Notice>}
            <div>
              <p className="mb-1 text-xs font-semibold text-slate-200">Parameters</p>
              <JsonBlock value={selected.params ?? {}} maxHeight={180} />
            </div>
            {selected.result && (
              <div>
                <p className="mb-1 text-xs font-semibold text-slate-200">Result</p>
                <JsonBlock value={selected.result} maxHeight={180} />
              </div>
            )}
            {["queued", "running", "pending"].includes(selected.status) && (
              <div className="rounded-xl border border-amber-400/25 bg-amber-400/5 p-3">
                <p className="mb-2 text-xs font-semibold text-amber-200">Cancel job</p>
                <button className="btn-danger" onClick={() => cancel(selected)} disabled={action.busy}>
                  Request cancellation
                </button>
                <p className="mt-1 text-[10px] text-amber-200/80">
                  Cancellation is cooperative: jobs stop at their next checkpoint, keeping completed
                  outputs intact. Nothing is deleted automatically.
                </p>
              </div>
            )}
            <details>
              <summary className="cursor-pointer text-xs font-semibold text-slate-200">Timestamps</summary>
              <div className="mt-1 text-[11px] text-mute">
                created {dateTime(selected.created_at)} · started {dateTime(selected.started_at)} · finished{" "}
                {dateTime(selected.finished_at)}
              </div>
            </details>
          </div>
        </Modal>
      )}
    </div>
  );
}
