import { useEffect, useMemo, useState } from "react";
import { api, query } from "../lib/api";
import { useAsyncAction, usePolling } from "../lib/usePolling";
import {
  compact,
  dateTime,
  relative,
  statusTone,
  titleCase,
} from "../lib/format";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  Field,
  JsonBlock,
  KeyValue,
  Modal,
  Notice,
  ProgressBar,
  Tabs,
} from "../components/ui";

type RepoLicense = {
  name: string | null;
  spdx: string | null;
  status: string;
  source: string | null;
  path: string | null;
  sha256: string | null;
  auto: boolean;
  note: string | null;
  reviewed_at: string | null;
};

type RepoJob = {
  id: string;
  kind: string;
  status: string;
  stage: string | null;
  progress: number;
  message: string | null;
  error: string | null;
  attempt?: number;
  created_at: string;
  started_at?: string | null;
  last_activity_at?: string | null;
  finished_at?: string | null;
};

type Repository = {
  id: string;
  url: string;
  name: string;
  source_kind: string;
  status: string;
  stage: string | null;
  notes: string | null;
  error: string | null;
  last_activity_at: string | null;
  import_job_id: string | null;
  job: RepoJob | null;
  excluded: boolean;
  default_branch: string | null;
  commit_hash: string | null;
  commit_date: string | null;
  size_bytes: number;
  languages: Record<string, number>;
  files_total: number;
  files_accepted: number;
  files_rejected: number;
  samples: number;
  near_duplicates: number;
  token_estimate: number;
  license: RepoLicense;
  created_at: string;
  updated_at: string;
  processed_at: string | null;
};

type RepoDetail = Repository & {
  decisions: Record<string, number>;
  rejection_reasons: Record<string, number>;
  jobs: RepoJob[];
};

type JobStats = {
  limits: {
    import_workers: number;
    clone_workers: number;
    inspection_workers: number;
    processing_workers: number;
    clone_timeout_seconds: number;
    processing_timeout_seconds: number;
  };
  by_status: Record<string, number>;
  queue_length: number;
  active_workers: number;
  gates: Record<string, { active: number; capacity: number }>;
  running: Array<{ id: string; stage: string | null; progress: number; repository_id: string | null }>;
  queued: Array<{ id: string; repository_id: string | null; created_at: string }>;
};

const ACTIVE_JOB_STATES = new Set(["queued", "running"]);
const ACTIVE_REPOSITORY_STATES = new Set(["cloning", "inspecting", "processing"]);

function stageLabel(stage: string | null | undefined): string {
  if (!stage) return "Queued";
  return stage
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

type RepoFile = {
  path: string;
  language: string;
  content_type: string;
  category: string;
  decision: string;
  reason: string | null;
  size_bytes: number;
  line_count: number;
  chunk_count: number;
  token_estimate: number;
  sha256: string;
};

type ImportResult = {
  requested: number;
  queued: number;
  results: Array<{ url: string; ok: boolean; error?: string }>;
};

const STATUS_FILTERS = [
  "",
  "pending",
  "cloning",
  "inspecting",
  "processing",
  "licence_review",
  "completed",
  "rejected",
  "failed",
];

export default function Repositories() {
  const [status, setStatus] = useState("");
  const [search, setSearch] = useState("");
  const [selected, setSelected] = useState<string | null>(null);
  const [urls, setUrls] = useState("");
  const [importResult, setImportResult] = useState<ImportResult | null>(null);
  const importAction = useAsyncAction();

  const list = usePolling<{ total: number; items: Repository[] }>(
    () => api.get(`/api/repositories${query({ status, search, limit: 200 })}`),
    5000,
    [status, search],
  );

  const stats = usePolling<JobStats>(() => api.get("/api/jobs/stats"), 4000);

  const importRepositories = async () => {
    const payload = { pasted: urls };
    const result = await importAction.run(
      () => api.post<ImportResult>("/api/repositories/import", payload),
      "Import queued.",
    );
    if (result) {
      setImportResult(result);
      if (result.queued > 0) setUrls("");
      list.reload();
    }
  };

  return (
    <div className="space-y-5">
      <Card
        title="Import repositories"
        subtitle="Public http(s) Git URLs or local fixtures inside the configured import root. Imported code is treated as untrusted data and is never executed."
      >
        <div className="grid gap-4 lg:grid-cols-[2fr_1fr]">
          <div className="space-y-3">
            <Field
              label="Repository URLs"
              hint="One per line. Up to 50 per request. Duplicate URLs are skipped."
            >
              <textarea
                className="input min-h-24 font-mono text-xs"
                placeholder={"https://github.com/owner/project\nhttps://github.com/owner/another"}
                value={urls}
                onChange={(event) => setUrls(event.target.value)}
              />
            </Field>
            <div className="flex flex-wrap items-center gap-2">
              <button
                className="btn-primary"
                disabled={importAction.busy || !urls.trim()}
                onClick={importRepositories}
              >
                {importAction.busy ? "Queueing…" : "Import"}
              </button>
              <span className="text-[11px] text-mute">
                Imports run as background jobs; the interface stays responsive.
              </span>
            </div>
            <ErrorNote message={importAction.error} onDismiss={() => importAction.setError(null)} />
            {importAction.message && <Notice tone="ok">{importAction.message}</Notice>}
            {importResult && (
              <div className="space-y-1.5 rounded-lg border border-edge/60 bg-ink/40 p-3 text-[11px]">
                <p className="text-mute">
                  Queued {importResult.queued} / {importResult.requested}
                </p>
                {importResult.results.map((result) => (
                  <p key={result.url} className={result.ok ? "text-emerald-300" : "text-rose-300"}>
                    <span className="mono">{result.url}</span> — {result.ok ? "queued" : result.error}
                  </p>
                ))}
              </div>
            )}
          </div>
          <div className="rounded-xl border border-edge/60 bg-ink/40 p-4 text-[11px] leading-relaxed text-mute">
            <p className="mb-1 font-semibold uppercase tracking-wider text-slate-300">Mandatory licence gate</p>
            <p>
              Every import is licence-scanned. Permissive licences (MIT, Apache-2.0, BSD, ISC, 0BSD,
              Unlicense, CC0, WTFPL) are recognised automatically. Copyleft, unknown, or ambiguous
              licences stay in <span className="text-slate-200">Licence Review</span> until the owner
              records a written decision.
            </p>
            <p className="mt-2">
              Secrets, binaries, minified bundles, lockfiles, and excluded paths are rejected with a
              recorded reason — nothing is silently dropped.
            </p>
          </div>
        </div>
      </Card>

      <IngestionEngine stats={stats.data} error={stats.error} />

      <Card
        title="Repositories"
        subtitle={list.data ? `${list.data.total} tracked repositories` : "Loading…"}
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <input
              className="input !w-56"
              placeholder="Search name or URL"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
            />
            <select className="input !w-44" value={status} onChange={(event) => setStatus(event.target.value)}>
              {STATUS_FILTERS.map((value) => (
                <option key={value} value={value}>
                  {value ? titleCase(value) : "All statuses"}
                </option>
              ))}
            </select>
            <button className="btn-ghost" onClick={() => list.reload()}>
              Refresh
            </button>
          </div>
        }
        padded={false}
      >
        <div className="p-5">
          <ErrorNote message={list.error} />
          {!list.data ? (
            <p className="text-xs text-mute">Loading repositories…</p>
          ) : list.data.items.length === 0 ? (
            <EmptyState title="No repositories match" hint="Adjust the filters or import a new repository." />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead>
                  <tr className="border-b border-edge/60">
                    <th className="th">Repository</th>
                    <th className="th">Status</th>
                    <th className="th">Licence</th>
                    <th className="th">Sources</th>
                    <th className="th">Files</th>
                    <th className="th">Samples</th>
                    <th className="th">Last activity</th>
                  </tr>
                </thead>
                <tbody>
                  {list.data.items.map((repository) => (
                    <tr
                      key={repository.id}
                      className="cursor-pointer border-b border-edge/30 transition hover:bg-white/[0.02] last:border-0"
                      onClick={() => setSelected(repository.id)}
                    >
                      <td className="td">
                        <p className="font-medium text-slate-100">{repository.name}</p>
                        <p className="mono max-w-[280px] truncate text-[10px] text-mute" title={repository.url}>
                          {repository.url}
                        </p>
                      </td>
                      <td className="td">
                        <div className="flex flex-wrap items-center gap-1">
                          <Badge tone={statusTone(repository.status)}>{titleCase(repository.status)}</Badge>
                          {repository.excluded && <Badge tone="neutral">Excluded</Badge>}
                          {repository.stage && ACTIVE_REPOSITORY_STATES.has(repository.status) && (
                            <span className="text-[10px] text-sky-300">{stageLabel(repository.stage)}</span>
                          )}
                        </div>
                        {repository.job && ACTIVE_JOB_STATES.has(repository.job.status) && (
                          <div className="mt-1.5 min-w-[160px]">
                            <ProgressBar value={repository.job.progress} tone={statusTone(repository.job.status)} />
                            <p className="mt-1 max-w-[240px] truncate text-[10px] text-mute" title={repository.job.message ?? ""}>
                              {stageLabel(repository.job.stage)} · {repository.job.progress.toFixed(0)}%
                            </p>
                          </div>
                        )}
                        {repository.error && (
                          <p className="mt-1 max-w-[240px] truncate text-[10px] text-rose-300" title={repository.error}>
                            {repository.error}
                          </p>
                        )}
                      </td>
                      <td className="td">
                        <Badge tone={statusTone(repository.license.status)}>
                          {repository.license.spdx ?? repository.license.name ?? "Unknown"}
                        </Badge>
                      </td>
                      <td className="td mono text-[11px] text-mute">{repository.source_kind}</td>
                      <td className="td mono text-[11px] text-mute">
                        <span className="text-slate-200">{repository.files_accepted}</span>/{repository.files_total}
                        {repository.files_rejected > 0 && (
                          <span className="block text-[10px] text-mute">{repository.files_rejected} rejected</span>
                        )}
                      </td>
                      <td className="td mono">{compact(repository.samples)}</td>
                      <td className="td text-xs text-mute">
                        {relative(repository.last_activity_at ?? repository.updated_at)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </Card>

      {selected && (
        <RepositoryModal
          repositoryId={selected}
          onClose={() => {
            setSelected(null);
            list.reload();
          }}
        />
      )}
    </div>
  );
}

function IngestionEngine({ stats, error }: { stats: JobStats | null; error: string | null }) {
  const gates = stats?.gates ?? {};
  const cells = [
    { label: "Waiting in queue", value: stats ? String(stats.queue_length) : "—", hint: "imports awaiting a worker" },
    { label: "Active imports", value: stats ? String(stats.active_workers) : "—", hint: stats ? `max ${stats.limits.import_workers}` : "" },
    { label: "Clone gate", value: gates.clone ? `${gates.clone.active}/${gates.clone.capacity}` : "—", hint: "git subprocesses" },
    {
      label: "Inspection gate",
      value: gates.inspection ? `${gates.inspection.active}/${gates.inspection.capacity}` : "—",
      hint: "licence and metadata",
    },
    {
      label: "Processing gate",
      value: gates.processing ? `${gates.processing.active}/${gates.processing.capacity}` : "—",
      hint: "file scanners",
    },
  ];
  return (
    <Card
      title="Ingestion engine"
      subtitle="Live queue and stage workers. Stage gates keep one large repository from blocking every other import."
    >
      <ErrorNote message={error} />
      <div className="grid gap-2 sm:grid-cols-3 xl:grid-cols-5">
        {cells.map((cell) => (
          <div key={cell.label} className="rounded-lg border border-edge/60 bg-ink/40 p-3">
            <p className="text-[10px] uppercase tracking-wider text-mute">{cell.label}</p>
            <p className="mono mt-1 text-lg text-slate-100">{cell.value}</p>
            <p className="text-[10px] text-mute">{cell.hint}</p>
          </div>
        ))}
      </div>
      {stats && (
        <p className="mt-2 text-[10px] text-mute">
          Clone timeout {stats.limits.clone_timeout_seconds}s · processing stall timeout{" "}
          {stats.limits.processing_timeout_seconds}s · worker limits are set in Settings.
        </p>
      )}
    </Card>
  );
}

function RepositoryModal({ repositoryId, onClose }: { repositoryId: string; onClose: () => void }) {
  const [tab, setTab] = useState<"overview" | "files" | "logs">("overview");
  const [decision, setDecision] = useState("approved");
  const [note, setNote] = useState("");
  const [excluded, setExcluded] = useState(false);
  const action = useAsyncAction();

  const detail = usePolling<RepoDetail>(
    () => api.get(`/api/repositories/${repositoryId}`),
    3000,
  );

  useEffect(() => {
    if (detail.data) setExcluded(detail.data.excluded);
  }, [detail.data?.excluded]);

  const runningJob = detail.data?.jobs.find((job) => job.status === "running") ?? null;
  const queuedJob = detail.data?.jobs.find((job) => job.status === "queued") ?? null;
  const activeJob = runningJob ?? queuedJob;
  const active =
    activeJob !== null ||
    (detail.data ? ACTIVE_REPOSITORY_STATES.has(detail.data.status) : false);

  const applyDecision = async () => {
    const result = await action.run(
      () => api.post(`/api/repositories/${repositoryId}/license`, { decision, note }),
      "Licence decision recorded.",
    );
    if (result) {
      setNote("");
      detail.reload();
    }
  };

  const runJob = async (kind: "retry" | "reprocess") => {
    const result = await action.run(
      () => api.post(`/api/repositories/${repositoryId}/${kind}`),
      kind === "retry" ? "Retry queued." : "Reprocess queued.",
    );
    if (result) detail.reload();
  };

  const cancelJob = async () => {
    if (!runningJob) return;
    const result = await action.run(
      () => api.post(`/api/jobs/${runningJob.id}/cancel`),
      "Cancellation requested. The worker stops at the next checkpoint.",
    );
    if (result) detail.reload();
  };

  const toggleExcluded = async () => {
    const result = await action.run(
      () => api.post(`/api/repositories/${repositoryId}/exclude`, { excluded: !excluded }),
      !excluded ? "Repository excluded from future dataset builds." : "Repository included again.",
    );
    if (result) detail.reload();
  };

  return (
    <Modal
      open
      wide
      onClose={onClose}
      title={detail.data ? detail.data.name : "Repository"}
      subtitle={detail.data ? <span className="mono">{detail.data.url}</span> : "Loading…"}
    >
      <div className="space-y-4">
        <Tabs
          tabs={[
            { id: "overview", label: "Overview" },
            { id: "files", label: "Files" },
            { id: "logs", label: "Logs" },
          ]}
          active={tab}
          onChange={setTab}
        />
        <ErrorNote message={detail.error ?? action.error} />
        {action.message && <Notice tone="ok">{action.message}</Notice>}

        {detail.data && tab === "overview" && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone={statusTone(detail.data.status)}>{titleCase(detail.data.status)}</Badge>
              {(detail.data.stage || activeJob?.stage) && (
                <Badge tone="info">{stageLabel(detail.data.stage ?? activeJob?.stage)}</Badge>
              )}
              <Badge tone={statusTone(detail.data.license.status)}>
                licence {titleCase(detail.data.license.status)}
              </Badge>
              <span className="text-[11px] text-mute">
                last activity {relative(detail.data.last_activity_at ?? detail.data.updated_at)}
              </span>
              {detail.data.error && (
                <span className="text-[11px] text-rose-300">{detail.data.error}</span>
              )}
            </div>

            {activeJob && (
              <div className="rounded-lg border border-sky-500/30 bg-sky-500/5 p-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                  <span className="text-slate-300">
                    {titleCase(activeJob.status)} · {stageLabel(activeJob.stage)}
                    {(activeJob.attempt ?? 0) > 1 ? ` · attempt ${activeJob.attempt}` : ""}
                  </span>
                  <span className="mono text-mute">{activeJob.progress.toFixed(0)}%</span>
                </div>
                <p className="mt-1 text-[10px] text-mute">{activeJob.message ?? "Waiting for the job runner…"}</p>
                <div className="mt-1.5">
                  <ProgressBar value={activeJob.progress} tone={statusTone(activeJob.status)} />
                </div>
              </div>
            )}

            {detail.data.notes && (
              <p className="rounded-lg border border-amber-500/30 bg-amber-500/5 p-3 text-[11px] text-amber-200">
                {detail.data.notes}
              </p>
            )}

            {detail.data.jobs.length > 0 && (
              <div className="space-y-2 rounded-lg border border-edge/60 bg-ink/40 p-3">
                {detail.data.jobs.slice(0, 3).map((job) => (
                  <div key={job.id}>
                    <div className="flex items-center justify-between gap-2 text-[11px]">
                      <span className="text-slate-300">
                        {job.kind} · <span className="text-mute">{titleCase(job.status)}</span>
                        {job.stage && job.stage !== "completed" ? ` · ${stageLabel(job.stage)}` : ""}
                        {(job.attempt ?? 0) > 1 ? ` · attempt ${job.attempt}` : ""}
                      </span>
                      <span className="mono text-mute">{job.progress.toFixed(0)}%</span>
                    </div>
                    <p className="text-[10px] text-mute">{job.message ?? job.error ?? ""}</p>
                    <p className="text-[10px] text-mute">
                      last activity {relative(job.last_activity_at ?? job.created_at)}
                    </p>
                    <div className="mt-1">
                      <ProgressBar value={job.progress} tone={statusTone(job.status)} />
                    </div>
                  </div>
                ))}
              </div>
            )}

            <KeyValue
              rows={[
                ["Branch", detail.data.default_branch ?? "—"],
                ["Commit", <span className="mono">{detail.data.commit_hash?.slice(0, 12) ?? "—"}</span>],
                ["Commit date", dateTime(detail.data.commit_date)],
                ["Source kind", detail.data.source_kind],
                ["Samples", compact(detail.data.samples)],
                ["Files accepted", `${detail.data.files_accepted} / ${detail.data.files_total}`],
                ["Files rejected", String(detail.data.files_rejected)],
                ["Near duplicates", String(detail.data.near_duplicates)],
                ["Processed", dateTime(detail.data.processed_at)],
              ]}
            />

            <div>
              <p className="label">Languages</p>
              <div className="flex flex-wrap gap-1.5">
                {Object.entries(detail.data.languages).length === 0 ? (
                  <span className="text-xs text-mute">No accepted languages yet.</span>
                ) : (
                  Object.entries(detail.data.languages)
                    .sort((a, b) => b[1] - a[1])
                    .map(([language, count]) => (
                      <Badge key={language} tone="info">
                        {language} · {count}
                      </Badge>
                    ))
                )}
              </div>
            </div>

            <div className="rounded-xl border border-edge/60 bg-ink/40 p-4">
              <div className="flex items-center justify-between">
                <p className="text-xs font-semibold text-slate-200">Licence review</p>
                {detail.data.license.auto && <Badge tone="ok">auto-approved permissive</Badge>}
              </div>
              <p className="mt-2 text-[11px] text-mute">{detail.data.license.note}</p>
              <div className="mt-2 grid gap-1 text-[11px] text-mute sm:grid-cols-2">
                <p>
                  Detected: <span className="text-slate-200">{detail.data.license.spdx ?? detail.data.license.name ?? "—"}</span>
                </p>
                <p>
                  Source: <span className="text-slate-200">{detail.data.license.source ?? "—"}</span>
                </p>
                <p>
                  File: <span className="mono text-slate-200">{detail.data.license.path ?? "—"}</span>
                </p>
                <p>
                  SHA-256: <span className="mono text-slate-200">{detail.data.license.sha256?.slice(0, 16) ?? "—"}</span>
                </p>
              </div>
              <div className="mt-3 grid gap-3 sm:grid-cols-[160px_1fr_auto] sm:items-end">
                <Field label="Decision">
                  <select className="input" value={decision} onChange={(event) => setDecision(event.target.value)}>
                    <option value="approved">Approve</option>
                    <option value="rejected">Reject</option>
                    <option value="pending">Keep pending</option>
                  </select>
                </Field>
                <Field label="Review note (required for approval)">
                  <input className="input" value={note} onChange={(event) => setNote(event.target.value)} placeholder="e.g. MIT text verified against upstream repository" />
                </Field>
                <button className="btn-primary" onClick={applyDecision} disabled={action.busy}>
                  Record decision
                </button>
              </div>
            </div>

            <div className="flex flex-wrap gap-2">
              <button className="btn-ghost" onClick={() => runJob("retry")} disabled={action.busy || active}>
                Retry import
              </button>
              <button className="btn-ghost" onClick={() => runJob("reprocess")} disabled={action.busy || active}>
                Reprocess clone
              </button>
              {runningJob && (
                <button className="btn-danger" onClick={cancelJob} disabled={action.busy}>
                  Cancel import
                </button>
              )}
              <button className="btn-ghost" onClick={() => setTab("logs")}>
                View logs
              </button>
              <button className="btn-ghost" onClick={() => detail.reload()} disabled={!detail.data}>
                Refresh
              </button>
              <button className={excluded ? "btn-ghost" : "btn-danger"} onClick={toggleExcluded} disabled={action.busy}>
                {excluded ? "Include in future builds" : "Exclude from future builds"}
              </button>
            </div>
          </div>
        )}

        {detail.data && tab === "files" && <RepositoryFiles repositoryId={repositoryId} />}
        {detail.data && tab === "logs" && <RepositoryLogs repositoryId={repositoryId} />}
      </div>
    </Modal>
  );
}

function RepositoryFiles({ repositoryId }: { repositoryId: string }) {
  const [decision, setDecision] = useState("");
  const files = usePolling<{ total: number; items: RepoFile[] }>(
    () =>
      api.get(
        `/api/repositories/${repositoryId}/files${query({ decision, limit: 500 })}`,
      ),
    0,
    [decision],
  );

  const rows = useMemo(() => files.data?.items ?? [], [files.data]);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <select className="input !w-40" value={decision} onChange={(event) => setDecision(event.target.value)}>
            <option value="">All decisions</option>
            <option value="accepted">Accepted</option>
            <option value="rejected">Rejected</option>
          </select>
          <span className="text-[11px] text-mute">{files.data?.total ?? 0} files</span>
        </div>
      </div>
      <ErrorNote message={files.error} />
      {rows.length === 0 ? (
        <EmptyState title="No file decisions yet" hint="Files appear after ingestion finishes." />
      ) : (
        <div className="max-h-[52vh] overflow-auto rounded-lg border border-edge/60">
          <table className="w-full">
            <thead className="sticky top-0 bg-ink">
              <tr>
                <th className="th">Path</th>
                <th className="th">Category</th>
                <th className="th">Language</th>
                <th className="th">Decision</th>
                <th className="th">Reason</th>
                <th className="th">Tokens</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((file) => (
                <tr key={file.path} className="border-t border-edge/40">
                  <td className="td mono text-[11px]">{file.path}</td>
                  <td className="td text-[11px] text-mute">{file.category}</td>
                  <td className="td text-[11px] text-mute">{file.language}</td>
                  <td className="td">
                    <Badge tone={file.decision === "accepted" ? "ok" : "bad"}>{file.decision}</Badge>
                  </td>
                  <td className="td mono text-[10px] text-mute">{file.reason ?? "—"}</td>
                  <td className="td mono text-[11px]">{file.token_estimate}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function RepositoryLogs({ repositoryId }: { repositoryId: string }) {
  const logs = usePolling<{ items: Array<{ id: number; created_at: string; level: string; source: string; message: string; details: unknown }> }>(
    () => api.get(`/api/repositories/${repositoryId}/logs${query({ limit: 200 })}`),
    4000,
  );

  return (
    <div className="space-y-3">
      <ErrorNote message={logs.error} />
      {!logs.data || logs.data.items.length === 0 ? (
        <EmptyState title="No events yet" />
      ) : (
        <ul className="max-h-[52vh] space-y-2 overflow-auto">
          {logs.data.items.map((entry) => (
            <li key={entry.id} className="rounded-lg border border-edge/50 bg-ink/40 p-2.5">
              <div className="flex items-center justify-between text-[10px] text-mute">
                <span>
                  {entry.level} · {entry.source}
                </span>
                <span className="mono">{relative(entry.created_at)}</span>
              </div>
              <p className="mt-0.5 text-xs text-slate-300">{entry.message}</p>
              {entry.details ? <JsonBlock value={entry.details} maxHeight={120} /> : null}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
