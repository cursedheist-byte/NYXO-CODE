import { useEffect, useState } from "react";
import { api, query } from "../lib/api";
import { useAsyncAction, usePolling } from "../lib/usePolling";
import { compact, dateTime, statusTone, titleCase } from "../lib/format";
import {
  Badge,
  Card,
  DistributionBars,
  EmptyState,
  ErrorNote,
  Field,
  JsonBlock,
  KeyValue,
  Modal,
  Notice,
  ProgressBar,
  Stat,
  Tabs,
} from "../components/ui";

type Dataset = {
  id: string;
  name: string;
  label: string;
  version: number;
  status: string;
  source_repository_ids: string[];
  records: number;
  tokens: number;
  splits: { train: number; validation: number; test: number };
  split_audit?: {
    mode: string | null;
    targets: Record<string, number>;
    actual: Record<string, number>;
    exact: boolean;
    notes: string[];
    source_leakage_requested?: boolean;
    source_leakage_applied?: boolean;
    duplicate_groups?: number;
  } | null;
  max_sample_tokens: number;
  content_hash: string | null;
  owner_approval_reference: string | null;
  error: string | null;
  created_at: string;
  updated_at: string;
  frozen_at: string | null;
  config: Record<string, unknown>;
  license_manifest: { records?: Array<Record<string, unknown>>; sources?: Array<Record<string, unknown>> };
};

type DatasetDetail = Dataset & {
  statistics: {
    records?: number;
    tokens?: number;
    splits?: Record<string, { records: number; tokens?: number }>;
    split_audit?: Dataset["split_audit"];
    language_distribution?: Record<string, number>;
    category_distribution?: Record<string, number>;
    content_type_distribution?: Record<string, number>;
    token_length?: { max: number; mean: number; p50: number; p90: number; p99: number; context_limit: number };
    duplicates?: {
      exact_duplicate_groups: number;
      near_duplicate_pairs: number;
      excluded_duplicate_samples: number;
      cross_source_candidate_pairs: number;
    };
    rejections?: Record<string, number>;
    license_manifest?: Array<Record<string, unknown>>;
    source_repositories?: Array<{
      repository_id: string;
      name: string;
      url: string;
      commit: string;
      license: string;
      included_samples: number;
    }>;
  };
};

type Repository = { id: string; name: string; status: string; license: { spdx: string | null; status: string } };

type RecordRow = {
  sample_id: string;
  split: string;
  text_preview: string;
  token_count: number | null;
  language: string | null;
  category: string | null;
  path: string | null;
  repository_id: string | null;
  source_url: string | null;
  license: string | null;
};

const DEFAULT_CATEGORIES = [
  "code_pretraining",
  "documentation",
  "testing_debugging",
  "software_engineering",
  "instruction_training",
];

const CATEGORY_LABELS: Record<string, string> = {
  code_pretraining: "Code pretraining",
  documentation: "Documentation",
  testing_debugging: "Testing / debugging",
  software_engineering: "Software engineering",
  instruction_training: "Instruction training",
};

export default function Datasets() {
  const [selected, setSelected] = useState<string | null>(null);
  const [showBuild, setShowBuild] = useState(false);
  const datasets = usePolling<{ total: number; items: Dataset[] }>(
    () => api.get("/api/datasets?limit=200"),
    6000,
  );
  const repositories = usePolling<{ items: Repository[] }>(
    () => api.get("/api/repositories?limit=300"),
    15000,
  );

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-slate-100">Versioned datasets</h2>
          <p className="text-xs text-mute">
            Builds are immutable once frozen. Training must reference a frozen dataset.
          </p>
        </div>
        <div className="flex gap-2">
          <button className="btn-ghost" onClick={() => datasets.reload()}>
            Refresh
          </button>
          <button className="btn-primary" onClick={() => setShowBuild(true)}>
            New dataset build
          </button>
        </div>
      </div>

      <ErrorNote message={datasets.error} />

      <Card title="Datasets" subtitle={datasets.data ? `${datasets.data.total} builds` : "Loading…"} padded={false}>
        <div className="p-5">
          {!datasets.data ? (
            <p className="text-xs text-mute">Loading…</p>
          ) : datasets.data.items.length === 0 ? (
            <EmptyState
              title="No datasets yet"
              hint="Approved repositories can be combined into versioned datasets with duplicate-aware splits."
              action={
                <button className="btn-primary mt-2" onClick={() => setShowBuild(true)}>
                  Build the first dataset
                </button>
              }
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead>
                  <tr className="border-b border-edge/60">
                    <th className="th">Dataset</th>
                    <th className="th">Version</th>
                    <th className="th">Status</th>
                    <th className="th">Records</th>
                    <th className="th">Tokens</th>
                    <th className="th">Splits</th>
                    <th className="th">Hash</th>
                    <th className="th">Built</th>
                  </tr>
                </thead>
                <tbody>
                  {datasets.data.items.map((dataset) => (
                    <tr
                      key={dataset.id}
                      className="cursor-pointer border-b border-edge/30 transition last:border-0 hover:bg-white/[0.02]"
                      onClick={() => setSelected(dataset.id)}
                    >
                      <td className="td">
                        <p className="font-medium text-slate-100">{dataset.name}</p>
                        <p className="mono text-[10px] text-mute">{dataset.label}</p>
                      </td>
                      <td className="td mono">v{dataset.version}</td>
                      <td className="td">
                        <Badge tone={statusTone(dataset.status)}>{titleCase(dataset.status)}</Badge>
                      </td>
                      <td className="td mono">{compact(dataset.records)}</td>
                      <td className="td mono">{compact(dataset.tokens)}</td>
                      <td className="td mono text-[11px] text-mute">
                        {dataset.splits.train}/{dataset.splits.validation}/{dataset.splits.test}
                      </td>
                      <td className="td mono text-[10px] text-mute">{dataset.content_hash?.slice(0, 10) ?? "—"}</td>
                      <td className="td text-xs text-mute">{dateTime(dataset.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </Card>

      {showBuild && (
        <BuildDatasetModal
          repositories={repositories.data?.items ?? []}
          onClose={() => setShowBuild(false)}
          onBuilt={(id) => {
            setShowBuild(false);
            setSelected(id);
            datasets.reload();
          }}
        />
      )}
      {selected && (
        <DatasetDetailModal
          datasetId={selected}
          allDatasets={datasets.data?.items ?? []}
          onClose={() => {
            setSelected(null);
            datasets.reload();
          }}
        />
      )}
    </div>
  );
}

function BuildDatasetModal({
  repositories,
  onClose,
  onBuilt,
}: {
  repositories: Repository[];
  onClose: () => void;
  onBuilt: (id: string) => void;
}) {
  const eligible = repositories.filter((repo) => repo.status === "completed");
  const [name, setName] = useState("Coding dataset");
  const [selectedRepos, setSelectedRepos] = useState<string[]>([]);
  const [categories, setCategories] = useState<string[]>(DEFAULT_CATEGORIES);
  const [trainRatio, setTrainRatio] = useState(0.8);
  const [validationRatio, setValidationRatio] = useState(0.1);
  const [testRatio, setTestRatio] = useState(0.1);
  const [seed, setSeed] = useState(1337);
  const [maxTokens, setMaxTokens] = useState(256);
  const [threshold, setThreshold] = useState(0.9);
  const [excludeExact, setExcludeExact] = useState(true);
  const [excludeNear, setExcludeNear] = useState(true);
  const [reference, setReference] = useState("");
  const [notes, setNotes] = useState("");
  const [jobId, setJobId] = useState<string | null>(null);
  const action = useAsyncAction();

  const job = usePolling<{ id: string; status: string; progress: number; message: string | null; error: string | null; result: unknown }>(
    () => (jobId ? api.get(`/api/jobs/${jobId}`) : Promise.resolve(null as never)),
    1500,
    [jobId],
    Boolean(jobId),
  );

  useEffect(() => {
    if (job.data && ["completed", "failed", "cancelled"].includes(job.data.status)) {
      const datasetId = (job.data.result as { dataset_id?: string } | null)?.dataset_id;
      if (job.data.status === "completed" && datasetId) onBuilt(datasetId);
    }
  }, [job.data, onBuilt]);

  const toggle = (value: string, list: string[], setter: (next: string[]) => void) => {
    setter(list.includes(value) ? list.filter((item) => item !== value) : [...list, value]);
  };

  const submit = async () => {
    const result = await action.run(
      () =>
        api.post<{ dataset: { id: string }; job_id: string }>("/api/datasets", {
          name,
          repository_ids: selectedRepos,
          categories,
          train_ratio: trainRatio,
          validation_ratio: validationRatio,
          test_ratio: testRatio,
          seed,
          max_sample_tokens: maxTokens,
          near_duplicate_threshold: threshold,
          exclude_exact_duplicates: excludeExact,
          exclude_near_duplicates: excludeNear,
          owner_approval_reference: reference,
          notes,
        }),
      "Dataset build queued.",
    );
    if (result) setJobId(result.job_id);
  };

  const ratioTotal = trainRatio + validationRatio + testRatio;

  return (
    <Modal open wide onClose={onClose} title="Build dataset" subtitle="The build runs as a background job and records provenance for every sample.">
      <div className="space-y-4">
        <ErrorNote message={action.error} />
        {action.message && <Notice tone="ok">{action.message}</Notice>}
        <div className="grid gap-3 md:grid-cols-2">
          <Field label="Dataset name">
            <input className="input" value={name} onChange={(event) => setName(event.target.value)} />
          </Field>
          <Field label="Owner approval reference" hint="Required. Recorded in the dataset provenance manifest.">
            <input className="input" value={reference} onChange={(event) => setReference(event.target.value)} placeholder="owner-approval-001" />
          </Field>
        </div>

        <div>
          <p className="label">Repositories ({selectedRepos.length} selected)</p>
          {eligible.length === 0 ? (
            <Notice tone="warn">No completed repositories are available. Import and approve repositories first.</Notice>
          ) : (
            <div className="grid max-h-44 gap-1.5 overflow-auto rounded-lg border border-edge/60 bg-ink/40 p-2 md:grid-cols-2">
              {eligible.map((repository) => (
                <label key={repository.id} className="flex cursor-pointer items-center gap-2 rounded-md px-2 py-1.5 text-xs hover:bg-white/[0.03]">
                  <input
                    type="checkbox"
                    className="accent-sky-400"
                    checked={selectedRepos.includes(repository.id)}
                    onChange={() => toggle(repository.id, selectedRepos, setSelectedRepos)}
                  />
                  <span className="text-slate-200">{repository.name}</span>
                  <span className="mono ml-auto text-[10px] text-mute">{repository.license.spdx ?? repository.license.status}</span>
                </label>
              ))}
            </div>
          )}
        </div>

        <div>
          <p className="label">Categories</p>
          <div className="flex flex-wrap gap-2">
            {DEFAULT_CATEGORIES.map((category) => (
              <label key={category} className="flex cursor-pointer items-center gap-2 rounded-lg border border-edge/60 px-2.5 py-1.5 text-xs text-slate-300">
                <input
                  type="checkbox"
                  className="accent-sky-400"
                  checked={categories.includes(category)}
                  onChange={() => toggle(category, categories, setCategories)}
                />
                {CATEGORY_LABELS[category] ?? category}
              </label>
            ))}
          </div>
          <p className="mt-1 text-[11px] text-mute">
            Instruction training is only included when the source data already contains prompt/completion pairs.
            Synthetic instruction generation is a separate, explicitly approved step.
          </p>
        </div>

        <div className="grid gap-3 md:grid-cols-4">
          <Field label="Train ratio"><input type="number" step="0.01" className="input" value={trainRatio} onChange={(event) => setTrainRatio(Number(event.target.value))} /></Field>
          <Field label="Validation ratio"><input type="number" step="0.01" className="input" value={validationRatio} onChange={(event) => setValidationRatio(Number(event.target.value))} /></Field>
          <Field label="Test ratio"><input type="number" step="0.01" className="input" value={testRatio} onChange={(event) => setTestRatio(Number(event.target.value))} /></Field>
          <Field label="Seed"><input type="number" className="input" value={seed} onChange={(event) => setSeed(Number(event.target.value))} /></Field>
        </div>
        <p className={`text-[11px] ${Math.abs(ratioTotal - 1) < 1e-8 ? "text-mute" : "text-rose-300"}`}>
          Ratios sum to {ratioTotal.toFixed(2)} {Math.abs(ratioTotal - 1) < 1e-8 ? "✓" : "— must equal 1.00"}
        </p>

        <div className="grid gap-3 md:grid-cols-3">
          <Field label="Max sample tokens" hint="Samples longer than this are rejected with a reason.">
            <input type="number" className="input" value={maxTokens} onChange={(event) => setMaxTokens(Number(event.target.value))} />
          </Field>
          <Field label="Near-duplicate threshold" hint="0–1 similarity; 0.9 is conservative.">
            <input type="number" step="0.01" min="0" max="1" className="input" value={threshold} onChange={(event) => setThreshold(Number(event.target.value))} />
          </Field>
          <div className="space-y-2 pt-5 text-xs text-slate-300">
            <label className="flex items-center gap-2">
              <input type="checkbox" className="accent-sky-400" checked={excludeExact} onChange={(event) => setExcludeExact(event.target.checked)} />
              Exclude exact duplicates
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" className="accent-sky-400" checked={excludeNear} onChange={(event) => setExcludeNear(event.target.checked)} />
              Exclude near duplicates
            </label>
          </div>
        </div>

        <Field label="Notes">
          <textarea className="input min-h-16" value={notes} onChange={(event) => setNotes(event.target.value)} />
        </Field>

        <div className="flex flex-wrap items-center gap-2">
          <button className="btn-primary" onClick={submit} disabled={action.busy || !reference.trim() || selectedRepos.length === 0}>
            {action.busy ? "Queueing…" : "Queue build"}
          </button>
          <span className="text-[11px] text-mute">
            Building a dataset never starts training automatically.
          </span>
        </div>

        {job.data && (
          <div className="rounded-lg border border-edge/60 bg-ink/40 p-3">
            <div className="flex justify-between text-[11px]">
              <span className="text-slate-300">
                Build job · <Badge tone={statusTone(job.data.status)}>{titleCase(job.data.status)}</Badge>
              </span>
              <span className="mono text-mute">{job.data.progress.toFixed(0)}%</span>
            </div>
            <p className="mt-1 text-[11px] text-mute">{job.data.message ?? job.data.error ?? ""}</p>
            <div className="mt-2"><ProgressBar value={job.data.progress} tone={statusTone(job.data.status)} /></div>
          </div>
        )}
      </div>
    </Modal>
  );
}

function DatasetDetailModal({
  datasetId,
  allDatasets,
  onClose,
}: {
  datasetId: string;
  allDatasets: Dataset[];
  onClose: () => void;
}) {
  const [tab, setTab] = useState<"summary" | "records" | "provenance" | "compare">("summary");
  const [split, setSplit] = useState("");
  const [freezeReference, setFreezeReference] = useState("");
  const [compareWith, setCompareWith] = useState("");
  const [comparison, setComparison] = useState<unknown>(null);
  const action = useAsyncAction();

  const detail = usePolling<DatasetDetail>(() => api.get(`/api/datasets/${datasetId}`), 5000);
  const records = usePolling<{ total: number; records: RecordRow[] }>(
    () => api.get(`/api/datasets/${datasetId}/records${query({ split, limit: 100 })}`),
    0,
    [datasetId, split],
    tab === "records",
  );

  const freeze = async () => {
    const result = await action.run(
      () => api.post(`/api/datasets/${datasetId}/freeze`, { reference: freezeReference }),
      "Dataset frozen.",
    );
    if (result) detail.reload();
  };

  const compare = async () => {
    if (!compareWith) return;
    const result = await action.run(
      () => api.get(`/api/datasets/compare${query({ first: datasetId, second: compareWith })}`),
    );
    if (result) setComparison(result);
  };

  const statistics = detail.data?.statistics;
  const canFreeze = detail.data?.status === "ready";

  return (
    <Modal
      open
      wide
      onClose={onClose}
      title={detail.data ? detail.data.name : "Dataset"}
      subtitle={detail.data ? <span className="mono">{detail.data.label} · v{detail.data.version}</span> : "Loading…"}
    >
      <div className="space-y-4">
        <Tabs
          tabs={[
            { id: "summary", label: "Summary" },
            { id: "records", label: "Records" },
            { id: "provenance", label: "Provenance" },
            { id: "compare", label: "Compare" },
          ]}
          active={tab}
          onChange={setTab}
        />
        <ErrorNote message={detail.error ?? action.error} />
        {action.message && <Notice tone="ok">{action.message}</Notice>}

        {detail.data && tab === "summary" && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone={statusTone(detail.data.status)}>{titleCase(detail.data.status)}</Badge>
              <span className="mono text-[11px] text-mute">hash {detail.data.content_hash?.slice(0, 16)}</span>
              {detail.data.frozen_at && <span className="text-[11px] text-mute">frozen {dateTime(detail.data.frozen_at)}</span>}
            </div>

            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <Stat label="Records" value={compact(detail.data.records)} />
              <Stat label="Tokens" value={compact(detail.data.tokens)} />
              <Stat label="Train / Val / Test" value={`${detail.data.splits.train}/${detail.data.splits.validation}/${detail.data.splits.test}`} />
              <Stat label="Max sample" value={`${statistics?.token_length?.max ?? detail.data.max_sample_tokens} tokens`} hint={`context cap ${statistics?.token_length?.context_limit ?? "—"}`} />
            </div>

            <div className="grid gap-4 lg:grid-cols-2">
              <div className="rounded-xl border border-edge/60 bg-ink/40 p-4">
                <p className="mb-2 text-xs font-semibold text-slate-200">Categories</p>
                <DistributionBars data={statistics?.category_distribution ?? {}} labelMap={(key) => CATEGORY_LABELS[key] ?? key} />
              </div>
              <div className="rounded-xl border border-edge/60 bg-ink/40 p-4">
                <p className="mb-2 text-xs font-semibold text-slate-200">Languages</p>
                <DistributionBars data={statistics?.language_distribution ?? {}} />
              </div>
            </div>

            {statistics?.split_audit && (
              <div className="rounded-xl border border-edge/60 bg-ink/40 p-4 text-xs">
                <div className="mb-2 flex flex-wrap items-center gap-2">
                  <p className="text-xs font-semibold text-slate-200">Split audit</p>
                  <Badge tone={statistics.split_audit.exact ? "ok" : "warn"}>
                    {statistics.split_audit.exact ? "exact quotas" : "quota drift"}
                  </Badge>
                  <Badge tone="neutral">{statistics.split_audit.mode ?? "unknown"}</Badge>
                </div>
                <KeyValue
                  rows={[
                    [
                      "Targets",
                      `train ${statistics.split_audit.targets.train ?? 0} · validation ${statistics.split_audit.targets.validation ?? 0} · test ${statistics.split_audit.targets.test ?? 0}`,
                    ],
                    [
                      "Actual",
                      `train ${statistics.split_audit.actual.train ?? 0} · validation ${statistics.split_audit.actual.validation ?? 0} · test ${statistics.split_audit.actual.test ?? 0}`,
                    ],
                    ["Duplicate groups", statistics.split_audit.duplicate_groups ?? "—"],
                    ["Source leakage prevented", statistics.split_audit.source_leakage_applied ? "yes" : "no"],
                  ]}
                />
                {statistics.split_audit.notes.length > 0 && (
                  <div className="mt-2 space-y-1 text-[11px] text-mute">
                    {statistics.split_audit.notes.map((note) => (
                      <p key={note}>{note}</p>
                    ))}
                  </div>
                )}
              </div>
            )}

            <div className="grid gap-4 lg:grid-cols-2">
              <div className="rounded-xl border border-edge/60 bg-ink/40 p-4 text-xs">
                <p className="mb-2 text-xs font-semibold text-slate-200">Duplicates</p>
                {statistics?.duplicates ? (
                  <KeyValue
                    rows={[
                      ["Exact duplicate groups", statistics.duplicates.exact_duplicate_groups],
                      ["Near-duplicate pairs", statistics.duplicates.near_duplicate_pairs],
                      ["Cross-source candidates", statistics.duplicates.cross_source_candidate_pairs],
                      ["Excluded samples", statistics.duplicates.excluded_duplicate_samples],
                    ]}
                  />
                ) : (
                  <p className="text-mute">No duplicate report.</p>
                )}
              </div>
              <div className="rounded-xl border border-edge/60 bg-ink/40 p-4">
                <p className="mb-2 text-xs font-semibold text-slate-200">Dataset-level rejections</p>
                <DistributionBars data={statistics?.rejections ?? {}} labelMap={(key) => key.replace(/_/g, " ")} />
              </div>
            </div>

            <div className="rounded-xl border border-edge/60 bg-ink/40 p-4">
              <p className="mb-2 text-xs font-semibold text-slate-200">Token distribution</p>
              {statistics?.token_length ? (
                <div className="grid gap-2 text-[11px] text-mute sm:grid-cols-5">
                  {[
                    ["mean", statistics.token_length.mean],
                    ["p50", statistics.token_length.p50],
                    ["p90", statistics.token_length.p90],
                    ["p99", statistics.token_length.p99],
                    ["max", statistics.token_length.max],
                  ].map(([label, value]) => (
                    <div key={String(label)} className="rounded-lg border border-edge/50 bg-void/40 p-2 text-center">
                      <p className="text-[10px] uppercase tracking-wider">{label}</p>
                      <p className="mono text-slate-200">{String(value)}</p>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-mute">No token report.</p>
              )}
            </div>

            <div className="flex flex-wrap items-end gap-2">
              <a className="btn-ghost" href={`/api/datasets/${datasetId}/export`}>
                Export bundle (zip)
              </a>
              {canFreeze ? (
                <>
                  <input
                    className="input !w-64"
                    placeholder="Freeze reference (owner)"
                    value={freezeReference}
                    onChange={(event) => setFreezeReference(event.target.value)}
                  />
                  <button className="btn-primary" onClick={freeze} disabled={action.busy || !freezeReference.trim()}>
                    Freeze dataset
                  </button>
                </>
              ) : (
                <span className="text-[11px] text-mute">
                  {detail.data.status === "frozen" ? "Frozen — immutable for training." : "Freeze is available once the build is ready."}
                </span>
              )}
            </div>
          </div>
        )}

        {tab === "records" && (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-2">
              <select className="input !w-44" value={split} onChange={(event) => setSplit(event.target.value)}>
                <option value="">All splits</option>
                <option value="train">Train</option>
                <option value="validation">Validation</option>
                <option value="test">Test</option>
              </select>
              <span className="text-[11px] text-mute">{records.data?.total ?? 0} records</span>
            </div>
            <ErrorNote message={records.error} />
            {!records.data || records.data.records.length === 0 ? (
              <EmptyState title="No records" hint="Records are available after a successful build." />
            ) : (
              <div className="space-y-2">
                {records.data.records.map((record) => (
                  <div key={record.sample_id} className="rounded-lg border border-edge/60 bg-ink/40 p-3">
                    <div className="flex flex-wrap items-center gap-2 text-[10px] text-mute">
                      <Badge tone={record.split === "test" ? "violet" : record.split === "validation" ? "warn" : "info"}>
                        {record.split}
                      </Badge>
                      <span className="mono">{record.path}</span>
                      <span>{record.language}</span>
                      <span>{record.category}</span>
                      <span>{record.token_count} tokens</span>
                      <span className="ml-auto mono">{record.license ?? "—"}</span>
                    </div>
                    <pre className="mono mt-2 max-h-32 overflow-auto whitespace-pre-wrap break-words text-[11px] text-slate-400">
                      {record.text_preview}
                    </pre>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {tab === "provenance" && detail.data && (
          <div className="space-y-4">
            <Notice tone="neutral">
              Every dataset version records source URLs, commit hashes, licences, and owner approval.
              These fields are part of the dataset manifest used by training.
            </Notice>
            <div className="rounded-xl border border-edge/60 bg-ink/40 p-4">
              <p className="mb-2 text-xs font-semibold text-slate-200">Source repositories</p>
              <div className="overflow-x-auto">
                <table className="w-full">
                  <thead>
                    <tr>
                      <th className="th">Repository</th>
                      <th className="th">Commit</th>
                      <th className="th">Licence</th>
                      <th className="th">Samples</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(statistics?.source_repositories ?? []).map((source) => (
                      <tr key={source.repository_id} className="border-t border-edge/40">
                        <td className="td">
                          <p className="text-xs text-slate-200">{source.name}</p>
                          <p className="mono text-[10px] text-mute">{source.url}</p>
                        </td>
                        <td className="td mono text-[11px]">{source.commit?.slice(0, 12)}</td>
                        <td className="td text-[11px]">{source.license}</td>
                        <td className="td mono text-[11px]">{source.included_samples}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
            <div className="rounded-xl border border-edge/60 bg-ink/40 p-4">
              <p className="mb-2 text-xs font-semibold text-slate-200">Licence manifest</p>
              <JsonBlock value={detail.data.license_manifest} maxHeight={260} />
            </div>
            <div className="rounded-xl border border-edge/60 bg-ink/40 p-4">
              <p className="mb-2 text-xs font-semibold text-slate-200">Build configuration</p>
              <JsonBlock value={detail.data.config} maxHeight={260} />
            </div>
          </div>
        )}

        {tab === "compare" && (
          <div className="space-y-3">
            <div className="flex flex-wrap gap-2">
              <select className="input !w-72" value={compareWith} onChange={(event) => setCompareWith(event.target.value)}>
                <option value="">Compare against…</option>
                {allDatasets
                  .filter((dataset) => dataset.id !== datasetId)
                  .map((dataset) => (
                    <option key={dataset.id} value={dataset.id}>
                      {dataset.name} v{dataset.version} ({dataset.label})
                    </option>
                  ))}
              </select>
              <button className="btn-ghost" onClick={compare} disabled={!compareWith || action.busy}>
                Compare
              </button>
            </div>
            {comparison ? <JsonBlock value={comparison} maxHeight={420} /> : <EmptyState title="No comparison yet" />}
          </div>
        )}
      </div>
    </Modal>
  );
}
