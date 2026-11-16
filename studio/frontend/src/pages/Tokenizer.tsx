import { useState } from "react";
import { api } from "../lib/api";
import { useAsyncAction, usePolling } from "../lib/usePolling";
import { compact, dateTime, percent, statusTone, titleCase } from "../lib/format";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  Field,
  JsonBlock,
  KeyValue,
  Notice,
  ProgressBar,
  Stat,
} from "../components/ui";

type OverviewResponse = {
  active_artifact: string;
  artifact_path: string;
  artifact_id: string;
  config: Record<string, unknown>;
  vocab_size: number;
  special_token_ids: Record<string, number>;
  metadata: Record<string, unknown>;
  vocabulary: Record<string, unknown>;
  is_active: boolean;
};

type PreviewResponse = {
  artifact_path: string;
  characters: number;
  tokens: number;
  content_tokens: number;
  chars_per_token: number;
  token_ids: number[];
  token_strings: string[];
  decoded: string;
  round_trip_exact: boolean;
  unknown_token_id: number;
  unknown_tokens: string[];
};

type DatasetReport = {
  samples: number;
  tokens: number;
  characters: number;
  vocab_size: number;
  sequence_length: { mean: number; median: number; p90: number; p99: number; max: number; min: number };
  chars_per_token: number;
  unknown_tokens: number;
  unknown_token_rate: number;
  context_distribution: Record<string, { samples: number; percent: number }>;
};

type DatasetRow = { id: string; name: string; label: string; version: number; status: string; records: number };

type Candidate = {
  id: string;
  vocab_size: number;
  status: string;
  artifact_path: string | null;
  error: string | null;
  statistics: Record<string, unknown> | null;
  created_at: string;
  completed_at: string | null;
};

export default function Tokenizer() {
  const overview = usePolling<OverviewResponse>(() => api.get("/api/tokenizer"), 20000);

  return (
    <div className="space-y-5">
      <Notice tone="neutral" title="Tokenizer is never replaced automatically">
        Candidate vocabularies are trained and measured as experiments. Approving a candidate records the
        approval for explicit use; it does not change the active tokenizer used by training.
      </Notice>

      <ErrorNote message={overview.error} />
      {!overview.data ? (
        <p className="text-xs text-mute">Loading tokenizer…</p>
      ) : (
        <div className="grid gap-5 xl:grid-cols-3">
          <Card
            title="Active tokenizer"
            subtitle={<span className="mono">{overview.data.active_artifact}</span>}
            className="xl:col-span-2"
            actions={<Badge tone={overview.data.is_active ? "ok" : "warn"}>{overview.data.is_active ? "active" : "candidate"}</Badge>}
          >
            <div className="space-y-4">
              <div className="grid gap-4 sm:grid-cols-3">
                <Stat label="Vocabulary" value={compact(overview.data.vocab_size)} />
                <Stat label="Algorithm" value={String(overview.data.config.algorithm ?? "—")} />
                <Stat label="Version" value={String(overview.data.config.version ?? "—")} />
              </div>
              <KeyValue
                rows={[
                  ["Artifact path", <span className="mono break-all">{overview.data.artifact_path}</span>],
                  ["Artifact id", <span className="mono">{overview.data.artifact_id.slice(0, 16)}</span>],
                  ["min frequency", String(overview.data.config.min_frequency ?? "—")],
                  ["normalization", String(overview.data.config.normalization ?? "—")],
                ]}
              />
              <div>
                <p className="label">Special tokens</p>
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(overview.data.special_token_ids).map(([token, id]) => (
                    <span key={token} className="rounded-md border border-edge/60 bg-ink/60 px-2 py-1 text-[11px]">
                      <span className="mono text-ice">{token}</span>
                      <span className="mono ml-1.5 text-mute">{id}</span>
                    </span>
                  ))}
                </div>
              </div>
              <details>
                <summary className="cursor-pointer text-xs text-mute hover:text-slate-200">Raw config</summary>
                <div className="mt-2">
                  <JsonBlock value={overview.data.config} maxHeight={220} />
                </div>
              </details>
            </div>
          </Card>

          <PreviewCard />
        </div>
      )}

      <DatasetMeasurement />
      <Candidates />
    </div>
  );
}

function PreviewCard() {
  const [text, setText] = useState("def add(a, b):\n    \"\"\"Return the sum.\"\"\"\n    return a + b\n");
  const [result, setResult] = useState<PreviewResponse | null>(null);
  const action = useAsyncAction();

  const preview = async () => {
    const payload = await action.run(() => api.post<PreviewResponse>("/api/tokenizer/preview", { text }));
    if (payload) setResult(payload);
  };

  return (
    <Card title="Tokenization preview" subtitle="Round-trip fidelity is checked on the exact input.">
      <div className="space-y-3">
        <textarea
          className="input min-h-28 font-mono text-xs"
          value={text}
          onChange={(event) => setText(event.target.value)}
        />
        <button className="btn-primary" onClick={preview} disabled={action.busy}>
          {action.busy ? "Tokenizing…" : "Preview"}
        </button>
        <ErrorNote message={action.error} />
        {result && (
          <div className="space-y-3">
            <div className="grid grid-cols-3 gap-2 text-center">
              {[
                ["Tokens", result.tokens],
                ["Content", result.content_tokens],
                ["Chars / token", result.chars_per_token],
              ].map(([label, value]) => (
                <div key={String(label)} className="rounded-lg border border-edge/50 bg-ink/40 p-2">
                  <p className="text-[10px] uppercase tracking-wider text-mute">{label}</p>
                  <p className="mono text-sm text-slate-200">{String(value)}</p>
                </div>
              ))}
            </div>
            <div className="flex flex-wrap items-center gap-2 text-[11px]">
              <Badge tone={result.round_trip_exact ? "ok" : "bad"}>
                {result.round_trip_exact ? "round-trip exact" : "round-trip mismatch"}
              </Badge>
              <Badge tone={result.unknown_tokens.length === 0 ? "ok" : "warn"}>
                {result.unknown_tokens.length} unknown
              </Badge>
            </div>
            <div>
              <p className="label">Token strings</p>
              <div className="flex max-h-28 flex-wrap gap-1 overflow-auto rounded-lg border border-edge/50 bg-void/50 p-2">
                {result.token_strings.slice(0, 300).map((token, index) => (
                  <span key={`${token}-${index}`} className="mono rounded bg-ink px-1.5 py-0.5 text-[10px] text-slate-300">
                    {token.replace(/ /g, "␠").replace(/\n/g, "⏎")}
                  </span>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </Card>
  );
}

function DatasetMeasurement() {
  const [datasetId, setDatasetId] = useState("");
  const datasets = usePolling<{ items: DatasetRow[] }>(() => api.get("/api/datasets?limit=100"), 20000);
  const report = usePolling<DatasetReport>(
    () => (datasetId ? api.get(`/api/tokenizer/dataset/${datasetId}`) : Promise.resolve(null as never)),
    0,
    [datasetId],
    Boolean(datasetId),
  );

  return (
    <Card
      title="Dataset token analysis"
      subtitle="Sequence lengths, context fit, and unknown-token pressure for a built dataset."
      actions={
        <select className="input !w-72" value={datasetId} onChange={(event) => setDatasetId(event.target.value)}>
          <option value="">Select a dataset</option>
          {(datasets.data?.items ?? []).map((dataset) => (
            <option key={dataset.id} value={dataset.id}>
              {dataset.name} v{dataset.version} · {dataset.status}
            </option>
          ))}
        </select>
      }
    >
      <ErrorNote message={datasets.error ?? report.error} />
      {!datasetId ? (
        <EmptyState title="Choose a dataset" hint="Analysis uses the dataset's processed records and the active tokenizer." />
      ) : !report.data ? (
        <p className="text-xs text-mute">Measuring…</p>
      ) : (
        <div className="space-y-4">
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <Stat label="Samples" value={compact(report.data.samples)} />
            <Stat label="Tokens" value={compact(report.data.tokens)} />
            <Stat label="Mean length" value={report.data.sequence_length.mean.toFixed(1)} hint={`p99 ${report.data.sequence_length.p99}`} />
            <Stat
              label="Unknown rate"
              value={percent(report.data.unknown_token_rate * 100, 3)}
              hint={`${compact(report.data.unknown_tokens)} unknown tokens`}
              tone={report.data.unknown_token_rate > 0.05 ? "warn" : "ok"}
            />
          </div>
          <div className="grid gap-4 lg:grid-cols-2">
            <div className="rounded-xl border border-edge/60 bg-ink/40 p-4">
              <p className="mb-2 text-xs font-semibold text-slate-200">Context fit (cumulative)</p>
              <div className="space-y-2">
                {Object.entries(report.data.context_distribution).map(([limit, entry]) => (
                  <div key={limit} className="grid grid-cols-[70px_1fr_60px] items-center gap-2">
                    <span className="mono text-[11px] text-mute">{limit}</span>
                    <div className="h-1.5 overflow-hidden rounded-full bg-void ring-1 ring-inset ring-edge/50">
                      <div className="h-full rounded-full bg-gradient-to-r from-ice/60 to-lavender/60" style={{ width: `${entry.percent}%` }} />
                    </div>
                    <span className="mono text-right text-[11px] text-mute">{entry.percent.toFixed(0)}%</span>
                  </div>
                ))}
              </div>
              <p className="mt-2 text-[10px] text-mute">
                Each bar shows the share of samples that fit within that context length.
              </p>
            </div>
            <div className="rounded-xl border border-edge/60 bg-ink/40 p-4">
              <p className="mb-2 text-xs font-semibold text-slate-200">Length distribution</p>
              <KeyValue
                rows={[
                  ["min", report.data.sequence_length.min],
                  ["median", report.data.sequence_length.median],
                  ["p90", report.data.sequence_length.p90],
                  ["max", report.data.sequence_length.max],
                  ["chars / token", report.data.chars_per_token],
                  ["vocab", report.data.vocab_size],
                ]}
              />
            </div>
          </div>
        </div>
      )}
    </Card>
  );
}

const CANDIDATE_VOCABS = [8192, 16384, 24576, 32768];

function Candidates() {
  const [vocab, setVocab] = useState(16384);
  const [datasetId, setDatasetId] = useState("");
  const [reference, setReference] = useState("");
  const [approving, setApproving] = useState<string | null>(null);
  const action = useAsyncAction();
  const datasets = usePolling<{ items: DatasetRow[] }>(() => api.get("/api/datasets?limit=100"), 20000);
  const candidates = usePolling<{ items: Candidate[]; note: string }>(() => api.get("/api/tokenizer/candidates"), 4000);

  const create = async () => {
    const result = await action.run(
      () => api.post<{ candidate: Candidate; job_id: string }>("/api/tokenizer/candidates", { vocab_size: vocab, dataset_id: datasetId }),
      "Candidate experiment queued.",
    );
    if (result) candidates.reload();
  };

  const approve = async (candidateId: string) => {
    const result = await action.run(
      () => api.post(`/api/tokenizer/candidates/${candidateId}/approve`, { reference }),
      "Candidate approved for explicit use (active tokenizer unchanged).",
    );
    if (result) {
      setApproving(null);
      setReference("");
      candidates.reload();
    }
  };

  return (
    <Card
      title="Vocabulary experiments"
      subtitle="Train candidate tokenizers on a dataset and compare token counts against the baseline. The active tokenizer is never replaced automatically."
      actions={<button className="btn-ghost" onClick={() => candidates.reload()}>Refresh</button>}
    >
      <div className="space-y-4">
        <div className="grid gap-3 md:grid-cols-[160px_1fr_auto] md:items-end">
          <Field label="Candidate vocabulary">
            <select className="input" value={vocab} onChange={(event) => setVocab(Number(event.target.value))}>
              {CANDIDATE_VOCABS.map((size) => (
                <option key={size} value={size}>{size.toLocaleString()}</option>
              ))}
            </select>
          </Field>
          <Field label="Training dataset">
            <select className="input" value={datasetId} onChange={(event) => setDatasetId(event.target.value)}>
              <option value="">Select a dataset</option>
              {(datasets.data?.items ?? []).map((dataset) => (
                <option key={dataset.id} value={dataset.id}>
                  {dataset.name} v{dataset.version} · {dataset.records} records
                </option>
              ))}
            </select>
          </Field>
          <button className="btn-primary" onClick={create} disabled={action.busy || !datasetId}>
            Queue experiment
          </button>
        </div>
        <ErrorNote message={action.error} />
        {action.message && <Notice tone="ok">{action.message}</Notice>}

        {candidates.data && candidates.data.items.length === 0 ? (
          <EmptyState title="No candidates yet" hint="Run an experiment to compare vocabulary sizes for this dataset." />
        ) : (
          <div className="space-y-2">
            {(candidates.data?.items ?? []).map((candidate) => {
              const stats = (candidate.statistics ?? {}) as Record<string, unknown>;
              const tokensVsBaseline = typeof stats.tokens_vs_baseline === "number" ? stats.tokens_vs_baseline : null;
              return (
                <div key={candidate.id} className="rounded-xl border border-edge/60 bg-ink/40 p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Badge tone={statusTone(candidate.status)}>{titleCase(candidate.status)}</Badge>
                      <span className="text-xs font-medium text-slate-200">vocab {candidate.vocab_size.toLocaleString()}</span>
                      <span className="mono text-[10px] text-mute">{dateTime(candidate.created_at)}</span>
                    </div>
                    <div className="flex items-center gap-2">
                      {tokensVsBaseline !== null && (
                        <Badge tone={tokensVsBaseline >= 0 ? "warn" : "ok"}>
                          {tokensVsBaseline >= 0 ? "+" : ""}{tokensVsBaseline.toFixed(2)}% tokens vs baseline
                        </Badge>
                      )}
                      {candidate.status === "ready" && (
                        <button className="btn-ghost" onClick={() => setApproving(candidate.id)}>
                          Approve for explicit use
                        </button>
                      )}
                    </div>
                  </div>
                  {candidate.error && <p className="mt-1 text-[11px] text-rose-300">{candidate.error}</p>}
                  {candidate.status === "training" && <div className="mt-2"><ProgressBar value={60} tone="warn" /></div>}
                  {approving === candidate.id && (
                    <div className="mt-3 grid gap-2 sm:grid-cols-[1fr_auto]">
                      <input
                        className="input"
                        placeholder="Owner approval reference"
                        value={reference}
                        onChange={(event) => setReference(event.target.value)}
                      />
                      <div className="flex gap-2">
                        <button className="btn-primary" onClick={() => approve(candidate.id)} disabled={!reference.trim() || action.busy}>
                          Record approval
                        </button>
                        <button className="btn-ghost" onClick={() => setApproving(null)}>
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
        <p className="text-[11px] text-mute">{candidates.data?.note ?? ""}</p>
      </div>
    </Card>
  );
}
