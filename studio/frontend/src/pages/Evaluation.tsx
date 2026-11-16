import { useEffect, useMemo, useState } from "react";
import { api } from "../lib/api";
import { useAsyncAction, usePolling } from "../lib/usePolling";
import { dateTime, percent, relative, statusTone, titleCase } from "../lib/format";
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
  Stat,
} from "../components/ui";

type FixtureSet = { name: string; file: string; fixtures: number; sha256: string };
type Category = { id: string; measured: boolean; note: string };
type Thresholds = {
  max_loss_regression: number;
  min_syntax_rate: number;
  min_exact_match_rate: number;
  loss_ok: boolean;
  loss_detail: string;
  syntax_ok: boolean;
  syntax_detail: string;
  passed: boolean;
};

type EvaluationRow = {
  id: string;
  checkpoint_id: string;
  checkpoint_path: string;
  fixture_set: string;
  status: string;
  owner_approved: boolean;
  baseline_evaluation_id: string | null;
  baseline_delta?: Record<string, number | null> | null;
  validation_loss: number | null;
  exact_match_rate: number | null;
  syntax_rate: number | null;
  passed?: boolean | null;
  thresholds?: Thresholds | null;
  contamination?: Record<string, unknown> | null;
  created_at: string;
  completed_at: string | null;
  error: string | null;
};

type CategoryResult = {
  fixtures: number;
  mean_loss: number | null;
  exact_match_rate: number | null;
  prefix_match_rate: number | null;
  syntax_rate: number | null;
};

type FixtureResult = {
  id: string;
  category: string;
  language: string;
  error?: string;
  prompt_tokens?: number;
  generated_text?: string;
  completion?: string;
  expected?: string;
  exact_match?: boolean;
  prefix_match?: boolean;
  syntax_valid?: boolean | null;
  executed?: boolean;
  loss?: number | null;
  perplexity?: number | null;
};

type EvaluationDetail = EvaluationRow & {
  results: {
    fixtures_total?: number;
    fixture_set_sha256?: string;
    validation_loss?: number | null;
    perplexity?: number | null;
    exact_match_rate?: number | null;
    prefix_match_rate?: number | null;
    syntax_rate?: number | null;
    unit_test_pass_rate?: number | null;
    unit_test_pass_rate_reason?: string;
    categories?: Record<string, CategoryResult>;
    baseline?: Record<string, unknown> | null;
    execution?: { executed: boolean; note: string };
    fixtures?: FixtureResult[];
    duration_seconds?: number;
    device?: string;
    [key: string]: unknown;
  };
};

type CheckpointRow = {
  id: string;
  run_id: string | null;
  path: string;
  step: number;
  verified: boolean;
  promoted: boolean;
  created_at: string;
};

const ACTIVE = new Set(["queued", "running"]);

export default function Evaluation() {
  const fixtures = usePolling<{ items: FixtureSet[] }>(() => api.get("/api/evaluation/fixtures"), 0);
  const categories = usePolling<{ items: Category[] }>(() => api.get("/api/evaluation/categories"), 0);
  const checkpoints = usePolling<{ items: CheckpointRow[] }>(() => api.get("/api/checkpoints"), 15000);
  const evaluations = usePolling<{ items: EvaluationRow[] }>(() => api.get("/api/evaluation"), 5000);
  const [selected, setSelected] = useState<string | null>(null);

  const checkpointLabel = useMemo(() => {
    const map = new Map<string, CheckpointRow>();
    for (const checkpoint of checkpoints.data?.items ?? []) map.set(checkpoint.id, checkpoint);
    return map;
  }, [checkpoints.data]);

  return (
    <div className="space-y-5">
      <Notice tone="warn" title="Fixed evaluation sets only">
        Evaluations run on frozen fixture files that are never part of training. No generated code is
        executed: unit-test pass rate is reported as not executed because no isolated sandbox is
        implemented. Passing thresholds does not promote a checkpoint — the owner must approve the
        evaluation first.
      </Notice>

      <div className="grid gap-5 xl:grid-cols-3">
        <Card title="Fixture sets" subtitle="Read-only files from the configured evaluation directory.">
          <ErrorNote message={fixtures.error} />
          {!fixtures.data ? (
            <p className="text-xs text-mute">Loading fixture sets…</p>
          ) : fixtures.data.items.length === 0 ? (
            <EmptyState title="No fixture sets found" hint="Add JSONL fixture files to studio/eval/fixtures." />
          ) : (
            <div className="space-y-3">
              {fixtures.data.items.map((fixture) => (
                <div key={fixture.name} className="rounded-lg border border-edge/60 bg-ink/40 p-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="mono text-xs text-slate-200">{fixture.name}</span>
                    <Badge tone="info">{fixture.fixtures} fixtures</Badge>
                  </div>
                  <p className="mono mt-1 truncate text-[10px] text-mute" title={fixture.sha256}>
                    sha256 {fixture.sha256.slice(0, 20)}…
                  </p>
                </div>
              ))}
            </div>
          )}
        </Card>

        <Card title="Evaluation categories" subtitle="What the harness measures for each category." className="xl:col-span-2">
          <ErrorNote message={categories.error} />
          {!categories.data ? (
            <p className="text-xs text-mute">Loading categories…</p>
          ) : (
            <div className="grid gap-2 sm:grid-cols-2">
              {categories.data.items.map((category) => (
                <div key={category.id} className="rounded-lg border border-edge/60 bg-ink/40 p-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium text-slate-200">{titleCase(category.id)}</span>
                    <Badge tone={category.measured ? "ok" : "neutral"}>
                      {category.measured ? "measured" : "not executed"}
                    </Badge>
                  </div>
                  <p className="mt-1 text-[10px] leading-relaxed text-mute">{category.note}</p>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>

      <CreateEvaluation
        fixtureSets={fixtures.data?.items ?? []}
        checkpoints={checkpoints.data?.items ?? []}
        evaluations={evaluations.data?.items ?? []}
        onCreated={(id) => {
          evaluations.reload();
          setSelected(id);
        }}
      />

      <Card
        title="Evaluations"
        subtitle="Loss, exact/prefix match, and Python syntax checks. Owner approval requires passing thresholds."
        actions={
          <button className="btn-ghost" onClick={() => evaluations.reload()}>
            Refresh
          </button>
        }
        padded={false}
      >
        <div className="p-5">
          <ErrorNote message={evaluations.error} />
          {!evaluations.data ? (
            <p className="text-xs text-mute">Loading evaluations…</p>
          ) : evaluations.data.items.length === 0 ? (
            <EmptyState title="No evaluations yet" hint="Verify a checkpoint, then run an evaluation on a fixed fixture set." />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead>
                  <tr className="border-b border-edge/60">
                    <th className="th">Checkpoint</th>
                    <th className="th">Fixtures</th>
                    <th className="th">Status</th>
                    <th className="th">Val loss</th>
                    <th className="th">Exact</th>
                    <th className="th">Syntax</th>
                    <th className="th">Thresholds</th>
                    <th className="th">Owner</th>
                    <th className="th">Created</th>
                  </tr>
                </thead>
                <tbody>
                  {evaluations.data.items.map((evaluation) => {
                    const checkpoint = checkpointLabel.get(evaluation.checkpoint_id);
                    const passed = evaluation.thresholds?.passed ?? evaluation.passed;
                    return (
                      <tr
                        key={evaluation.id}
                        className="cursor-pointer border-b border-edge/30 transition last:border-0 hover:bg-white/[0.02]"
                        onClick={() => setSelected(evaluation.id)}
                      >
                        <td className="td">
                          <p className="mono text-xs text-slate-200">
                            step {checkpoint?.step ?? "?"}
                          </p>
                          <p className="mono max-w-[260px] truncate text-[10px] text-mute" title={evaluation.checkpoint_path}>
                            {evaluation.checkpoint_path}
                          </p>
                        </td>
                        <td className="td mono text-xs">{evaluation.fixture_set}</td>
                        <td className="td">
                          <Badge tone={statusTone(evaluation.status)}>{titleCase(evaluation.status)}</Badge>
                        </td>
                        <td className="td mono">{evaluation.validation_loss?.toFixed(4) ?? "—"}</td>
                        <td className="td mono">{evaluation.exact_match_rate != null ? percent(evaluation.exact_match_rate * 100, 1) : "—"}</td>
                        <td className="td mono">{evaluation.syntax_rate != null ? percent(evaluation.syntax_rate * 100, 1) : "—"}</td>
                        <td className="td">
                          {passed != null ? (
                            <Badge tone={passed ? "ok" : "bad"}>
                              {passed ? "passed" : "below"}
                            </Badge>
                          ) : (
                            <span className="text-xs text-mute">—</span>
                          )}
                        </td>
                        <td className="td">
                          <Badge tone={evaluation.owner_approved ? "ok" : "neutral"}>
                            {evaluation.owner_approved ? "approved" : "not approved"}
                          </Badge>
                        </td>
                        <td className="td text-xs text-mute">{relative(evaluation.created_at)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </Card>

      {selected && (
        <EvaluationModal
          evaluationId={selected}
          checkpoint={checkpointLabel.get(evaluations.data?.items.find((row) => row.id === selected)?.checkpoint_id ?? "") ?? null}
          onClose={() => setSelected(null)}
          onChanged={() => evaluations.reload()}
        />
      )}
    </div>
  );
}

function CreateEvaluation({
  fixtureSets,
  checkpoints,
  evaluations,
  onCreated,
}: {
  fixtureSets: FixtureSet[];
  checkpoints: CheckpointRow[];
  evaluations: EvaluationRow[];
  onCreated: (id: string) => void;
}) {
  const verified = checkpoints.filter((checkpoint) => checkpoint.verified);
  const completed = evaluations.filter((evaluation) => evaluation.status === "completed");
  const [checkpointId, setCheckpointId] = useState("");
  const [fixtureSet, setFixtureSet] = useState("core_v1");
  const [baseline, setBaseline] = useState("");
  const [tokenizer, setTokenizer] = useState("");
  const action = useAsyncAction();

  useEffect(() => {
    if (!checkpointId && verified.length > 0) setCheckpointId(verified[0].id);
  }, [verified, checkpointId]);

  useEffect(() => {
    if (fixtureSets.length > 0 && !fixtureSets.some((item) => item.name === fixtureSet)) {
      setFixtureSet(fixtureSets[0].name);
    }
  }, [fixtureSets, fixtureSet]);

  const create = async () => {
    const result = await action.run(
      () =>
        api.post<{ id: string }>("/api/evaluation", {
          checkpoint_id: checkpointId,
          fixture_set: fixtureSet,
          baseline_evaluation_id: baseline || null,
          tokenizer_artifact: tokenizer.trim() || null,
        }),
      "Evaluation queued as a background job.",
    );
    if (result) onCreated(result.id);
  };

  return (
    <Card title="Run evaluation" subtitle="Only verified checkpoints can be evaluated.">
      <div className="grid gap-3 lg:grid-cols-4">
        <Field label="Checkpoint">
          <select className="input" value={checkpointId} onChange={(event) => setCheckpointId(event.target.value)}>
            {verified.length === 0 && <option value="">No verified checkpoints</option>}
            {verified.map((checkpoint) => (
              <option key={checkpoint.id} value={checkpoint.id}>
                step {checkpoint.step} · {checkpoint.path.split(/[\\/]/).slice(-2).join("/")}
              </option>
            ))}
          </select>
        </Field>
        <Field label="Fixture set">
          <select className="input" value={fixtureSet} onChange={(event) => setFixtureSet(event.target.value)}>
            {fixtureSets.map((fixture) => (
              <option key={fixture.name} value={fixture.name}>
                {fixture.name} ({fixture.fixtures})
              </option>
            ))}
          </select>
        </Field>
        <Field label="Baseline (optional)" hint="Compared for loss regression.">
          <select className="input" value={baseline} onChange={(event) => setBaseline(event.target.value)}>
            <option value="">None</option>
            {completed.map((evaluation) => (
              <option key={evaluation.id} value={evaluation.id}>
                {evaluation.fixture_set} · loss {evaluation.validation_loss?.toFixed(4) ?? "—"}
              </option>
            ))}
          </select>
        </Field>
        <Field label="Tokenizer artifact (optional)" hint="Defaults to the run's tokenizer.">
          <input className="input" value={tokenizer} onChange={(event) => setTokenizer(event.target.value)} placeholder="auto" />
        </Field>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-3">
        <button className="btn-primary" onClick={create} disabled={action.busy || !checkpointId || !fixtureSet}>
          {action.busy ? "Queueing…" : "Queue evaluation"}
        </button>
        <span className="text-[11px] text-mute">Evaluation never modifies the checkpoint or tokenizer.</span>
      </div>
      <div className="mt-3">
        <ErrorNote message={action.error} />
        {action.message && <Notice tone="ok">{action.message}</Notice>}
      </div>
    </Card>
  );
}

function EvaluationModal({
  evaluationId,
  checkpoint,
  onClose,
  onChanged,
}: {
  evaluationId: string;
  checkpoint: CheckpointRow | null;
  onClose: () => void;
  onChanged: () => void;
}) {
  const [reference, setReference] = useState("");
  const action = useAsyncAction();
  const initial = usePolling<EvaluationDetail>(() => api.get(`/api/evaluation/${evaluationId}`), 0);
  const live = initial.data ? ACTIVE.has(initial.data.status) : true;
  const poll = usePolling<EvaluationDetail>(
    () => api.get(`/api/evaluation/${evaluationId}`),
    3000,
    [evaluationId],
    live,
  );
  const detail = poll.data ?? initial.data;
  const results = detail?.results ?? {};
  const thresholds = detail?.thresholds ?? null;
  const fixtures = results.fixtures ?? [];
  const categoryEntries = Object.entries(results.categories ?? {});
  const contamination = detail?.contamination;

  const approve = async () => {
    const result = await action.run(
      () =>
        api.post(`/api/evaluation/${evaluationId}/approve`, {
          reference,
          note: "Approved from the studio evaluation view",
        }),
      "Evaluation approved by owner.",
    );
    if (result) {
      setReference("");
      initial.reload();
      poll.reload();
      onChanged();
    }
  };

  return (
    <Modal
      open
      wide
      onClose={onClose}
      title={`Evaluation ${detail ? detail.fixture_set : ""}`}
      subtitle={<span className="mono">{evaluationId}</span>}
    >
      <ErrorNote message={poll.error ?? initial.error ?? action.error} />
      {action.message && <Notice tone="ok">{action.message}</Notice>}
      {!detail ? (
        <p className="text-xs text-mute">Loading evaluation…</p>
      ) : (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={statusTone(detail.status)}>{titleCase(detail.status)}</Badge>
            {thresholds && (
              <Badge tone={thresholds.passed ? "ok" : "bad"}>
                thresholds {thresholds.passed ? "passed" : "not passed"}
              </Badge>
            )}
            <Badge tone={detail.owner_approved ? "ok" : "neutral"}>
              {detail.owner_approved ? "owner approved" : "owner approval pending"}
            </Badge>
            <span className="text-[11px] text-mute">
              {checkpoint ? `checkpoint step ${checkpoint.step}` : detail.checkpoint_id}
            </span>
            <span className="mono text-[10px] text-mute">
              {detail.completed_at ? `completed ${dateTime(detail.completed_at)}` : `queued ${relative(detail.created_at)}`}
            </span>
          </div>

          {detail.error && <Notice tone="bad" title="Evaluation error">{detail.error}</Notice>}

          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <Stat label="Validation loss" value={detail.validation_loss?.toFixed(4) ?? "—"} hint={`perplexity ${results.perplexity ?? "—"}`} />
            <Stat label="Exact match" value={detail.exact_match_rate != null ? percent(detail.exact_match_rate * 100, 1) : "—"} hint={`prefix ${results.prefix_match_rate != null ? percent(results.prefix_match_rate * 100, 1) : "—"}`} />
            <Stat label="Syntax valid" value={detail.syntax_rate != null ? percent(detail.syntax_rate * 100, 1) : "—"} hint="Python AST parse" />
            <Stat label="Fixtures" value={results.fixtures_total ?? 0} hint={`${results.device ?? "device"} · ${results.duration_seconds ?? "—"}s`} />
          </div>

          <div className="rounded-xl border border-edge/60 bg-ink/40 p-3">
            <p className="mb-2 text-xs font-semibold text-slate-200">Thresholds</p>
            {!thresholds ? (
              <p className="text-[11px] text-mute">Thresholds are recorded when the job completes.</p>
            ) : (
              <KeyValue
                rows={[
                  ["Loss check", thresholds.loss_detail],
                  ["Max loss regression", `${(thresholds.max_loss_regression * 100).toFixed(1)}%`],
                  ["Syntax check", thresholds.syntax_detail],
                  ["Minimum syntax rate", percent(thresholds.min_syntax_rate * 100, 0)],
                  ["Passed", <Badge tone={thresholds.passed ? "ok" : "bad"}>{thresholds.passed ? "yes" : "no"}</Badge>],
                ]}
              />
            )}
            {detail.baseline_delta && (
              <div className="mt-3">
                <p className="mb-1 text-[11px] font-semibold text-slate-300">Delta vs baseline</p>
                <JsonBlock value={detail.baseline_delta} maxHeight={120} />
              </div>
            )}
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <div className="rounded-xl border border-edge/60 bg-ink/40 p-3">
              <p className="mb-2 text-xs font-semibold text-slate-200">Contamination check</p>
              {!contamination ? (
                <p className="text-[11px] text-mute">Not recorded.</p>
              ) : (
                <JsonBlock value={contamination} maxHeight={140} />
              )}
              <p className="mt-2 text-[10px] text-mute">
                Compares fixture hashes against the training dataset's processed samples.
              </p>
            </div>
            <div className="rounded-xl border border-edge/60 bg-ink/40 p-3">
              <p className="mb-2 text-xs font-semibold text-slate-200">Execution policy</p>
              <p className="text-[11px] leading-relaxed text-amber-200">
                {results.execution?.note ?? "No generated code was executed."}
              </p>
              <p className="mt-2 text-[11px] leading-relaxed text-mute">
                Unit-test pass rate: {results.unit_test_pass_rate_reason ?? "not measured"}
              </p>
            </div>
          </div>

          <div className="rounded-xl border border-edge/60 bg-ink/40 p-3">
            <p className="mb-2 text-xs font-semibold text-slate-200">Per-category results</p>
            {categoryEntries.length === 0 ? (
              <p className="text-[11px] text-mute">No category data yet.</p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full">
                  <thead>
                    <tr className="border-b border-edge/50">
                      <th className="th">Category</th>
                      <th className="th">Fixtures</th>
                      <th className="th">Mean loss</th>
                      <th className="th">Exact</th>
                      <th className="th">Prefix</th>
                      <th className="th">Syntax</th>
                    </tr>
                  </thead>
                  <tbody>
                    {categoryEntries.map(([category, values]) => (
                      <tr key={category} className="border-b border-edge/30 last:border-0">
                        <td className="td text-xs">{titleCase(category)}</td>
                        <td className="td mono">{values.fixtures}</td>
                        <td className="td mono">{values.mean_loss?.toFixed(4) ?? "—"}</td>
                        <td className="td mono">{values.exact_match_rate != null ? percent(values.exact_match_rate * 100, 1) : "—"}</td>
                        <td className="td mono">{values.prefix_match_rate != null ? percent(values.prefix_match_rate * 100, 1) : "—"}</td>
                        <td className="td mono">{values.syntax_rate != null ? percent(values.syntax_rate * 100, 1) : "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="rounded-xl border border-edge/60 bg-ink/40 p-3">
            <p className="mb-2 text-xs font-semibold text-slate-200">Fixture predictions</p>
            {fixtures.length === 0 ? (
              <p className="text-[11px] text-mute">No per-fixture results yet.</p>
            ) : (
              <div className="max-h-80 space-y-2 overflow-auto pr-1">
                {fixtures.map((fixture) => (
                  <details key={fixture.id} className="rounded-lg border border-edge/50 bg-void/40 p-2">
                    <summary className="cursor-pointer text-[11px] text-slate-300">
                      <span className="mono">{fixture.id}</span> · {titleCase(fixture.category)}
                      <span className="ml-2 text-mute">
                        {fixture.error
                          ? fixture.error
                          : [
                              fixture.exact_match ? "exact" : null,
                              fixture.prefix_match ? "prefix" : null,
                              fixture.syntax_valid === true ? "syntax ok" : fixture.syntax_valid === false ? "syntax bad" : null,
                              fixture.loss != null ? `loss ${fixture.loss.toFixed(3)}` : null,
                            ]
                              .filter(Boolean)
                              .join(" · ") || "evaluated"}
                      </span>
                    </summary>
                    <div className="mt-2 space-y-1.5 text-[10px]">
                      {fixture.expected !== undefined && (
                        <p className="mono whitespace-pre-wrap text-emerald-200/80">expected: {fixture.expected || "(empty)"}</p>
                      )}
                      {fixture.generated_text !== undefined && (
                        <p className="mono max-h-24 overflow-auto whitespace-pre-wrap text-slate-300">generated: {fixture.generated_text}</p>
                      )}
                      {fixture.error && <p className="text-rose-300">error: {fixture.error}</p>}
                    </div>
                  </details>
                ))}
              </div>
            )}
          </div>

          <div className="rounded-xl border border-edge/60 bg-ink/40 p-3">
            <p className="mb-2 text-xs font-semibold text-slate-200">Owner approval</p>
            {detail.owner_approved ? (
              <Notice tone="ok">This evaluation was approved by the owner. It can support checkpoint promotion in the Checkpoints page.</Notice>
            ) : !thresholds?.passed ? (
              <Notice tone="warn">
                Approval is blocked until the evaluation completes and passes its measured thresholds.
                Approval cannot override measured results.
              </Notice>
            ) : (
              <div className="grid gap-2 sm:grid-cols-[1fr_auto]">
                <input
                  className="input"
                  placeholder="Owner approval reference"
                  value={reference}
                  onChange={(event) => setReference(event.target.value)}
                />
                <button className="btn-primary" onClick={approve} disabled={action.busy || !reference.trim()}>
                  Approve evaluation
                </button>
              </div>
            )}
          </div>

          <details className="rounded-xl border border-edge/60 bg-ink/40 p-3">
            <summary className="cursor-pointer text-xs font-semibold text-slate-200">Raw results</summary>
            <div className="mt-2">
              <JsonBlock value={detail.results} maxHeight={320} />
            </div>
          </details>
        </div>
      )}
    </Modal>
  );
}
