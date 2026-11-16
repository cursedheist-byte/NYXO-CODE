import { useEffect, useMemo, useState } from "react";
import { api } from "../lib/api";
import { useAsyncAction, usePolling } from "../lib/usePolling";
import { compact, duration, percent, relative, statusTone, titleCase } from "../lib/format";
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
  Stat,
} from "../components/ui";

type Hardware = {
  gpu: { available: boolean; name: string | null; utilization_percent: number | null; memory_used_mb: number | null; memory_total_mb: number | null; temperature_c: number | null };
  cpu: { utilization_percent: number | null; logical_cores: number | null };
  ram: { percent: number; used_mb: number; total_mb: number; threshold_percent: number };
  disk: { free_gb: number; total_gb: number; minimum_free_gb: number };
  safety: { safe: boolean; reasons: string[] };
};

type ModelRow = { file: string; path: string; name?: string; config?: Record<string, unknown>; error?: string };
type Objective = { id: string; description: string; blocked: boolean };
type DatasetRow = { id: string; name: string; label: string; version: number; status: string; records: number; tokens: number; splits: { train: number; validation: number; test: number } };

type Preflight = {
  ready: boolean;
  errors: string[];
  warnings: string[];
  config_hash: string;
  objective: { id: string; description: string };
  dataset: {
    label: string;
    status: string;
    records: number;
    tokens: number;
    splits: { train: number; validation: number; test: number };
    content_hash: string | null;
    manifest_hash?: string;
    owner_approval_reference?: string;
    licenses: Array<Record<string, unknown>>;
    sources: Array<Record<string, unknown>>;
  };
  model: { path: string; parameter_count: number; initialization: string; pretrained_weights: boolean; resolved_config: Record<string, unknown> };
  tokenizer: { artifact: string; vocab_size: number; version: string; artifact_id: string };
  training: Record<string, unknown>;
  plan: {
    device: string;
    train_samples: number;
    validation_samples: number;
    test_samples: number;
    planned_updates: number;
    dataset_tokens: number;
  };
  resume: Record<string, unknown> | null;
  hardware: Hardware;
};

type Run = {
  id: string;
  name: string;
  objective: string;
  status: string;
  dataset_id: string;
  current_step: number;
  tokens_seen: number;
  latest_loss: number | null;
  latest_val_loss: number | null;
  throughput: number | null;
  started_at: string | null;
  finished_at: string | null;
  stop_reason: string | null;
  error: string | null;
  resume_from: string | null;
};

type RunStatus = {
  run: Run & {
    training_config: Record<string, unknown>;
    approved_by: string | null;
    approved_at: string | null;
    config_hash: string;
    run_dir: string | null;
  };
  planned_updates: number | null;
  eta_seconds: number | null;
  eta_note: string;
  metrics: Array<{ step?: number; loss?: number; train_loss?: number; validation_loss?: number | null; learning_rate?: number; tokens_seen?: number }>;
  validations: Array<Record<string, unknown>>;
  summary: Record<string, unknown> | null;
  checkpoints: Array<{ id: string; path: string; step: number; verified: boolean; promoted: boolean; created_at: string }>;
  hardware: Hardware;
  monitor_interval_seconds: number;
};

const DEFAULT_FORM = {
  name: "studio-run-1",
  objective: "causal_pretraining",
  dataset_id: "",
  model_config_path: "configs/model/phase3_reference.json",
  tokenizer_artifact: "",
  epochs: 1,
  batch_size: 2,
  gradient_accumulation_steps: 1,
  learning_rate: 0.003,
  weight_decay: 0.01,
  max_grad_norm: 1,
  seed: 1337,
  device: "auto",
  checkpoint_interval_steps: 1,
  keep_last_checkpoints: 3,
  scheduler: "linear",
  warmup_steps: 0,
  terminal_logging: false,
};

export default function Training() {
  const hardware = usePolling<Hardware>(() => api.get("/api/training/hardware"), 5000);
  const models = usePolling<{ items: ModelRow[] }>(() => api.get("/api/training/models"), 0);
  const objectives = usePolling<{ items: Objective[] }>(() => api.get("/api/training/objectives"), 0);
  const datasets = usePolling<{ items: DatasetRow[] }>(() => api.get("/api/datasets?limit=200"), 8000);
  const runs = usePolling<{ items: Run[] }>(() => api.get("/api/training/runs"), 4000);
  const [runId, setRunId] = useState<string | null>(null);

  return (
    <div className="space-y-5">
      <Notice tone="warn" title="Approval gate">
        Training never starts automatically after importing a repository or building a dataset. Every run
        requires a fresh preflight, a frozen dataset, an explicit owner reference, and an approval
        confirmation. Only these NYXO checkpoints can be used for continuation, and only when compatible.
      </Notice>

      <div className="grid gap-5 xl:grid-cols-3">
        <HardwareCard hardware={hardware.data} error={hardware.error} />
        <div className="grid gap-4 sm:grid-cols-2 xl:col-span-2">
          <Stat
            label="GPU"
            value={hardware.data?.gpu.available ? (hardware.data.gpu.name ?? "GPU") : "Not detected"}
            hint={
              hardware.data?.gpu.available
                ? `${percent(hardware.data.gpu.utilization_percent, 0)} util · ${compact(hardware.data.gpu.memory_used_mb)} / ${compact(hardware.data.gpu.memory_total_mb)} MB`
                : "CPU device remains available"
            }
            tone={hardware.data?.gpu.available ? "ok" : "neutral"}
          />
          <Stat
            label="RAM"
            value={percent(hardware.data?.ram.percent, 0)}
            hint={`stop threshold ${percent(hardware.data?.ram.threshold_percent, 0)}`}
            tone={hardware.data && hardware.data.ram.percent >= hardware.data.ram.threshold_percent ? "bad" : undefined}
          />
          <Stat
            label="Disk free"
            value={`${hardware.data?.disk.free_gb.toFixed(1) ?? "—"} GB`}
            hint={`floor ${hardware.data?.disk.minimum_free_gb.toFixed(1) ?? "—"} GB`}
            tone={hardware.data && hardware.data.disk.free_gb < hardware.data.disk.minimum_free_gb ? "bad" : "ok"}
          />
          <Stat
            label="Safety gate"
            value={hardware.data?.safety.safe === false ? "Blocked" : "Pass"}
            hint={hardware.data?.safety.reasons.join("; ") || "VRAM, RAM, and disk within configured thresholds"}
            tone={hardware.data?.safety.safe === false ? "bad" : "ok"}
          />
        </div>
      </div>

      <TrainingForm
        models={models.data?.items ?? []}
        objectives={objectives.data?.items ?? []}
        datasets={datasets.data?.items ?? []}
        onStarted={(id) => {
          setRunId(id);
          runs.reload();
        }}
      />

      <Card
        title="Training runs"
        subtitle="Monitoring data comes from NYXO training telemetry; ETA only appears when throughput is reliable."
        actions={
          <button className="btn-ghost" onClick={() => runs.reload()}>
            Refresh
          </button>
        }
        padded={false}
      >
        <div className="p-5">
          <ErrorNote message={runs.error} />
          {!runs.data ? (
            <p className="text-xs text-mute">Loading runs…</p>
          ) : runs.data.items.length === 0 ? (
            <EmptyState title="No training runs yet" hint="Complete the preflight and approval gate above to start the first run." />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead>
                  <tr className="border-b border-edge/60">
                    <th className="th">Run</th>
                    <th className="th">Status</th>
                    <th className="th">Step</th>
                    <th className="th">Loss</th>
                    <th className="th">Val loss</th>
                    <th className="th">Tokens</th>
                    <th className="th">Started</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.data.items.map((run) => (
                    <tr
                      key={run.id}
                      className="cursor-pointer border-b border-edge/30 transition last:border-0 hover:bg-white/[0.02]"
                      onClick={() => setRunId(run.id)}
                    >
                      <td className="td">
                        <p className="font-medium text-slate-100">{run.name}</p>
                        <p className="mono text-[10px] text-mute">{run.objective}</p>
                      </td>
                      <td className="td"><Badge tone={statusTone(run.status)}>{titleCase(run.status)}</Badge></td>
                      <td className="td mono">{run.current_step}</td>
                      <td className="td mono">{run.latest_loss?.toFixed(4) ?? "—"}</td>
                      <td className="td mono">{run.latest_val_loss?.toFixed(4) ?? "—"}</td>
                      <td className="td mono">{compact(run.tokens_seen)}</td>
                      <td className="td text-xs text-mute">{run.started_at ? relative(run.started_at) : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </Card>

      {runId && <RunModal runId={runId} onClose={() => setRunId(null)} />}
    </div>
  );
}

function HardwareCard({ hardware, error }: { hardware: Hardware | null; error: string | null }) {
  return (
    <Card title="Runtime hardware" subtitle="NVML where available; psutil fallback.">
      <ErrorNote message={error} />
      {!hardware ? (
        <p className="text-xs text-mute">Sampling…</p>
      ) : (
        <div className="space-y-3 text-[11px]">
          <div className="flex justify-between text-mute">
            <span>GPU</span>
            <span className="text-slate-200">{hardware.gpu.name ?? "not detected"}</span>
          </div>
          <ProgressBar value={hardware.gpu.memory_total_mb ? ((hardware.gpu.memory_used_mb ?? 0) / hardware.gpu.memory_total_mb) * 100 : 0} />
          <div className="flex justify-between text-mute">
            <span>CPU</span>
            <span className="text-slate-200">{percent(hardware.cpu.utilization_percent, 0)} · {hardware.cpu.logical_cores} threads</span>
          </div>
          <ProgressBar value={hardware.cpu.utilization_percent ?? 0} />
          <div className="flex justify-between text-mute">
            <span>RAM</span>
            <span className="text-slate-200">{hardware.ram.used_mb.toLocaleString()} / {hardware.ram.total_mb.toLocaleString()} MB</span>
          </div>
          <ProgressBar value={hardware.ram.percent} tone={hardware.ram.percent >= hardware.ram.threshold_percent ? "bad" : "info"} />
          <p className={`rounded-lg border px-2 py-1.5 ${hardware.safety.safe ? "border-emerald-400/25 bg-emerald-400/5 text-emerald-200" : "border-rose-500/25 bg-rose-500/5 text-rose-200"}`}>
            {hardware.safety.safe ? "Safe to start" : hardware.safety.reasons.join("; ")}
          </p>
        </div>
      )}
    </Card>
  );
}

function TrainingForm({
  models,
  objectives,
  datasets,
  onStarted,
}: {
  models: ModelRow[];
  objectives: Objective[];
  datasets: DatasetRow[];
  onStarted: (id: string) => void;
}) {
  const [form, setForm] = useState({ ...DEFAULT_FORM });
  const [preflight, setPreflight] = useState<Preflight | null>(null);
  const [approved, setApproved] = useState(false);
  const [reference, setReference] = useState("");
  const action = useAsyncAction();

  useEffect(() => {
    if (!form.dataset_id && datasets.length > 0) {
      const frozen = datasets.find((dataset) => dataset.status === "frozen");
      setForm((current) => ({ ...current, dataset_id: (frozen ?? datasets[0]).id }));
    }
  }, [datasets, form.dataset_id]);

  const payload = useMemo(() => {
    const training: Record<string, unknown> = {
      epochs: form.epochs,
      batch_size: form.batch_size,
      gradient_accumulation_steps: form.gradient_accumulation_steps,
      learning_rate: form.learning_rate,
      weight_decay: form.weight_decay,
      max_grad_norm: form.max_grad_norm,
      seed: form.seed,
      device: form.device,
      checkpoint_interval_steps: form.checkpoint_interval_steps,
      keep_last_checkpoints: form.keep_last_checkpoints,
      scheduler: form.scheduler,
      warmup_steps: form.warmup_steps,
      terminal_logging: form.terminal_logging,
    };
    return {
      name: form.name,
      objective: form.objective,
      dataset_id: form.dataset_id,
      model_config_path: form.model_config_path,
      tokenizer_artifact: form.tokenizer_artifact || null,
      training,
    };
  }, [form]);

  const runPreflight = async () => {
    const result = await action.run(() => api.post<Preflight>("/api/training/preflight", payload));
    if (result) {
      setPreflight(result);
      setApproved(false);
    }
  };

  const createRun = async () => {
    if (!preflight) return;
    const result = await action.run(
      () =>
        api.post<{ run: Run }>("/api/training/runs", {
          ...payload,
          approved: true,
          owner_approval_reference: reference,
          preflight_hash: preflight.config_hash,
        }),
      "Training run queued.",
    );
    if (result) {
      onStarted(result.run.id);
      setApproved(false);
      setReference("");
    }
  };

  const set = <K extends keyof typeof form>(key: K, value: (typeof form)[K]) =>
    setForm((current) => ({ ...current, [key]: value }));

  const blockedDataset = datasets.find((dataset) => dataset.id === form.dataset_id);

  return (
    <div className="grid gap-5 xl:grid-cols-2">
      <Card title="Configure run" subtitle="All Phase 4 fields are exposed; invalid combinations fail preflight.">
        <div className="space-y-4">
          <div className="grid gap-3 sm:grid-cols-2">
            <Field label="Run name">
              <input className="input" value={form.name} onChange={(event) => set("name", event.target.value)} />
            </Field>
            <Field label="Objective">
              <select className="input" value={form.objective} onChange={(event) => set("objective", event.target.value)}>
                {objectives.map((objective) => (
                  <option key={objective.id} value={objective.id} disabled={objective.blocked}>
                    {titleCase(objective.id)}{objective.blocked ? " (blocked)" : ""}
                  </option>
                ))}
              </select>
            </Field>
          </div>
          <p className="-mt-2 text-[11px] text-mute">
            {objectives.find((objective) => objective.id === form.objective)?.description}
          </p>

          <Field label="Frozen dataset" hint="Training requires a frozen dataset. Frozen builds are immutable.">
            <select className="input" value={form.dataset_id} onChange={(event) => set("dataset_id", event.target.value)}>
              {datasets.length === 0 && <option value="">No datasets available</option>}
              {datasets.map((dataset) => (
                <option key={dataset.id} value={dataset.id}>
                  {dataset.name} v{dataset.version} · {dataset.status} · {dataset.records} records
                </option>
              ))}
            </select>
          </Field>
          {blockedDataset && blockedDataset.status !== "frozen" && (
            <Notice tone="warn">This dataset is {blockedDataset.status}. Freeze it on the Datasets page before training.</Notice>
          )}

          <div className="grid gap-3 sm:grid-cols-2">
            <Field label="Model configuration">
              <select className="input" value={form.model_config_path} onChange={(event) => set("model_config_path", event.target.value)}>
                {models.filter((model) => !model.error).map((model) => (
                  <option key={model.path} value={model.path}>
                    {model.file}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Tokenizer artifact (optional)" hint="Defaults to the active tokenizer.">
              <input className="input" value={form.tokenizer_artifact} onChange={(event) => set("tokenizer_artifact", event.target.value)} placeholder="configs/tokenizer/..." />
            </Field>
          </div>

          <div className="grid gap-3 sm:grid-cols-3">
            <Field label="Epochs"><input type="number" min={1} className="input" value={form.epochs} onChange={(event) => set("epochs", Number(event.target.value))} /></Field>
            <Field label="Batch size"><input type="number" min={1} className="input" value={form.batch_size} onChange={(event) => set("batch_size", Number(event.target.value))} /></Field>
            <Field label="Grad accumulation"><input type="number" min={1} className="input" value={form.gradient_accumulation_steps} onChange={(event) => set("gradient_accumulation_steps", Number(event.target.value))} /></Field>
            <Field label="Learning rate"><input type="number" step="0.0001" className="input" value={form.learning_rate} onChange={(event) => set("learning_rate", Number(event.target.value))} /></Field>
            <Field label="Weight decay"><input type="number" step="0.001" className="input" value={form.weight_decay} onChange={(event) => set("weight_decay", Number(event.target.value))} /></Field>
            <Field label="Max grad norm"><input type="number" step="0.1" className="input" value={form.max_grad_norm} onChange={(event) => set("max_grad_norm", Number(event.target.value))} /></Field>
            <Field label="Seed"><input type="number" className="input" value={form.seed} onChange={(event) => set("seed", Number(event.target.value))} /></Field>
            <Field label="Device">
              <select className="input" value={form.device} onChange={(event) => set("device", event.target.value)}>
                <option value="auto">auto</option>
                <option value="cpu">cpu</option>
                <option value="cuda">cuda</option>
              </select>
            </Field>
            <Field label="Scheduler">
              <select className="input" value={form.scheduler} onChange={(event) => set("scheduler", event.target.value)}>
                <option value="linear">linear</option>
                <option value="none">none</option>
              </select>
            </Field>
            <Field label="Checkpoint interval"><input type="number" min={1} className="input" value={form.checkpoint_interval_steps} onChange={(event) => set("checkpoint_interval_steps", Number(event.target.value))} /></Field>
            <Field label="Keep last checkpoints"><input type="number" min={1} className="input" value={form.keep_last_checkpoints} onChange={(event) => set("keep_last_checkpoints", Number(event.target.value))} /></Field>
            <Field label="Warmup steps"><input type="number" min={0} className="input" value={form.warmup_steps} onChange={(event) => set("warmup_steps", Number(event.target.value))} /></Field>
          </div>

          <label className="flex items-center gap-2 text-xs text-slate-300">
            <input type="checkbox" className="accent-sky-400" checked={form.terminal_logging} onChange={(event) => set("terminal_logging", event.target.checked)} />
            Mirror progress to backend console (terminal logging)
          </label>

          <button className="btn-primary" onClick={runPreflight} disabled={action.busy}>
            {action.busy ? "Checking…" : "Run preflight"}
          </button>
          <ErrorNote message={action.error} />
          {action.message && <Notice tone="ok">{action.message}</Notice>}
        </div>
      </Card>

      <Card title="Preflight & approval" subtitle="Preflight never starts training; it only validates and hashes the exact configuration.">
        {!preflight ? (
          <EmptyState title="No preflight yet" hint="Configure the run, then run preflight to review the full plan before approving." />
        ) : (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone={preflight.ready ? "ok" : "bad"}>{preflight.ready ? "ready for approval" : "blocked"}</Badge>
              <Badge tone={preflight.model.pretrained_weights ? "bad" : "ok"}>random initialization</Badge>
              <span className="mono text-[10px] text-mute">hash {preflight.config_hash.slice(0, 16)}</span>
            </div>

            {preflight.errors.length > 0 && (
              <div className="rounded-lg border border-rose-500/30 bg-rose-500/5 p-3 text-[11px] text-rose-200">
                {preflight.errors.map((error) => (
                  <p key={error}>• {error}</p>
                ))}
              </div>
            )}
            {preflight.warnings.length > 0 && (
              <div className="rounded-lg border border-amber-400/25 bg-amber-400/5 p-3 text-[11px] text-amber-200">
                {preflight.warnings.map((warning) => (
                  <p key={warning}>• {warning}</p>
                ))}
              </div>
            )}

            <div className="grid gap-4 sm:grid-cols-2">
              <Stat label="Parameters" value={compact(preflight.model.parameter_count)} hint={preflight.model.initialization} />
              <Stat label="Device" value={preflight.plan.device} hint={`${preflight.tokenizer.vocab_size.toLocaleString()} vocab`} />
              <Stat label="Train / Val / Test" value={`${preflight.plan.train_samples}/${preflight.plan.validation_samples}/${preflight.plan.test_samples}`} hint={`${compact(preflight.plan.dataset_tokens)} tokens`} />
              <Stat label="Planned updates" value={compact(preflight.plan.planned_updates)} hint={`epochs ${String(preflight.training.epochs)}`} />
            </div>

            <div className="rounded-xl border border-edge/60 bg-ink/40 p-3">
              <p className="mb-2 text-xs font-semibold text-slate-200">Dataset provenance</p>
              <KeyValue
                rows={[
                  ["Dataset", preflight.dataset.label],
                  ["Status", titleCase(preflight.dataset.status)],
                  ["Content hash", <span className="mono">{preflight.dataset.content_hash?.slice(0, 12) ?? "—"}</span>],
                  ["Owner reference", String(preflight.dataset.owner_approval_reference ?? "—")],
                  ["Licences", preflight.dataset.licenses.map((license) => String(license.name ?? "unknown")).join(", ") || "—"],
                  ["Sources", preflight.dataset.sources.length],
                ]}
              />
            </div>

            {preflight.resume && (
              <div className="rounded-xl border border-edge/60 bg-ink/40 p-3">
                <p className="mb-2 text-xs font-semibold text-slate-200">Continuation</p>
                <JsonBlock value={preflight.resume} maxHeight={160} />
              </div>
            )}

            <div className="rounded-xl border border-edge/60 bg-ink/40 p-4">
              <p className="mb-2 text-xs font-semibold text-slate-200">Owner approval</p>
              <label className="flex items-start gap-2 text-[11px] text-slate-300">
                <input
                  type="checkbox"
                  className="mt-0.5 accent-sky-400"
                  checked={approved}
                  onChange={(event) => setApproved(event.target.checked)}
                />
                I approve this exact configuration (hash {preflight.config_hash.slice(0, 12)}) to start a
                real training run on this machine.
              </label>
              <div className="mt-2 grid gap-2 sm:grid-cols-[1fr_auto]">
                <input
                  className="input"
                  placeholder="Owner approval reference"
                  value={reference}
                  onChange={(event) => setReference(event.target.value)}
                />
                <button
                  className="btn-primary"
                  disabled={!approved || !reference.trim() || !preflight.ready || action.busy}
                  onClick={createRun}
                >
                  Start approved run
                </button>
              </div>
              {!preflight.ready && (
                <p className="mt-2 text-[11px] text-rose-300">Resolve the preflight errors above before starting.</p>
              )}
            </div>
          </div>
        )}
      </Card>
    </div>
  );
}

function Sparkline({ values }: { values: number[] }) {
  if (values.length < 2) return <p className="text-[11px] text-mute">Not enough metrics yet.</p>;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;
  const points = values
    .map((value, index) => `${(index / (values.length - 1)) * 100},${100 - ((value - min) / range) * 100}`)
    .join(" ");
  return (
    <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="h-28 w-full">
      <polyline
        points={points}
        fill="none"
        stroke="rgb(125 211 252 / 0.8)"
        strokeWidth="1.6"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  );
}

function RunModal({ runId, onClose }: { runId: string; onClose: () => void }) {
  const [stopReason, setStopReason] = useState("Stopped by owner");
  const action = useAsyncAction();
  const status = usePolling<RunStatus>(() => api.get(`/api/training/runs/${runId}/status`), 2500);
  const running = status.data ? ["running", "stopping"].includes(status.data.run.status) : false;

  const stop = async () => {
    const result = await action.run(
      () => api.post(`/api/training/runs/${runId}/stop`, { reason: stopReason }),
      "Stop requested; the run saves a checkpoint before halting.",
    );
    if (result) status.reload();
  };

  const losses = (status.data?.metrics ?? [])
    .map((row) => row.train_loss ?? row.loss)
    .filter((value): value is number => typeof value === "number");

  return (
    <Modal open wide onClose={onClose} title={status.data?.run.name ?? "Training run"} subtitle={<span className="mono">{runId}</span>}>
      <ErrorNote message={status.error ?? action.error} />
      {action.message && <Notice tone="ok">{action.message}</Notice>}
      {!status.data ? (
        <p className="text-xs text-mute">Loading run status…</p>
      ) : (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={statusTone(status.data.run.status)}>{titleCase(status.data.run.status)}</Badge>
            <span className="text-[11px] text-mute">
              approved by {status.data.run.approved_by ?? "—"} · {status.data.run.approved_at ? relative(status.data.run.approved_at) : ""}
            </span>
            {status.data.run.stop_reason && <span className="text-[11px] text-amber-300">{status.data.run.stop_reason}</span>}
            {status.data.run.error && <span className="text-[11px] text-rose-300">{status.data.run.error}</span>}
          </div>

          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <Stat label="Step" value={`${status.data.run.current_step}${status.data.planned_updates ? ` / ${status.data.planned_updates}` : ""}`} />
            <Stat label="Latest loss" value={status.data.run.latest_loss?.toFixed(4) ?? "—"} hint={`val ${status.data.run.latest_val_loss?.toFixed(4) ?? "—"}`} />
            <Stat label="Tokens seen" value={compact(status.data.run.tokens_seen)} hint={status.data.run.throughput ? `${status.data.run.throughput.toFixed(1)} tok/s` : "throughput pending"} />
            <Stat label="ETA" value={status.data.eta_seconds ? duration(status.data.eta_seconds) : "—"} hint={status.data.eta_note} />
          </div>

          <div>
            <div className="mb-1 flex justify-between text-[11px] text-mute">
              <span>Progress</span>
              <span className="mono">
                {status.data.planned_updates
                  ? percent((status.data.run.current_step / status.data.planned_updates) * 100, 0)
                  : "—"}
              </span>
            </div>
            <ProgressBar
              value={
                status.data.planned_updates
                  ? (status.data.run.current_step / status.data.planned_updates) * 100
                  : 0
              }
              tone={statusTone(status.data.run.status)}
            />
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <div className="rounded-xl border border-edge/60 bg-ink/40 p-3">
              <p className="mb-1 text-xs font-semibold text-slate-200">Training loss</p>
              <Sparkline values={losses} />
              <p className="text-[10px] text-mute">{losses.length} recent points from metrics.jsonl</p>
            </div>
            <div className="rounded-xl border border-edge/60 bg-ink/40 p-3">
              <p className="mb-2 text-xs font-semibold text-slate-200">Validations</p>
              {status.data.validations.length === 0 ? (
                <p className="text-[11px] text-mute">No validation events yet.</p>
              ) : (
                <div className="max-h-32 overflow-auto text-[11px]">
                  {status.data.validations.slice(-8).map((event, index) => (
                    <p key={index} className="mono border-b border-edge/40 py-1 text-slate-300 last:border-0">
                      {JSON.stringify(event)}
                    </p>
                  ))}
                </div>
              )}
            </div>
          </div>

          <div className="rounded-xl border border-edge/60 bg-ink/40 p-3">
            <p className="mb-2 text-xs font-semibold text-slate-200">Checkpoints</p>
            {status.data.checkpoints.length === 0 ? (
              <p className="text-[11px] text-mute">No checkpoints registered yet.</p>
            ) : (
              <div className="space-y-1.5">
                {status.data.checkpoints.map((checkpoint) => (
                  <div key={checkpoint.id} className="flex flex-wrap items-center gap-2 text-[11px]">
                    <Badge tone={checkpoint.verified ? "ok" : "warn"}>{checkpoint.verified ? "verified" : "unverified"}</Badge>
                    <span className="mono text-slate-300">step {checkpoint.step}</span>
                    <span className="mono text-mute">{checkpoint.path}</span>
                    {checkpoint.promoted && <Badge tone="violet">promoted</Badge>}
                    <span className="ml-auto text-mute">{relative(checkpoint.created_at)}</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {running && (
            <div className="rounded-xl border border-amber-400/25 bg-amber-400/5 p-3">
              <p className="mb-2 text-xs font-semibold text-amber-200">Stop safely</p>
              <div className="grid gap-2 sm:grid-cols-[1fr_auto]">
                <input className="input" value={stopReason} onChange={(event) => setStopReason(event.target.value)} />
                <button className="btn-danger" onClick={stop} disabled={action.busy || !stopReason.trim()}>
                  Request stop
                </button>
              </div>
              <p className="mt-1 text-[10px] text-amber-200/80">
                The cooperative stop hook saves a checkpoint and records the stop reason. It never deletes existing checkpoints.
              </p>
            </div>
          )}
        </div>
      )}
    </Modal>
  );
}
