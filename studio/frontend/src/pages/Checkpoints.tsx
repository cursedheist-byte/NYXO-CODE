import { useState } from "react";
import { api } from "../lib/api";
import { useAsyncAction, usePolling } from "../lib/usePolling";
import { bytes, dateTime, statusTone, titleCase } from "../lib/format";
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

type CheckpointRow = {
  id: string;
  run_id: string | null;
  path: string;
  step: number;
  sha256: string;
  size_bytes: number;
  kind: string;
  verified: boolean;
  promoted: boolean;
  created_at: string;
};

type CheckpointEvaluation = {
  id: string;
  status: string;
  owner_approved: boolean;
  fixture_set: string;
  created_at: string;
  completed_at: string | null;
};

type CheckpointDetail = CheckpointRow & {
  exists: boolean;
  sidecar_path?: string;
  integrity?: { ok: boolean; sidecar?: boolean; error?: string };
  evaluations: CheckpointEvaluation[];
  promotion_ready: boolean;
  metadata?: {
    checkpoint_schema_version?: string;
    checkpoint_type?: string;
    created_at_utc?: string;
    framework_version?: string;
    run_id?: string;
    model_config?: Record<string, unknown>;
    model_parameter_count?: number;
    tokenizer_version?: string;
    tokenizer_artifact_id?: string;
    tokenizer_vocab_size?: number;
    training_config?: Record<string, unknown>;
    state?: Record<string, unknown>;
    manifest?: Record<string, unknown>;
    [key: string]: unknown;
  };
};

type ResumeInfo = {
  checkpoint: CheckpointRow;
  checkpoint_metadata: Record<string, unknown>;
  training_config: Record<string, unknown>;
  dataset_id: string | null;
  tokenizer_artifact: string | null;
  model_config_path: string | null;
  resume_of: string | null;
  run: Record<string, unknown> | null;
  note: string;
};

type RunRow = { id: string; name: string; status: string };

export default function Checkpoints() {
  const runs = usePolling<{ items: RunRow[] }>(() => api.get("/api/training/runs"), 15000);
  const [runId, setRunId] = useState("");
  const checkpoints = usePolling<{ items: CheckpointRow[] }>(
    () => api.get(`/api/checkpoints${runId ? `?run_id=${encodeURIComponent(runId)}` : ""}`),
    6000,
    [runId],
  );
  const [selected, setSelected] = useState<string | null>(null);

  return (
    <div className="space-y-5">
      <Notice tone="warn" title="Checkpoint safety">
        Checkpoints are saved atomically by NYXO's training infrastructure. Verification compares the
        SHA-256 sidecar, and promotion requires a completed, owner-approved evaluation. The studio never
        deletes or overwrites the last known-good checkpoint, and protected NYXO reference checkpoints
        cannot be promoted over.
      </Notice>

      <Card
        title="Checkpoints"
        subtitle="Every checkpoint produced by studio runs, plus any registered NYXO checkpoint."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <select className="input !w-auto" value={runId} onChange={(event) => setRunId(event.target.value)}>
              <option value="">All runs</option>
              {(runs.data?.items ?? []).map((run) => (
                <option key={run.id} value={run.id}>
                  {run.name} · {run.status}
                </option>
              ))}
            </select>
            <button className="btn-ghost" onClick={() => checkpoints.reload()}>
              Refresh
            </button>
          </div>
        }
        padded={false}
      >
        <div className="p-5">
          <ErrorNote message={checkpoints.error} />
          {!checkpoints.data ? (
            <p className="text-xs text-mute">Loading checkpoints…</p>
          ) : checkpoints.data.items.length === 0 ? (
            <EmptyState title="No checkpoints registered" hint="Checkpoints appear here when a training run saves one." />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead>
                  <tr className="border-b border-edge/60">
                    <th className="th">Path</th>
                    <th className="th">Step</th>
                    <th className="th">Kind</th>
                    <th className="th">Size</th>
                    <th className="th">Verified</th>
                    <th className="th">Promoted</th>
                    <th className="th">Created</th>
                  </tr>
                </thead>
                <tbody>
                  {checkpoints.data.items.map((checkpoint) => (
                    <tr
                      key={checkpoint.id}
                      className="cursor-pointer border-b border-edge/30 transition last:border-0 hover:bg-white/[0.02]"
                      onClick={() => setSelected(checkpoint.id)}
                    >
                      <td className="td">
                        <p className="mono max-w-[420px] truncate text-xs text-slate-200" title={checkpoint.path}>
                          {checkpoint.path}
                        </p>
                        <p className="mono text-[10px] text-mute">sha256 {checkpoint.sha256.slice(0, 16)}…</p>
                      </td>
                      <td className="td mono">{checkpoint.step}</td>
                      <td className="td text-xs">{checkpoint.kind}</td>
                      <td className="td mono text-xs">{bytes(checkpoint.size_bytes)}</td>
                      <td className="td">
                        <Badge tone={checkpoint.verified ? "ok" : "warn"}>
                          {checkpoint.verified ? "verified" : "unverified"}
                        </Badge>
                      </td>
                      <td className="td">
                        <Badge tone={checkpoint.promoted ? "violet" : "neutral"}>
                          {checkpoint.promoted ? "promoted" : "no"}
                        </Badge>
                      </td>
                      <td className="td text-xs text-mute">{dateTime(checkpoint.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </Card>

      {selected && <CheckpointModal checkpointId={selected} onClose={() => setSelected(null)} onChanged={() => checkpoints.reload()} />}
    </div>
  );
}

function CheckpointModal({
  checkpointId,
  onClose,
  onChanged,
}: {
  checkpointId: string;
  onClose: () => void;
  onChanged: () => void;
}) {
  const detail = usePolling<CheckpointDetail>(() => api.get(`/api/checkpoints/${checkpointId}`), 0, [checkpointId]);
  const [resume, setResume] = useState<ResumeInfo | null>(null);
  const [reference, setReference] = useState("");
  const [note, setNote] = useState("");
  const action = useAsyncAction();

  const verify = async () => {
    const result = await action.run(
      () => api.post(`/api/checkpoints/${checkpointId}/verify`),
      "Integrity verified against the SHA-256 sidecar.",
    );
    if (result) {
      detail.reload();
      onChanged();
    }
  };

  const loadResume = async () => {
    const result = await action.run(() => api.get<ResumeInfo>(`/api/checkpoints/${checkpointId}/resume-info`));
    if (result) setResume(result);
  };

  const promote = async () => {
    const result = await action.run(
      () =>
        api.post(`/api/checkpoints/${checkpointId}/promote`, {
          reference,
          note: note.trim() || null,
        }),
      "Checkpoint promoted by owner.",
    );
    if (result) {
      setReference("");
      setNote("");
      detail.reload();
      onChanged();
    }
  };

  const metadata = detail.data?.metadata;
  const state = metadata?.state ?? {};

  return (
    <Modal
      open
      wide
      onClose={onClose}
      title="Checkpoint"
      subtitle={<span className="mono">{checkpointId}</span>}
    >
      <ErrorNote message={detail.error ?? action.error} />
      {action.message && <Notice tone="ok">{action.message}</Notice>}
      {!detail.data ? (
        <p className="text-xs text-mute">Loading checkpoint…</p>
      ) : (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={detail.data.verified ? "ok" : "warn"}>
              {detail.data.verified ? "verified" : "unverified"}
            </Badge>
            <Badge tone={detail.data.promoted ? "violet" : "neutral"}>
              {detail.data.promoted ? "promoted" : "not promoted"}
            </Badge>
            <Badge tone={detail.data.integrity?.ok ? "ok" : "bad"}>
              integrity {detail.data.integrity?.ok ? "ok" : "failed"}
            </Badge>
            <Badge tone={detail.data.promotion_ready ? "ok" : "neutral"}>
              {detail.data.promotion_ready ? "promotion ready" : "promotion blocked"}
            </Badge>
            <span className="text-[11px] text-mute">{detail.data.exists ? "file present" : "file missing"}</span>
          </div>

          {detail.data.integrity?.error && <Notice tone="bad">{detail.data.integrity.error}</Notice>}

          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <Stat label="Step" value={detail.data.step} hint={detail.data.kind} />
            <Stat label="Parameters" value={metadata?.model_parameter_count?.toLocaleString() ?? "—"} hint={metadata?.tokenizer_version ?? "tokenizer unknown"} />
            <Stat label="Size" value={bytes(detail.data.size_bytes)} hint={`vocab ${metadata?.tokenizer_vocab_size ?? "—"}`} />
            <Stat label="Framework" value={metadata?.framework_version ?? "—"} hint={metadata?.checkpoint_type ?? ""} />
          </div>

          <div className="rounded-xl border border-edge/60 bg-ink/40 p-3">
            <p className="mb-2 text-xs font-semibold text-slate-200">Checkpoint</p>
            <KeyValue
              rows={[
                ["Path", <span className="mono break-all">{detail.data.path}</span>],
                ["SHA-256", <span className="mono break-all">{detail.data.sha256}</span>],
                ["Run", <span className="mono">{detail.data.run_id ?? "—"}</span>],
                ["Global step", <span className="mono">{String((state as Record<string, unknown>).global_step ?? "—")}</span>],
                ["Created", dateTime(detail.data.created_at)],
                ["Sidecar", <span className="mono break-all">{detail.data.sidecar_path ?? "—"}</span>],
              ]}
            />
          </div>

          <div className="flex flex-wrap gap-2">
            <button className="btn-primary" onClick={verify} disabled={action.busy || !detail.data.exists}>
              Verify integrity
            </button>
            <button className="btn-ghost" onClick={loadResume} disabled={action.busy}>
              Load resume metadata
            </button>
            {detail.data.promoted && <Badge tone="violet">already promoted</Badge>}
          </div>

          {resume && (
            <div className="rounded-xl border border-edge/60 bg-ink/40 p-3">
              <p className="mb-2 text-xs font-semibold text-slate-200">Resume information</p>
              <p className="mb-2 text-[11px] text-amber-200">{resume.note}</p>
              <KeyValue
                rows={[
                  ["Dataset", <span className="mono">{resume.dataset_id ?? "—"}</span>],
                  ["Tokenizer", <span className="mono break-all">{resume.tokenizer_artifact ?? "—"}</span>],
                  ["Model config", <span className="mono break-all">{resume.model_config_path ?? "—"}</span>],
                  ["Resume of", <span className="mono">{resume.resume_of ?? "—"}</span>],
                ]}
              />
              <details className="mt-2">
                <summary className="cursor-pointer text-[11px] text-slate-300">Stored training configuration</summary>
                <div className="mt-2">
                  <JsonBlock value={resume.training_config} maxHeight={180} />
                </div>
              </details>
              <p className="mt-2 text-[10px] text-mute">
                To continue from this checkpoint, select it in the Training preflight as a resume source.
              </p>
            </div>
          )}

          <div className="rounded-xl border border-edge/60 bg-ink/40 p-3">
            <p className="mb-2 text-xs font-semibold text-slate-200">Evaluations</p>
            {detail.data.evaluations.length === 0 ? (
              <p className="text-[11px] text-mute">No evaluations have been run on this checkpoint.</p>
            ) : (
              <div className="space-y-1.5">
                {detail.data.evaluations.map((evaluation) => (
                  <div key={evaluation.id} className="flex flex-wrap items-center gap-2 text-[11px]">
                    <Badge tone={statusTone(evaluation.status)}>{titleCase(evaluation.status)}</Badge>
                    <span className="mono text-slate-300">{evaluation.fixture_set}</span>
                    <Badge tone={evaluation.owner_approved ? "ok" : "neutral"}>
                      {evaluation.owner_approved ? "owner approved" : "not approved"}
                    </Badge>
                    <span className="mono ml-auto text-[10px] text-mute">{evaluation.id}</span>
                    <span className="text-mute">{dateTime(evaluation.created_at)}</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="rounded-xl border border-edge/60 bg-ink/40 p-4">
            <p className="mb-2 text-xs font-semibold text-slate-200">Owner promotion</p>
            {detail.data.promoted ? (
              <Notice tone="violet">This checkpoint is already promoted. Promotion never deletes other checkpoints.</Notice>
            ) : !detail.data.promotion_ready ? (
              <Notice tone="warn">
                Promotion is blocked until a completed evaluation on this exact checkpoint passes its
                thresholds and is explicitly approved by the owner. Loss alone never promotes a checkpoint.
              </Notice>
            ) : (
              <div className="space-y-2">
                <div className="grid gap-2 sm:grid-cols-2">
                  <Field label="Owner approval reference">
                    <input className="input" value={reference} onChange={(event) => setReference(event.target.value)} />
                  </Field>
                  <Field label="Note (optional)">
                    <input className="input" value={note} onChange={(event) => setNote(event.target.value)} />
                  </Field>
                </div>
                <button className="btn-primary" onClick={promote} disabled={action.busy || !reference.trim()}>
                  Promote checkpoint
                </button>
              </div>
            )}
          </div>

          <details className="rounded-xl border border-edge/60 bg-ink/40 p-3">
            <summary className="cursor-pointer text-xs font-semibold text-slate-200">Stored metadata</summary>
            <div className="mt-2">
              <JsonBlock value={metadata ?? {}} maxHeight={300} />
            </div>
          </details>
        </div>
      )}
    </Modal>
  );
}
