import { Link } from "react-router-dom";
import { api } from "../lib/api";
import { usePolling } from "../lib/usePolling";
import {
  compact,
  dateTime,
  percent,
  relative,
  statusTone,
  titleCase,
} from "../lib/format";
import { Badge, Card, DistributionBars, EmptyState, ErrorNote, ProgressBar, Stat } from "../components/ui";

type Overview = {
  studio: { name: string; nyxo_root: string; workspace_dir: string; bind: string; local_imports_enabled: boolean };
  repositories: { total: number; by_status: Record<string, number>; approved: number; awaiting_licence_review: number };
  datasets: { total: number; by_status: Record<string, number>; frozen: number; records: number; tokens: number };
  training: { total: number; by_status: Record<string, number>; active: number; promoted_checkpoints: number };
  jobs: Array<{ id: string; kind: string; status: string; progress: number; message: string | null; created_at: string }>;
  recent: {
    repositories: Array<{ id: string; name: string; status: string; license: { status: string; spdx: string | null }; samples: number; updated_at: string }>;
    datasets: Array<{ id: string; label: string; name: string; version: number; status: string; records: number; tokens: number; created_at: string }>;
    runs: Array<{ id: string; name: string; status: string; latest_loss: number | null; current_step: number; started_at: string | null }>;
    events: Array<{ id: number; created_at: string; level: string; source: string; message: string }>;
  };
  hardware: {
    gpu: {
      available: boolean;
      name: string | null;
      utilization_percent: number | null;
      memory_used_mb: number | null;
      memory_total_mb: number | null;
      temperature_c: number | null;
    };
    cpu: { logical_cores: number | null; utilization_percent: number | null };
    ram: { used_mb: number; total_mb: number; percent: number; threshold_percent: number };
    disk: { free_gb: number; total_gb: number; minimum_free_gb: number };
    safety: { safe: boolean; reasons: string[] };
  };
};

export default function Overview() {
  const { data, error } = usePolling<Overview>(() => api.get<Overview>("/api/overview"), 5000);
  if (error) return <ErrorNote message={error} />;
  if (!data)
    return (
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {[0, 1, 2, 3].map((index) => (
          <div key={index} className="card h-28 animate-pulse bg-panel/40" />
        ))}
      </div>
    );

  const { repositories, datasets, training, hardware } = data;
  const gpu = hardware.gpu;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-slate-100">
            Control room
          </h2>
          <p className="mt-0.5 text-xs text-mute">
            Live state from the local studio backend. Nothing runs without owner approval.
          </p>
        </div>
        <div className="flex flex-wrap gap-2 text-[11px] text-mute">
          <span className="rounded-lg border border-edge/60 bg-ink/60 px-2.5 py-1">
            bind <span className="mono text-slate-300">{data.studio.bind}</span>
          </span>
          <span className="rounded-lg border border-edge/60 bg-ink/60 px-2.5 py-1">
            local imports {data.studio.local_imports_enabled ? "enabled" : "disabled"}
          </span>
        </div>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Stat
          label="Repositories"
          value={repositories.total}
          hint={`${repositories.approved} approved · ${repositories.awaiting_licence_review} awaiting licence review`}
          tone={repositories.awaiting_licence_review > 0 ? "warn" : undefined}
        />
        <Stat
          label="Datasets"
          value={datasets.total}
          hint={`${datasets.frozen} frozen · ${compact(datasets.records)} records`}
        />
        <Stat
          label="Training runs"
          value={training.total}
          hint={`${training.active} active job${training.active === 1 ? "" : "s"} · ${training.promoted_checkpoints} promoted checkpoint${training.promoted_checkpoints === 1 ? "" : "s"}`}
          tone={training.active > 0 ? "warn" : undefined}
        />
        <Stat
          label="GPU"
          value={gpu.available ? (gpu.name ?? "GPU") : "Not detected"}
          hint={
            gpu.available
              ? `${percent(gpu.utilization_percent, 0)} util · ${compact(gpu.memory_used_mb)} / ${compact(gpu.memory_total_mb)} MB VRAM${gpu.temperature_c !== null ? ` · ${gpu.temperature_c.toFixed(0)}°C` : ""}`
              : "CPU-only monitoring active"
          }
          tone={gpu.available ? "ok" : "neutral"}
        />
      </div>

      <div className="grid gap-5 xl:grid-cols-3">
        <Card
          title="Resource safety"
          subtitle="Thresholds are enforced during training; unsafe snapshots request a safe stop."
          className="xl:col-span-1"
        >
          <div className="space-y-4">
            <div>
              <div className="mb-1 flex justify-between text-[11px] text-mute">
                <span>RAM</span>
                <span className="mono">
                  {percent(hardware.ram.percent, 0)} / stop at {percent(hardware.ram.threshold_percent, 0)}
                </span>
              </div>
              <ProgressBar value={hardware.ram.percent} tone={hardware.ram.percent >= hardware.ram.threshold_percent ? "bad" : "info"} />
            </div>
            <div>
              <div className="mb-1 flex justify-between text-[11px] text-mute">
                <span>GPU VRAM</span>
                <span className="mono">
                  {gpu.available && gpu.memory_total_mb
                    ? `${percent(((gpu.memory_used_mb ?? 0) / gpu.memory_total_mb) * 100, 0)}`
                    : "n/a"}
                </span>
              </div>
              <ProgressBar
                value={gpu.available && gpu.memory_total_mb ? ((gpu.memory_used_mb ?? 0) / gpu.memory_total_mb) * 100 : 0}
              />
            </div>
            <div>
              <div className="mb-1 flex justify-between text-[11px] text-mute">
                <span>CPU</span>
                <span className="mono">{hardware.cpu.logical_cores ?? "—"} cores · {percent(hardware.cpu.utilization_percent, 0)}</span>
              </div>
              <ProgressBar value={hardware.cpu.utilization_percent ?? 0} />
            </div>
            <div className="rounded-lg border border-edge/60 bg-ink/50 px-3 py-2 text-[11px]">
              <p className="text-mute">
                Disk free <span className="mono text-slate-200">{hardware.disk.free_gb.toFixed(1)} GB</span> · floor{" "}
                {hardware.disk.minimum_free_gb.toFixed(1)} GB
              </p>
              <p className={`mt-1 ${hardware.safety.safe ? "text-emerald-300" : "text-rose-300"}`}>
                {hardware.safety.safe ? "All resource checks pass." : hardware.safety.reasons.join("; ")}
              </p>
            </div>
          </div>
        </Card>

        <Card
          title="Active jobs"
          subtitle="Background work across ingestion, datasets, tokenizer experiments, training, and evaluation."
          className="xl:col-span-2"
          actions={<Link to="/logs" className="btn-ghost">Open job queue</Link>}
        >
          {data.jobs.length === 0 ? (
            <EmptyState title="No active jobs" hint="Imports, dataset builds, and training runs appear here while they execute." />
          ) : (
            <div className="space-y-3">
              {data.jobs.map((job) => (
                <div key={job.id} className="rounded-xl border border-edge/60 bg-ink/40 p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Badge tone={statusTone(job.status)}>{titleCase(job.status)}</Badge>
                      <span className="text-xs font-medium text-slate-200">{job.kind}</span>
                      <span className="mono text-[10px] text-mute">{job.id}</span>
                    </div>
                    <span className="mono text-[11px] text-mute">{job.progress.toFixed(0)}%</span>
                  </div>
                  <p className="mt-1 text-[11px] text-mute">{job.message ?? "Working…"}</p>
                  <div className="mt-2">
                    <ProgressBar value={job.progress} tone={statusTone(job.status)} />
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>

      <div className="grid gap-5 xl:grid-cols-3">
        <Card title="Recent repositories" className="xl:col-span-2" actions={<Link className="btn-subtle" to="/repositories">View all</Link>}>
          {data.recent.repositories.length === 0 ? (
            <EmptyState title="No repositories imported yet" hint="Import a public Git URL to begin." />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead>
                  <tr className="border-b border-edge/60">
                    <th className="th">Repository</th>
                    <th className="th">Status</th>
                    <th className="th">Licence</th>
                    <th className="th">Samples</th>
                    <th className="th">Updated</th>
                  </tr>
                </thead>
                <tbody>
                  {data.recent.repositories.map((repository) => (
                    <tr key={repository.id} className="border-b border-edge/30 last:border-0">
                      <td className="td">
                        <Link className="font-medium text-slate-100 hover:text-ice" to="/repositories">
                          {repository.name}
                        </Link>
                      </td>
                      <td className="td">
                        <Badge tone={statusTone(repository.status)}>{titleCase(repository.status)}</Badge>
                      </td>
                      <td className="td">
                        <span className="mono text-[11px]">{repository.license.spdx ?? repository.license.status}</span>
                      </td>
                      <td className="td mono">{compact(repository.samples)}</td>
                      <td className="td text-xs text-mute">{relative(repository.updated_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>

        <Card title="Activity feed" actions={<Link className="btn-subtle" to="/logs">Logs</Link>}>
          <ul className="space-y-2.5">
            {data.recent.events.slice(0, 10).map((event) => (
              <li key={event.id} className="flex items-start gap-2.5">
                <span
                  className={`mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full ${
                    event.level === "error"
                      ? "bg-rose-400"
                      : event.level === "warning"
                        ? "bg-amber-400"
                        : "bg-emerald-400/80"
                  }`}
                />
                <div className="min-w-0">
                  <p className="text-xs text-slate-300">{event.message}</p>
                  <p className="text-[10px] text-mute">
                    {event.source} · {relative(event.created_at)}
                  </p>
                </div>
              </li>
            ))}
          </ul>
        </Card>
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        <Card title="Repository states">
          <DistributionBars data={repositories.by_status} labelMap={titleCase} />
        </Card>
        <Card title="Dataset states">
          <DistributionBars data={datasets.by_status} labelMap={titleCase} />
        </Card>
        <Card title="Run states">
          <DistributionBars data={training.by_status} labelMap={titleCase} />
        </Card>
      </div>

      <Card title="Latest datasets" actions={<Link className="btn-subtle" to="/datasets">Datasets</Link>}>
        {data.recent.datasets.length === 0 ? (
          <EmptyState title="No datasets built yet" hint="Approve repositories, then build a versioned dataset." />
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
                  <th className="th">Built</th>
                </tr>
              </thead>
              <tbody>
                {data.recent.datasets.map((dataset) => (
                  <tr key={dataset.id} className="border-b border-edge/30 last:border-0">
                    <td className="td">{dataset.name}</td>
                    <td className="td mono">v{dataset.version}</td>
                    <td className="td">
                      <Badge tone={statusTone(dataset.status)}>{titleCase(dataset.status)}</Badge>
                    </td>
                    <td className="td mono">{compact(dataset.records)}</td>
                    <td className="td mono">{compact(dataset.tokens)}</td>
                    <td className="td text-xs text-mute">{dateTime(dataset.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
