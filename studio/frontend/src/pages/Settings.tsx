import { useEffect, useState } from "react";
import { api } from "../lib/api";
import { useAsyncAction, usePolling } from "../lib/usePolling";
import { Badge, Card, ErrorNote, Field, Notice } from "../components/ui";

type SettingsShape = {
  nyxo_root: string;
  workspace_dir: string;
  database_path: string;
  bind_host: string;
  bind_port: number;
  allow_local_imports: boolean;
  limits: {
    max_repository_mb: number;
    max_file_kb: number;
    max_files_per_repository: number;
    max_sample_chars: number;
    max_total_samples: number;
    clone_timeout_seconds: number;
    processing_timeout_seconds: number;
    max_concurrent_jobs: number;
    max_concurrent_clones: number;
    max_concurrent_inspections: number;
    max_concurrent_processing: number;
    max_processing_storage_mb: number;
    max_directory_depth: number;
    retry_limit: number;
    auto_retry: boolean;
    min_free_disk_gb: number;
    vram_stop_percent: number;
    ram_stop_percent: number;
  };
  processing: {
    min_file_bytes: number;
    minified_line_length: number;
    near_duplicate_threshold: number;
    keep_tests: boolean;
    keep_docs: boolean;
    max_line_chars: number;
    exclude_globs: string[];
    exclude_suffixes: string[];
    sensitive_filenames: string[];
    sensitive_suffixes: string[];
  };
  training: {
    default_model_config: string;
    default_tokenizer_artifact: string;
    require_frozen_dataset: boolean;
    protected_checkpoints: string[];
    monitor_interval_seconds: number;
    stop_on_resource_threshold: boolean;
  };
  evaluation: {
    fixtures_dir: string;
    promotion_max_loss_regression: number;
    max_new_tokens: number;
  };
};

type Draft = {
  allowLocal: boolean;
  limits: SettingsShape["limits"];
  processing: Omit<SettingsShape["processing"], "exclude_globs" | "exclude_suffixes" | "sensitive_filenames" | "sensitive_suffixes"> & {
    excludeGlobs: string;
    excludeSuffixes: string;
    sensitiveFilenames: string;
    sensitiveSuffixes: string;
  };
  training: Omit<SettingsShape["training"], "protected_checkpoints"> & { protectedCheckpoints: string };
  evaluation: SettingsShape["evaluation"];
};

type IngestionField = {
  key: keyof SettingsShape["limits"];
  label: string;
  group: string;
  unit: string;
  default: number | boolean;
  recommended: number | boolean;
  description: string;
  min: number | null;
  max: number | null;
};

function toLines(values: string[]): string {
  return values.join("\n");
}

function fromLines(text: string): string[] {
  return text
    .split(/[\n,]/)
    .map((value) => value.trim())
    .filter(Boolean);
}

function draftFrom(settings: SettingsShape): Draft {
  return {
    allowLocal: settings.allow_local_imports,
    limits: { ...settings.limits },
    processing: {
      ...settings.processing,
      excludeGlobs: toLines(settings.processing.exclude_globs),
      excludeSuffixes: toLines(settings.processing.exclude_suffixes),
      sensitiveFilenames: toLines(settings.processing.sensitive_filenames),
      sensitiveSuffixes: toLines(settings.processing.sensitive_suffixes),
    },
    training: {
      ...settings.training,
      protectedCheckpoints: toLines(settings.training.protected_checkpoints),
    },
    evaluation: { ...settings.evaluation },
  };
}

export default function Settings() {
  const settings = usePolling<SettingsShape>(() => api.get("/api/settings"), 0);
  const ingestion = usePolling<{ items: IngestionField[]; recommended_profile: string; note: string }>(
    () => api.get("/api/settings/ingestion"),
    0,
  );
  const [draft, setDraft] = useState<Draft | null>(null);
  const action = useAsyncAction();

  useEffect(() => {
    if (settings.data && draft === null) setDraft(draftFrom(settings.data));
  }, [settings.data, draft]);

  const setDraftValue = <K extends keyof Draft>(key: K, value: Draft[K]) =>
    setDraft((current) => (current ? { ...current, [key]: value } : current));

  const setLimit = <K extends keyof SettingsShape["limits"]>(
    key: K,
    value: SettingsShape["limits"][K],
  ) =>
    setDraft((current) =>
      current ? { ...current, limits: { ...current.limits, [key]: value } } : current,
    );

  const setProcessing = <K extends keyof Draft["processing"]>(key: K, value: Draft["processing"][K]) =>
    setDraft((current) =>
      current ? { ...current, processing: { ...current.processing, [key]: value } } : current,
    );

  const setTraining = <K extends keyof Draft["training"]>(key: K, value: Draft["training"][K]) =>
    setDraft((current) =>
      current ? { ...current, training: { ...current.training, [key]: value } } : current,
    );

  const setEvaluation = <K extends keyof SettingsShape["evaluation"]>(
    key: K,
    value: SettingsShape["evaluation"][K],
  ) =>
    setDraft((current) =>
      current ? { ...current, evaluation: { ...current.evaluation, [key]: value } } : current,
    );

  const save = async () => {
    if (!draft) return;
    const result = await action.run(
      () =>
        api.put<SettingsShape>("/api/settings", {
          allow_local_imports: draft.allowLocal,
          limits: draft.limits,
          processing: {
            min_file_bytes: draft.processing.min_file_bytes,
            minified_line_length: draft.processing.minified_line_length,
            near_duplicate_threshold: draft.processing.near_duplicate_threshold,
            keep_tests: draft.processing.keep_tests,
            keep_docs: draft.processing.keep_docs,
            max_line_chars: draft.processing.max_line_chars,
            exclude_globs: fromLines(draft.processing.excludeGlobs),
            exclude_suffixes: fromLines(draft.processing.excludeSuffixes),
            sensitive_filenames: fromLines(draft.processing.sensitiveFilenames),
            sensitive_suffixes: fromLines(draft.processing.sensitiveSuffixes),
          },
          training: {
            default_model_config: draft.training.default_model_config,
            default_tokenizer_artifact: draft.training.default_tokenizer_artifact,
            require_frozen_dataset: draft.training.require_frozen_dataset,
            protected_checkpoints: fromLines(draft.training.protectedCheckpoints),
            monitor_interval_seconds: draft.training.monitor_interval_seconds,
            stop_on_resource_threshold: draft.training.stop_on_resource_threshold,
          },
          evaluation: draft.evaluation,
        }),
      "Settings saved to the studio configuration file.",
    );
    if (result) {
      settings.setData(result);
      setDraft(draftFrom(result));
    }
  };

  if (!settings.data) {
    return (
      <Card title="Studio settings">
        <ErrorNote message={settings.error} />
        <p className="text-xs text-mute">Loading settings…</p>
      </Card>
    );
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone="ok">local only</Badge>
          <Badge tone="info">{`${settings.data.bind_host}:${settings.data.bind_port}`}</Badge>
          <Badge tone="neutral">configuration persisted server-side</Badge>
        </div>
        <button className="btn-primary" onClick={save} disabled={!draft || action.busy}>
          {action.busy ? "Saving…" : "Save settings"}
        </button>
      </div>

      <ErrorNote message={action.error ?? settings.error} />
      {action.message && <Notice tone="ok">{action.message}</Notice>}

      {draft && (
        <>
          <Card title="Paths and binding" subtitle="Read-only in the UI; change these through the studio configuration file.">
            <dl className="grid gap-3 text-xs sm:grid-cols-2">
              {[
                ["NYXO root", settings.data.nyxo_root],
                ["Studio workspace", settings.data.workspace_dir],
                ["Database", settings.data.database_path],
                ["Bind", `${settings.data.bind_host}:${settings.data.bind_port}`],
              ].map(([label, value]) => (
                <div key={label} className="rounded-lg border border-edge/60 bg-ink/40 p-3">
                  <dt className="text-[10px] uppercase tracking-wider text-mute">{label}</dt>
                  <dd className="mono mt-1 break-all text-[11px] text-slate-200">{value}</dd>
                </div>
              ))}
            </dl>
          </Card>

          <Card
            title="Repository ingestion engine"
            subtitle="Every value is persisted across restarts and validated server-side. Changes to worker caps and timeouts apply immediately."
          >
            <ErrorNote message={ingestion.error} />
            {!ingestion.data ? (
              <p className="text-xs text-mute">Loading ingestion settings…</p>
            ) : (
              <div className="space-y-5">
                {Object.entries(
                  ingestion.data.items.reduce<Record<string, IngestionField[]>>((groups, item) => {
                    (groups[item.group] ??= []).push(item);
                    return groups;
                  }, {}),
                ).map(([group, items]) => (
                  <div key={group}>
                    <p className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                      {group}
                    </p>
                    <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
                      {items.map((item) => {
                        const value = draft.limits[item.key];
                        const isToggle = typeof item.default === "boolean";
                        return (
                          <div
                            key={item.key}
                            className="rounded-lg border border-edge/60 bg-ink/40 p-3"
                          >
                            <div className="flex items-start justify-between gap-2">
                              <label className="text-xs font-medium text-slate-200">{item.label}</label>
                              <span className="mono text-[10px] text-mute">{item.unit}</span>
                            </div>
                            {isToggle ? (
                              <label className="mt-2 flex items-center gap-2 text-[11px] text-slate-300">
                                <input
                                  type="checkbox"
                                  className="accent-sky-400"
                                  checked={Boolean(value)}
                                  onChange={(event) => setLimit(item.key, event.target.checked as never)}
                                />
                                {value ? "Enabled" : "Disabled"}
                              </label>
                            ) : (
                              <input
                                type="number"
                                className="input mt-2"
                                value={Number(value)}
                                min={item.min ?? undefined}
                                max={item.max ?? undefined}
                                onChange={(event) => setLimit(item.key, Number(event.target.value) as never)}
                              />
                            )}
                            <p className="mt-1.5 text-[10px] leading-relaxed text-mute">{item.description}</p>
                            <p className="mono mt-1 text-[10px] text-mute">
                              default {String(item.default)} · recommended {String(item.recommended)}
                              {item.min !== null && item.max !== null ? ` · ${item.min}–${item.max}` : ""}
                            </p>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))}
                <Notice tone="info">
                  {ingestion.data.recommended_profile}. {ingestion.data.note}
                </Notice>
              </div>
            )}
          </Card>

          <div className="grid gap-5 xl:grid-cols-2">
            <Card title="Resource guardrails" subtitle="Training is halted when host resources drop below these safety margins.">
              <div className="grid gap-3 sm:grid-cols-2">
                <Field label="VRAM stop threshold (%)" hint="Training pauses below safety limit">
                  <input type="number" min={50} max={100} className="input" value={draft.limits.vram_stop_percent} onChange={(event) => setLimit("vram_stop_percent", Number(event.target.value))} />
                </Field>
                <Field label="RAM stop threshold (%)">
                  <input type="number" min={50} max={100} className="input" value={draft.limits.ram_stop_percent} onChange={(event) => setLimit("ram_stop_percent", Number(event.target.value))} />
                </Field>
              </div>
            </Card>

            <Card title="Import policy" subtitle="Local path imports stay disabled unless explicitly enabled here.">
              <label className="flex items-start gap-2 rounded-lg border border-edge/60 bg-ink/40 p-3 text-xs text-slate-300">
                <input
                  type="checkbox"
                  className="mt-0.5 accent-sky-400"
                  checked={draft.allowLocal}
                  onChange={(event) => setDraftValue("allowLocal", event.target.checked)}
                />
                <span>
                  Allow importing local repository paths
                  <span className="mt-1 block text-[11px] text-mute">
                    Remote URLs are always validated. Local paths are still restricted to the configured
                    local import root and are never executed. Disabling this blocks local path imports.
                  </span>
                </span>
              </label>
              <Notice tone="warn">
                Imported repositories are treated as untrusted data. Setup scripts, package installs, and
                arbitrary shell commands are never run, regardless of this setting.
              </Notice>
            </Card>
          </div>

          <Card title="Processing policy" subtitle="Filtering, deduplication, and secret detection defaults.">
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
              <Field label="Minimum file bytes">
                <input type="number" className="input" value={draft.processing.min_file_bytes} onChange={(event) => setProcessing("min_file_bytes", Number(event.target.value))} />
              </Field>
              <Field label="Minified line length">
                <input type="number" className="input" value={draft.processing.minified_line_length} onChange={(event) => setProcessing("minified_line_length", Number(event.target.value))} />
              </Field>
              <Field label="Near-duplicate threshold" hint="0.5–1.0">
                <input type="number" step="0.01" min={0.5} max={1} className="input" value={draft.processing.near_duplicate_threshold} onChange={(event) => setProcessing("near_duplicate_threshold", Number(event.target.value))} />
              </Field>
              <Field label="Max line characters">
                <input type="number" className="input" value={draft.processing.max_line_chars} onChange={(event) => setProcessing("max_line_chars", Number(event.target.value))} />
              </Field>
              <label className="mt-6 flex items-center gap-2 text-xs text-slate-300">
                <input type="checkbox" className="accent-sky-400" checked={draft.processing.keep_tests} onChange={(event) => setProcessing("keep_tests", event.target.checked)} />
                Keep test files
              </label>
              <label className="mt-6 flex items-center gap-2 text-xs text-slate-300">
                <input type="checkbox" className="accent-sky-400" checked={draft.processing.keep_docs} onChange={(event) => setProcessing("keep_docs", event.target.checked)} />
                Keep documentation
              </label>
            </div>
            <div className="mt-4 grid gap-3 lg:grid-cols-2">
              <Field label="Excluded globs" hint="One per line">
                <textarea className="input mono min-h-32" value={draft.processing.excludeGlobs} onChange={(event) => setProcessing("excludeGlobs", event.target.value)} />
              </Field>
              <Field label="Excluded suffixes" hint="One per line">
                <textarea className="input mono min-h-32" value={draft.processing.excludeSuffixes} onChange={(event) => setProcessing("excludeSuffixes", event.target.value)} />
              </Field>
              <Field label="Sensitive filenames" hint="Rejected outright; one per line">
                <textarea className="input mono min-h-24" value={draft.processing.sensitiveFilenames} onChange={(event) => setProcessing("sensitiveFilenames", event.target.value)} />
              </Field>
              <Field label="Sensitive suffixes" hint="Rejected outright; one per line">
                <textarea className="input mono min-h-24" value={draft.processing.sensitiveSuffixes} onChange={(event) => setProcessing("sensitiveSuffixes", event.target.value)} />
              </Field>
            </div>
          </Card>

          <div className="grid gap-5 xl:grid-cols-2">
            <Card title="Training defaults" subtitle="Defaults only. Every run still requires its own preflight and owner approval.">
              <div className="space-y-3">
                <Field label="Default model configuration" hint="Relative to the NYXO root">
                  <input className="input mono" value={draft.training.default_model_config} onChange={(event) => setTraining("default_model_config", event.target.value)} />
                </Field>
                <Field label="Default tokenizer artifact">
                  <input className="input mono" value={draft.training.default_tokenizer_artifact} onChange={(event) => setTraining("default_tokenizer_artifact", event.target.value)} />
                </Field>
                <Field label="Monitor interval (seconds)">
                  <input type="number" step="0.5" min={0.5} className="input" value={draft.training.monitor_interval_seconds} onChange={(event) => setTraining("monitor_interval_seconds", Number(event.target.value))} />
                </Field>
                <Field label="Protected checkpoints" hint="One per line; never deleted or overwritten">
                  <textarea className="input mono min-h-24" value={draft.training.protectedCheckpoints} onChange={(event) => setTraining("protectedCheckpoints", event.target.value)} />
                </Field>
                <label className="flex items-center gap-2 text-xs text-slate-300">
                  <input type="checkbox" className="accent-sky-400" checked={draft.training.require_frozen_dataset} onChange={(event) => setTraining("require_frozen_dataset", event.target.checked)} />
                  Require a frozen dataset for training
                </label>
                <label className="flex items-center gap-2 text-xs text-slate-300">
                  <input type="checkbox" className="accent-sky-400" checked={draft.training.stop_on_resource_threshold} onChange={(event) => setTraining("stop_on_resource_threshold", event.target.checked)} />
                  Stop training when resource thresholds are exceeded
                </label>
              </div>
            </Card>

            <Card title="Evaluation defaults" subtitle="Fixture location and promotion thresholds.">
              <div className="space-y-3">
                <Field label="Fixtures directory" hint="Relative to the NYXO root">
                  <input className="input mono" value={draft.evaluation.fixtures_dir} onChange={(event) => setEvaluation("fixtures_dir", event.target.value)} />
                </Field>
                <Field label="Max loss regression" hint="Fraction of baseline loss allowed before failing">
                  <input type="number" step="0.005" min={0} className="input" value={draft.evaluation.promotion_max_loss_regression} onChange={(event) => setEvaluation("promotion_max_loss_regression", Number(event.target.value))} />
                </Field>
                <Field label="Max new tokens per fixture">
                  <input type="number" min={1} className="input" value={draft.evaluation.max_new_tokens} onChange={(event) => setEvaluation("max_new_tokens", Number(event.target.value))} />
                </Field>
                <Notice tone="info">
                  Raising these thresholds never auto-promotes a checkpoint. Promotion always requires an
                  owner-approved evaluation.
                </Notice>
              </div>
            </Card>
          </div>

          <div className="flex justify-end">
            <button className="btn-primary" onClick={save} disabled={action.busy}>
              {action.busy ? "Saving…" : "Save settings"}
            </button>
          </div>
        </>
      )}
    </div>
  );
}
