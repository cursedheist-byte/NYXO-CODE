import { useEffect, useState } from "react";
import { api, query } from "../lib/api";
import { usePolling } from "../lib/usePolling";
import { compact, titleCase } from "../lib/format";
import {
  Badge,
  Card,
  DistributionBars,
  EmptyState,
  ErrorNote,
  Notice,
  Stat,
} from "../components/ui";

type Repository = {
  id: string;
  name: string;
  status: string;
  files_total: number;
  files_accepted: number;
  files_rejected: number;
  samples: number;
  near_duplicates: number;
  token_estimate: number;
};

type RepoDetail = Repository & {
  decisions: Record<string, number>;
  rejection_reasons: Record<string, number>;
  languages: Record<string, number>;
  license: { spdx: string | null; status: string; name: string | null };
};

type FileRow = {
  path: string;
  category: string;
  content_type: string;
  language: string;
  decision: string;
  reason: string | null;
  token_estimate: number;
  line_count: number;
  chunk_count: number;
  sha256: string;
};

const CATEGORY_LABELS: Record<string, string> = {
  code_pretraining: "Code pretraining",
  testing_debugging: "Testing / debugging",
  software_engineering: "Software engineering",
  documentation: "Documentation",
  instruction_training: "Instruction training",
  unclassified: "Unclassified",
};

export default function DataProcessing() {
  const [selected, setSelected] = useState("");
  const [decision, setDecision] = useState("");
  const [search, setSearch] = useState("");

  const repositories = usePolling<{ items: Repository[] }>(
    () => api.get(`/api/repositories${query({ limit: 300 })}`),
    8000,
  );

  useEffect(() => {
    if (!selected && repositories.data && repositories.data.items.length > 0) {
      const completed = repositories.data.items.find((item) => item.status === "completed");
      setSelected(completed?.id ?? repositories.data.items[0].id);
    }
  }, [selected, repositories.data]);

  const detail = usePolling<RepoDetail>(
    () => (selected ? api.get(`/api/repositories/${selected}`) : Promise.resolve(null as unknown as RepoDetail)),
    5000,
    [selected],
    Boolean(selected),
  );

  const files = usePolling<{ total: number; items: FileRow[] }>(
    () =>
      selected
        ? api.get(`/api/repositories/${selected}/files${query({ decision, limit: 500 })}`)
        : Promise.resolve({ total: 0, items: [] }),
    0,
    [selected, decision],
    Boolean(selected),
  );

  return (
    <div className="space-y-5">
      <Notice tone="neutral" title="Code-preserving preprocessing">
        Samples are read as UTF-8 with indentation, comments, strings, and imports preserved. Exact and
        near-duplicate detection runs before splitting; secrets and disallowed files are rejected with a
        recorded reason. Files selected for exclusion by the ingestion policy are not silently dropped —
        they appear as rejected decisions.
      </Notice>

      <Card
        title="Processing inspector"
        subtitle="Review every accept/reject decision recorded during ingestion."
        actions={
          <select className="input !w-64" value={selected} onChange={(event) => setSelected(event.target.value)}>
            <option value="">Select a repository</option>
            {(repositories.data?.items ?? []).map((repository) => (
              <option key={repository.id} value={repository.id}>
                {repository.name} · {repository.status}
              </option>
            ))}
          </select>
        }
      >
        <ErrorNote message={repositories.error ?? detail.error} />
        {!selected ? (
          <EmptyState title="Select a repository" hint="Import repositories first to inspect their processing decisions." />
        ) : !detail.data ? (
          <p className="text-xs text-mute">Loading…</p>
        ) : (
          <div className="space-y-5">
            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <Stat label="Files scanned" value={detail.data.files_total} />
              <Stat label="Accepted" value={detail.data.files_accepted} tone="ok" hint={`${compact(detail.data.samples)} samples`} />
              <Stat
                label="Rejected"
                value={detail.data.files_rejected}
                tone={detail.data.files_rejected > 0 ? "warn" : undefined}
                hint={`${detail.data.near_duplicates} near-duplicate files`}
              />
              <Stat label="Estimated tokens" value={compact(detail.data.token_estimate)} hint={`licence ${detail.data.license.spdx ?? detail.data.license.status}`} />
            </div>

            <div className="grid gap-4 lg:grid-cols-3">
              <div className="rounded-xl border border-edge/60 bg-ink/40 p-4">
                <p className="mb-2 text-xs font-semibold text-slate-200">Rejection reasons</p>
                {Object.keys(detail.data.rejection_reasons).length === 0 ? (
                  <p className="text-xs text-mute">No rejected files.</p>
                ) : (
                  <DistributionBars
                    data={detail.data.rejection_reasons}
                    labelMap={(key) => key.replace(/_/g, " ")}
                  />
                )}
              </div>
              <div className="rounded-xl border border-edge/60 bg-ink/40 p-4">
                <p className="mb-2 text-xs font-semibold text-slate-200">Languages</p>
                <DistributionBars data={detail.data.languages} />
              </div>
              <div className="rounded-xl border border-edge/60 bg-ink/40 p-4">
                <p className="mb-2 text-xs font-semibold text-slate-200">File decisions</p>
                <DistributionBars data={detail.data.decisions} labelMap={titleCase} />
              </div>
            </div>
          </div>
        )}
      </Card>

      {selected && (
        <Card
          title="File-level decisions"
          subtitle={`${files.data?.total ?? 0} files matching the current filter`}
          actions={
            <div className="flex flex-wrap gap-2">
              <input
                className="input !w-56"
                placeholder="Filter paths"
                value={search}
                onChange={(event) => setSearch(event.target.value)}
              />
              <select className="input !w-36" value={decision} onChange={(event) => setDecision(event.target.value)}>
                <option value="">All</option>
                <option value="accepted">Accepted</option>
                <option value="rejected">Rejected</option>
              </select>
            </div>
          }
          padded={false}
        >
          <div className="p-5">
            <ErrorNote message={files.error} />
            {!files.data || files.data.items.length === 0 ? (
              <EmptyState title="No decisions recorded" hint="The repository may still be processing." />
            ) : (
              <div className="max-h-[60vh] overflow-auto rounded-lg border border-edge/60">
                <table className="w-full">
                  <thead className="sticky top-0 bg-ink">
                    <tr>
                      <th className="th">Path</th>
                      <th className="th">Category</th>
                      <th className="th">Type</th>
                      <th className="th">Language</th>
                      <th className="th">Decision</th>
                      <th className="th">Reason</th>
                      <th className="th">Lines</th>
                      <th className="th">Tokens</th>
                    </tr>
                  </thead>
                  <tbody>
                    {files.data.items
                      .filter((file) => file.path.toLowerCase().includes(search.toLowerCase()))
                      .map((file) => (
                        <tr key={file.path} className="border-t border-edge/40">
                          <td className="td mono text-[11px]">{file.path}</td>
                          <td className="td text-[11px] text-mute">
                            {CATEGORY_LABELS[file.category] ?? file.category}
                          </td>
                          <td className="td text-[11px] text-mute">{file.content_type}</td>
                          <td className="td text-[11px] text-mute">{file.language}</td>
                          <td className="td">
                            <Badge tone={file.decision === "accepted" ? "ok" : "bad"}>{file.decision}</Badge>
                          </td>
                          <td className="td mono text-[10px] text-mute">{file.reason ?? "—"}</td>
                          <td className="td mono text-[11px]">{file.line_count}</td>
                          <td className="td mono text-[11px]">{file.token_estimate}</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </Card>
      )}

      <Card title="Policy defaults" subtitle="These limits are configurable in Settings; they act as hard guards for every job.">
        <div className="grid gap-3 text-xs text-mute sm:grid-cols-2 lg:grid-cols-3">
          {[
            ["UTF-8 only", "Non-UTF-8 files are rejected rather than guessed."],
            ["No execution", "Imported repository code is data; setup scripts are never run."],
            ["Secret scanning", "Private keys, cloud keys, and token patterns are rejected."],
            ["Exact duplicates", "SHA-256 content hashes group identical chunks."],
            ["Near duplicates", "MinHash bands catch rewrites and copies across sources."],
            ["Nothing discarded silently", "Every rejection carries a machine-readable reason."],
          ].map(([title, description]) => (
            <div key={title} className="rounded-lg border border-edge/50 bg-ink/40 p-3">
              <p className="text-slate-200">{title}</p>
              <p className="mt-1 text-[11px]">{description}</p>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
