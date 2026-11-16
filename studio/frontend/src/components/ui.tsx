import { ReactNode, useEffect } from "react";
import { Tone } from "../lib/format";

const toneClasses: Record<Tone, string> = {
  ok: "bg-emerald-400/10 text-emerald-300 ring-emerald-400/25",
  warn: "bg-amber-400/10 text-amber-300 ring-amber-400/25",
  bad: "bg-rose-500/10 text-rose-300 ring-rose-500/25",
  info: "bg-sky-400/10 text-sky-300 ring-sky-400/25",
  neutral: "bg-slate-500/10 text-slate-300 ring-slate-500/25",
  violet: "bg-violet-400/10 text-violet-300 ring-violet-400/25",
};

export function Badge({
  tone = "neutral",
  children,
  className = "",
}: {
  tone?: Tone;
  children: ReactNode;
  className?: string;
}) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ring-1 ring-inset ${toneClasses[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

export function Card({
  title,
  subtitle,
  actions,
  children,
  className = "",
  padded = true,
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  padded?: boolean;
}) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && (
        <header className="flex flex-wrap items-start justify-between gap-3 border-b border-edge/60 px-5 py-4">
          <div>
            {title && <h2 className="text-sm font-semibold tracking-wide text-slate-100">{title}</h2>}
            {subtitle && <p className="mt-1 text-xs text-mute">{subtitle}</p>}
          </div>
          {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className={padded ? "card-pad" : ""}>{children}</div>
    </section>
  );
}

export function Stat({
  label,
  value,
  hint,
  tone,
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  tone?: Tone;
}) {
  const accent =
    tone === "ok"
      ? "text-emerald-300"
      : tone === "warn"
        ? "text-amber-300"
        : tone === "bad"
          ? "text-rose-300"
          : tone === "violet"
            ? "text-violet-300"
            : "text-slate-100";
  return (
    <div className="card card-pad">
      <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-mute">{label}</p>
      <p className={`mt-2 text-2xl font-semibold tracking-tight ${accent}`}>{value}</p>
      {hint && <p className="mt-1 text-xs text-mute">{hint}</p>}
    </div>
  );
}

export function ProgressBar({ value, tone = "info" }: { value: number; tone?: Tone }) {
  const width = Math.max(0, Math.min(100, value));
  const fill =
    tone === "ok"
      ? "bg-emerald-400/70"
      : tone === "warn"
        ? "bg-amber-400/70"
        : tone === "bad"
          ? "bg-rose-400/70"
          : tone === "violet"
            ? "bg-violet-400/70"
            : "bg-sky-400/70";
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-ink ring-1 ring-inset ring-edge/60">
      <div className={`h-full rounded-full ${fill} transition-all`} style={{ width: `${width}%` }} />
    </div>
  );
}

export function Spinner({ className = "" }: { className?: string }) {
  return (
    <span
      className={`inline-block h-4 w-4 animate-spin rounded-full border-2 border-ice/30 border-t-ice ${className}`}
      aria-label="Loading"
    />
  );
}

export function EmptyState({
  title,
  hint,
  action,
}: {
  title: string;
  hint?: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-edge/70 px-6 py-12 text-center">
      <p className="text-sm font-medium text-slate-300">{title}</p>
      {hint && <p className="max-w-md text-xs text-mute">{hint}</p>}
      {action}
    </div>
  );
}

export function ErrorNote({ message, onDismiss }: { message: string | null; onDismiss?: () => void }) {
  if (!message) return null;
  return (
    <div className="flex items-start justify-between gap-3 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
      <span className="break-words">{message}</span>
      {onDismiss && (
        <button className="btn-subtle !px-1 !py-0 text-rose-300" onClick={onDismiss} aria-label="Dismiss error">
          ×
        </button>
      )}
    </div>
  );
}

export function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: ReactNode;
}) {
  return (
    <label className="block">
      <span className="label">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-[11px] text-mute">{hint}</span>}
    </label>
  );
}

export function Modal({
  open,
  onClose,
  title,
  subtitle,
  children,
  wide = false,
}: {
  open: boolean;
  onClose: () => void;
  title: string;
  subtitle?: ReactNode;
  children: ReactNode;
  wide?: boolean;
}) {
  useEffect(() => {
    if (!open) return;
    const handler = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [open, onClose]);

  if (!open) return null;
  return (
    <div className="fixed inset-0 z-40 flex items-start justify-center overflow-y-auto bg-void/80 p-4 backdrop-blur-sm">
      <div
        className={`card my-6 w-full ${wide ? "max-w-5xl" : "max-w-2xl"} bg-ink/95`}
        role="dialog"
        aria-modal="true"
      >
        <header className="flex items-start justify-between gap-4 border-b border-edge/60 px-5 py-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">{title}</h2>
            {subtitle && <div className="mt-1 text-xs text-mute">{subtitle}</div>}
          </div>
          <button className="btn-subtle" onClick={onClose} aria-label="Close">
            Close
          </button>
        </header>
        <div className="max-h-[78vh] overflow-y-auto p-5">{children}</div>
      </div>
    </div>
  );
}

export function KeyValue({ rows }: { rows: Array<[string, ReactNode]> }) {
  return (
    <dl className="grid gap-x-6 gap-y-2 sm:grid-cols-2">
      {rows.map(([key, value]) => (
        <div key={key} className="flex items-baseline justify-between gap-4 border-b border-edge/40 pb-2">
          <dt className="text-[11px] uppercase tracking-wider text-mute">{key}</dt>
          <dd className="text-right text-xs text-slate-200">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

export function JsonBlock({ value, maxHeight = 320 }: { value: unknown; maxHeight?: number }) {
  return (
    <pre
      className="mono overflow-auto rounded-lg border border-edge/60 bg-void/70 p-3 text-[11px] leading-relaxed text-slate-300"
      style={{ maxHeight }}
    >
      {JSON.stringify(value, null, 2)}
    </pre>
  );
}

export function DistributionBars({
  data,
  labelMap,
}: {
  data: Record<string, number>;
  labelMap?: (key: string) => string;
}) {
  const entries = Object.entries(data).filter(([, value]) => value > 0);
  const max = Math.max(1, ...entries.map(([, value]) => value));
  if (entries.length === 0) return <p className="text-xs text-mute">No data recorded.</p>;
  return (
    <div className="space-y-2">
      {entries
        .sort((a, b) => b[1] - a[1])
        .map(([key, value]) => (
          <div key={key} className="grid grid-cols-[minmax(90px,1fr)_2fr_auto] items-center gap-3">
            <span className="truncate text-xs text-slate-300">{labelMap ? labelMap(key) : key}</span>
            <div className="h-1.5 overflow-hidden rounded-full bg-ink ring-1 ring-inset ring-edge/50">
              <div
                className="h-full rounded-full bg-gradient-to-r from-ice/60 to-lavender/60"
                style={{ width: `${(value / max) * 100}%` }}
              />
            </div>
            <span className="mono text-[11px] text-mute">{value.toLocaleString()}</span>
          </div>
        ))}
    </div>
  );
}

export function Tabs<T extends string>({
  tabs,
  active,
  onChange,
}: {
  tabs: Array<{ id: T; label: string }>;
  active: T;
  onChange: (id: T) => void;
}) {
  return (
    <div className="flex flex-wrap gap-1 rounded-lg border border-edge/60 bg-ink/60 p-1">
      {tabs.map((tab) => (
        <button
          key={tab.id}
          onClick={() => onChange(tab.id)}
          className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
            active === tab.id ? "bg-ice/15 text-ice" : "text-mute hover:text-slate-200"
          }`}
        >
          {tab.label}
        </button>
      ))}
    </div>
  );
}

export function Notice({
  tone = "info",
  title,
  children,
}: {
  tone?: Tone;
  title?: string;
  children: ReactNode;
}) {
  const styles: Record<Tone, string> = {
    ok: "border-emerald-400/25 bg-emerald-400/5 text-emerald-200",
    warn: "border-amber-400/25 bg-amber-400/5 text-amber-200",
    bad: "border-rose-500/25 bg-rose-500/5 text-rose-200",
    info: "border-sky-400/25 bg-sky-400/5 text-sky-200",
    neutral: "border-edge bg-white/[0.02] text-slate-300",
    violet: "border-violet-400/25 bg-violet-400/5 text-violet-200",
  };
  return (
    <div className={`rounded-lg border px-3 py-2 text-xs ${styles[tone]}`}>
      {title && <p className="mb-0.5 font-semibold">{title}</p>}
      <div className="leading-relaxed">{children}</div>
    </div>
  );
}
