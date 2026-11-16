import { ReactNode, useEffect, useState } from "react";
import { NavLink, useLocation } from "react-router-dom";
import { api } from "../lib/api";

type Health = {
  status?: string;
  version?: string;
  workspace?: string;
  bind?: string;
};

const NAV = [
  { to: "/", label: "Overview", icon: "M3 12l9-8 9 8M5 10v10h14V10" },
  { to: "/repositories", label: "Repositories", icon: "M4 6h16M4 12h16M4 18h10" },
  { to: "/processing", label: "Data Processing", icon: "M4 5h16v4H4zM4 15h16v4H4zM7 12h10" },
  { to: "/datasets", label: "Datasets", icon: "M4 7c0-1.7 3.6-3 8-3s8 1.3 8 3-3.6 3-8 3-8-1.3-8-3zm0 0v10c0 1.7 3.6 3 8 3s8-1.3 8-3V7" },
  { to: "/tokenizer", label: "Tokenizer", icon: "M4 7h16M8 7l-2 10M14 7l-2 10M6 12h11" },
  { to: "/training", label: "Training", icon: "M4 18V9m5 9V5m5 13v-6m5 6V8" },
  { to: "/evaluation", label: "Evaluation", icon: "M5 19V5h14v14H5zm3-4l3-4 2 2 4-5" },
  { to: "/checkpoints", label: "Checkpoints", icon: "M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3zm0 0v18" },
  { to: "/logs", label: "Logs", icon: "M5 6h14M5 10h14M5 14h10M5 18h7" },
  { to: "/settings", label: "Settings", icon: "M12 15a3 3 0 100-6 3 3 0 000 6zm8-3a8 8 0 01-.1 1.2l2 1.6-2 3.4-2.4-1a8 8 0 01-2 1.2l-.4 2.6h-4l-.4-2.6a8 8 0 01-2-1.2l-2.4 1-2-3.4 2-1.6A8 8 0 014 12" },
];

function Icon({ path }: { path: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      className="h-4 w-4 shrink-0"
      aria-hidden="true"
    >
      <path d={path} />
    </svg>
  );
}

export default function Layout({ children }: { children: ReactNode }) {
  const location = useLocation();
  const [health, setHealth] = useState<Health | null>(null);
  const [online, setOnline] = useState<boolean | null>(null);

  useEffect(() => {
    let cancelled = false;
    const check = async () => {
      try {
        const payload = await api.get<Health>("/api/health");
        if (!cancelled) {
          setHealth(payload);
          setOnline(true);
        }
      } catch {
        if (!cancelled) setOnline(false);
      }
    };
    check();
    const timer = window.setInterval(check, 15000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  const current = NAV.find((item) =>
    item.to === "/" ? location.pathname === "/" : location.pathname.startsWith(item.to),
  );

  return (
    <div className="flex min-h-screen">
      <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col border-r border-edge/60 bg-ink/40 backdrop-blur lg:flex">
        <div className="border-b border-edge/60 px-5 py-5">
          <div className="flex items-center gap-2.5">
            <span className="grid h-8 w-8 place-items-center rounded-lg bg-gradient-to-br from-ice/30 to-lavender/30 ring-1 ring-inset ring-ice/30">
              <span className="text-[11px] font-bold tracking-tight text-ice">NX</span>
            </span>
            <div>
              <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-slate-200">
                NYXO Studio
              </p>
              <p className="text-[10px] text-mute">Repository Training</p>
            </div>
          </div>
        </div>
        <nav className="flex-1 space-y-0.5 overflow-y-auto px-2.5 py-3">
          {NAV.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              className={({ isActive }) =>
                `flex items-center gap-2.5 rounded-lg px-3 py-2 text-[13px] transition ${
                  isActive
                    ? "bg-ice/10 text-ice ring-1 ring-inset ring-ice/20"
                    : "text-slate-400 hover:bg-white/[0.03] hover:text-slate-200"
                }`
              }
            >
              <Icon path={item.icon} />
              {item.label}
            </NavLink>
          ))}
        </nav>
        <div className="space-y-1 border-t border-edge/60 px-4 py-3 text-[10px] text-mute">
          <p className="flex items-center gap-1.5">
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                online === null ? "bg-slate-500" : online ? "bg-emerald-400" : "bg-rose-400"
              }`}
            />
            {online === null ? "Checking backend" : online ? "Backend online" : "Backend offline"}
          </p>
          <p className="mono truncate" title={health?.bind}>
            {health?.bind ?? "127.0.0.1:8000"}
          </p>
          <p className="mono truncate" title={health?.workspace}>
            {health?.version ? `v${health.version}` : "localhost only"}
          </p>
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 border-b border-edge/60 bg-void/70 backdrop-blur">
          <div className="flex items-center justify-between gap-4 px-4 py-3 sm:px-6">
            <div className="min-w-0">
              <p className="text-[10px] font-semibold uppercase tracking-[0.2em] text-mute">
                NYXO Repository Training Studio
              </p>
              <h1 className="truncate text-base font-semibold text-slate-100">
                {current?.label ?? "Studio"}
              </h1>
            </div>
            <div className="flex items-center gap-2">
              <span className="hidden items-center gap-1.5 rounded-full border border-edge/70 bg-ink/60 px-2.5 py-1 text-[10px] text-mute sm:flex">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400/80" />
                local-only
              </span>
              <span className="hidden rounded-full border border-edge/70 bg-ink/60 px-2.5 py-1 text-[10px] text-mute md:block">
                owner approval required
              </span>
            </div>
          </div>
          <nav className="flex gap-1 overflow-x-auto px-3 pb-2 lg:hidden">
            {NAV.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === "/"}
                className={({ isActive }) =>
                  `whitespace-nowrap rounded-lg px-2.5 py-1.5 text-[11px] ${
                    isActive ? "bg-ice/10 text-ice" : "text-mute"
                  }`
                }
              >
                {item.label}
              </NavLink>
            ))}
          </nav>
        </header>
        <main className="mx-auto w-full max-w-[1400px] flex-1 px-4 py-6 sm:px-6">{children}</main>
      </div>
    </div>
  );
}
