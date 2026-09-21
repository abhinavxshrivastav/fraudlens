import { NavLink, Navigate, Route, Routes } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { cx } from "@/components/ui";
import LiveMonitor from "@/pages/LiveMonitor";
import AlertQueue from "@/pages/AlertQueue";
import CaseDetail from "@/pages/CaseDetail";
import ThresholdSimulator from "@/pages/ThresholdSimulator";
import ModelPerformance from "@/pages/ModelPerformance";

const NAV = [
  { to: "/monitor", label: "Live monitor" },
  { to: "/alerts", label: "Alert queue" },
  { to: "/simulator", label: "Threshold simulator" },
  { to: "/model", label: "Model" },
] as const;

export default function App() {
  // Polled rather than fetched once: the API can start degraded (no model) and
  // become ready after training, and the banner should reflect that without a
  // page reload.
  const health = useQuery({
    queryKey: ["health"],
    queryFn: api.health,
    refetchInterval: 15_000,
  });

  const degraded = health.data?.status === "degraded";

  return (
    <div className="flex min-h-full flex-col">
      <header className="sticky top-0 z-20 border-b border-ink-800 bg-ink-950/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1600px] items-center gap-6 px-6 py-3">
          <div className="flex items-baseline gap-2">
            <span className="text-base font-semibold tracking-tight text-ink-100">
              Fraud<span className="text-accent">Lens</span>
            </span>
            <span className="hidden text-[11px] text-ink-500 sm:inline">
              analyst console
            </span>
          </div>

          <nav className="flex items-center gap-1">
            {NAV.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                className={({ isActive }) =>
                  cx(
                    "rounded-md px-3 py-1.5 text-sm transition-colors",
                    isActive
                      ? "bg-ink-800 text-ink-100"
                      : "text-ink-400 hover:bg-ink-900 hover:text-ink-200",
                  )
                }
              >
                {item.label}
              </NavLink>
            ))}
          </nav>

          <div className="ml-auto flex items-center gap-3 text-xs text-ink-500">
            {health.data?.model_version && (
              <span className="hidden font-mono md:inline">
                {health.data.model_version}
              </span>
            )}
            {health.data && (
              <span
                className={cx(
                  "rounded-full border px-2 py-0.5 font-medium",
                  degraded
                    ? "border-band-challenge/30 bg-band-challenge/12 text-band-challenge"
                    : "border-band-approve/30 bg-band-approve/12 text-band-approve",
                )}
              >
                {health.data.status}
              </span>
            )}
          </div>
        </div>
      </header>

      {degraded && (
        <div className="border-b border-band-challenge/25 bg-band-challenge/10 px-6 py-2 text-xs text-band-challenge">
          No model is loaded, so scoring is unavailable. Run{" "}
          <code className="font-mono">python scripts/train.py</code> and restart the API.
        </div>
      )}

      <main className="mx-auto w-full max-w-[1600px] flex-1 px-6 py-6">
        <Routes>
          <Route path="/" element={<Navigate to="/monitor" replace />} />
          <Route path="/monitor" element={<LiveMonitor />} />
          <Route path="/alerts" element={<AlertQueue />} />
          <Route path="/alerts/:transactionId" element={<CaseDetail />} />
          <Route path="/simulator" element={<ThresholdSimulator />} />
          <Route path="/model" element={<ModelPerformance />} />
          <Route
            path="*"
            element={
              <div className="py-20 text-center text-sm text-ink-400">
                Page not found.
              </div>
            }
          />
        </Routes>
      </main>

      <footer className="border-t border-ink-800 px-6 py-3 text-[11px] text-ink-600">
        Trained on synthetic data — figures demonstrate methodology, not
        production performance.
      </footer>
    </div>
  );
}
