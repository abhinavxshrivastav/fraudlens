import { useState } from "react";
import { Link } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "@/lib/api";
import {
  BandChip,
  Card,
  Empty,
  ErrorNote,
  Spinner,
  Stat,
  cx,
  fmt,
} from "@/components/ui";
import type { Disposition, RiskBand } from "@/types/api";

const FILTERS: { label: string; band?: RiskBand }[] = [
  { label: "All" },
  { label: "Block", band: "block" },
  { label: "Review", band: "review" },
];

const DISPOSITIONS: { value: Disposition; label: string; tone: string }[] = [
  { value: "confirmed_fraud", label: "Confirm fraud", tone: "text-band-block" },
  { value: "false_positive", label: "False positive", tone: "text-band-approve" },
  { value: "escalated", label: "Escalate", tone: "text-band-challenge" },
];

export default function AlertQueue() {
  const [band, setBand] = useState<RiskBand | undefined>();
  const [openOnly, setOpenOnly] = useState(false);
  const queryClient = useQueryClient();

  const alerts = useQuery({
    queryKey: ["alerts", band, openOnly],
    queryFn: () => api.alerts({ limit: 100, band, openOnly }),
    refetchInterval: 4_000,
  });

  const disposition = useMutation({
    mutationFn: ({ id, value }: { id: string; value: Disposition }) =>
      api.setDisposition(id, value),
    // Refetch rather than optimistically updating: the queue is shared, and a
    // wrong optimistic state on a fraud decision is worse than a brief delay.
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["alerts"] }),
  });

  const rows = alerts.data?.alerts ?? [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-lg font-semibold text-ink-100">Alert queue</h1>
          <p className="text-xs text-ink-400">
            Analyst triage. Dispositions become the labels a retrain learns from.
          </p>
        </div>
        <div className="flex items-center gap-2">
          {FILTERS.map((filter) => (
            <button
              key={filter.label}
              type="button"
              onClick={() => setBand(filter.band)}
              className={cx(
                "rounded-md px-3 py-1.5 text-xs transition-colors",
                band === filter.band
                  ? "bg-ink-700 text-ink-100"
                  : "bg-ink-900 text-ink-400 hover:text-ink-200",
              )}
            >
              {filter.label}
            </button>
          ))}
          <label className="ml-2 flex cursor-pointer items-center gap-2 text-xs text-ink-400">
            <input
              type="checkbox"
              checked={openOnly}
              onChange={(event) => setOpenOnly(event.target.checked)}
              className="accent-accent"
            />
            Open only
          </label>
        </div>
      </div>

      <div className="grid grid-cols-3 gap-4">
        <Stat label="In queue" value={fmt.number(alerts.data?.total ?? 0)} />
        <Stat
          label="Open"
          value={fmt.number(alerts.data?.open_count ?? 0)}
          hint="awaiting a disposition"
          tone={(alerts.data?.open_count ?? 0) > 50 ? "warn" : "default"}
        />
        <Stat label="Showing" value={fmt.number(rows.length)} />
      </div>

      <Card>
        {alerts.isLoading ? (
          <Spinner label="Loading alerts" />
        ) : alerts.error ? (
          <ErrorNote error={alerts.error} />
        ) : rows.length === 0 ? (
          <Empty
            message="No alerts match this filter"
            hint="Alerts are rare by design — the operating point holds the alert rate near 0.5%."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="text-ink-500">
                <tr className="border-b border-ink-800">
                  <th className="py-2 pr-3 font-medium">Age</th>
                  <th className="py-2 pr-3 font-medium">Band</th>
                  <th className="py-2 pr-3 text-right font-medium">Score</th>
                  <th className="py-2 pr-3 text-right font-medium">Amount</th>
                  <th className="py-2 pr-3 font-medium">Card</th>
                  <th className="py-2 pr-3 font-medium">Merchant</th>
                  <th className="py-2 pr-3 font-medium">Reasons</th>
                  <th className="py-2 font-medium">Disposition</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((alert) => (
                  <tr
                    key={alert.transaction_id}
                    className="border-b border-ink-850/60 hover:bg-ink-850/40"
                  >
                    <td className="py-2 pr-3 text-ink-500">{fmt.ago(alert.decided_at)}</td>
                    <td className="py-2 pr-3">
                      <BandChip band={alert.band} />
                    </td>
                    <td className="py-2 pr-3 text-right tabular text-ink-200">
                      {alert.probability.toFixed(3)}
                    </td>
                    <td className="py-2 pr-3 text-right tabular text-ink-200">
                      {fmt.money(alert.amount)}
                    </td>
                    <td className="py-2 pr-3 font-mono text-ink-400">
                      ••{alert.card_last4}
                    </td>
                    <td className="max-w-[14rem] truncate py-2 pr-3 text-ink-300">
                      {alert.merchant}
                    </td>
                    <td className="py-2 pr-3">
                      <div className="flex flex-wrap gap-1">
                        {alert.reason_codes.slice(0, 3).map((code) => (
                          <span
                            key={code}
                            className="rounded bg-ink-800 px-1.5 py-0.5 font-mono text-[10px] text-ink-300"
                          >
                            {code}
                          </span>
                        ))}
                      </div>
                    </td>
                    <td className="py-2">
                      {alert.disposition ? (
                        <span className="text-[11px] text-ink-400">
                          {alert.disposition.replace("_", " ")}
                        </span>
                      ) : (
                        <div className="flex items-center gap-2">
                          {DISPOSITIONS.map((item) => (
                            <button
                              key={item.value}
                              type="button"
                              disabled={disposition.isPending}
                              onClick={() =>
                                disposition.mutate({
                                  id: alert.transaction_id,
                                  value: item.value,
                                })
                              }
                              className={cx(
                                "text-[11px] hover:underline disabled:opacity-40",
                                item.tone,
                              )}
                            >
                              {item.label}
                            </button>
                          ))}
                          <Link
                            to={`/alerts/${encodeURIComponent(alert.transaction_id)}`}
                            className="text-[11px] text-accent hover:underline"
                          >
                            Detail
                          </Link>
                        </div>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      {disposition.error && <ErrorNote error={disposition.error} />}
    </div>
  );
}
