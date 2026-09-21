import { useMemo } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "@/lib/api";
import { useStream } from "@/hooks/useStream";
import {
  BAND_COLOR,
  BandChip,
  BarRow,
  Card,
  Empty,
  Stat,
  StreamPill,
  cx,
  fmt,
} from "@/components/ui";
import type { RiskBand, ScoreResponse } from "@/types/api";

const BANDS: RiskBand[] = ["approve", "challenge", "review", "block"];

/** Score histogram buckets. Dense near zero, where almost all traffic sits. */
const SCORE_BUCKETS = [0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.01];

export default function LiveMonitor() {
  const { messages, state, received } = useStream<ScoreResponse>("/ws/decisions", {
    bufferSize: 150,
  });

  const stats = useQuery({
    queryKey: ["stats"],
    queryFn: api.stats,
    refetchInterval: 2_000,
  });

  const stream = useQuery({
    queryKey: ["stream-status"],
    queryFn: api.streamStatus,
    refetchInterval: 5_000,
  });

  // Derived from the live buffer rather than the server, so the chart reflects
  // exactly the window the analyst is looking at.
  const histogram = useMemo(() => {
    const counts = new Array(SCORE_BUCKETS.length - 1).fill(0);
    for (const message of messages) {
      const index = SCORE_BUCKETS.findIndex(
        (lo, i) =>
          i < SCORE_BUCKETS.length - 1 &&
          message.probability >= lo &&
          message.probability < (SCORE_BUCKETS[i + 1] ?? 1.01),
      );
      if (index >= 0) counts[index] += 1;
    }
    return counts.map((count, i) => ({
      range: `${SCORE_BUCKETS[i]}–${SCORE_BUCKETS[i + 1]}`,
      count,
    }));
  }, [messages]);

  const bandCounts = stats.data?.band_counts ?? {};
  const total = Object.values(bandCounts).reduce((sum, n) => sum + (n ?? 0), 0);
  const alerts = messages.filter((m) => m.creates_alert);

  const latencyTone =
    (stats.data?.p99_latency_ms ?? 0) > 50
      ? "bad"
      : (stats.data?.p99_latency_ms ?? 0) > 30
        ? "warn"
        : "good";

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-lg font-semibold text-ink-100">Live monitor</h1>
          <p className="text-xs text-ink-400">
            Replaying the held-out test fold — data the model has never seen.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <StreamPill state={state} />
          {stream.data?.replay_running && (
            <span className="text-xs text-ink-500 tabular">
              {fmt.number(stream.data.replay?.published ?? 0)} replayed
            </span>
          )}
        </div>
      </div>

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Stat
          label="Scored"
          value={fmt.number(stats.data?.scored_total ?? 0)}
          hint={`${fmt.number(received)} seen this session`}
        />
        <Stat
          label="Alert rate"
          value={fmt.percent(stats.data?.alert_rate ?? 0)}
          hint={`${fmt.number(stats.data?.alerts_total ?? 0)} alerts`}
          tone={(stats.data?.alert_rate ?? 0) > 0.02 ? "warn" : "good"}
        />
        <Stat
          label="p99 latency"
          value={`${(stats.data?.p99_latency_ms ?? 0).toFixed(1)} ms`}
          hint="budget 50 ms"
          tone={latencyTone}
        />
        <Stat
          label="Blocked"
          value={fmt.number(stats.data?.blocked_total ?? 0)}
          hint="hard stops"
          tone={(stats.data?.blocked_total ?? 0) > 0 ? "bad" : "default"}
        />
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <Card
          title="Decision stream"
          subtitle="Newest first"
          className="lg:col-span-2"
          actions={
            <span className="text-xs text-ink-500 tabular">
              {messages.length} in view
            </span>
          }
        >
          {messages.length === 0 ? (
            <Empty
              message="Waiting for transactions"
              hint="Start the API with FRAUDLENS_DEMO_MODE=true to replay the test fold."
            />
          ) : (
            <div className="max-h-[28rem] overflow-y-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-ink-900 text-ink-500">
                  <tr className="border-b border-ink-800">
                    <th className="py-2 pr-3 font-medium">Time</th>
                    <th className="py-2 pr-3 font-medium">Band</th>
                    <th className="py-2 pr-3 text-right font-medium">Score</th>
                    <th className="py-2 pr-3 font-medium">Decided by</th>
                    <th className="py-2 font-medium">Top reason</th>
                  </tr>
                </thead>
                <tbody>
                  {messages.map((message, index) => (
                    <tr
                      key={`${message.transaction_id}-${index}`}
                      className={cx(
                        "border-b border-ink-850/60",
                        index === 0 && "flash-in",
                        message.creates_alert && "bg-ink-850/40",
                      )}
                    >
                      <td className="py-1.5 pr-3 font-mono text-ink-500">
                        {fmt.time(message.decided_at)}
                      </td>
                      <td className="py-1.5 pr-3">
                        <BandChip band={message.band} />
                      </td>
                      <td className="py-1.5 pr-3 text-right tabular text-ink-200">
                        {message.probability.toFixed(4)}
                      </td>
                      <td className="py-1.5 pr-3 text-ink-400">
                        {message.decided_by_rule ? "rule" : "model"}
                      </td>
                      <td className="max-w-md truncate py-1.5 text-ink-300">
                        {message.reason_codes[0]?.text ?? "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>

        <div className="space-y-6">
          <Card title="Decisions by band" subtitle="Since start-up">
            {total === 0 ? (
              <Empty message="No decisions yet" />
            ) : (
              <div className="space-y-1">
                {BANDS.map((band) => (
                  <BarRow
                    key={band}
                    label={band}
                    value={bandCounts[band] ?? 0}
                    total={total}
                    color={BAND_COLOR[band]}
                  />
                ))}
              </div>
            )}
          </Card>

          <Card
            title="Score distribution"
            subtitle="Live window — note the mass near zero"
          >
            <div className="h-40">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={histogram} margin={{ top: 4, right: 4, bottom: 0, left: -20 }}>
                  <CartesianGrid stroke="var(--color-ink-800)" vertical={false} />
                  <XAxis
                    dataKey="range"
                    tick={{ fill: "var(--color-ink-500)", fontSize: 9 }}
                    tickLine={false}
                    axisLine={{ stroke: "var(--color-ink-700)" }}
                    interval={0}
                    angle={-35}
                    textAnchor="end"
                    height={44}
                  />
                  <YAxis
                    tick={{ fill: "var(--color-ink-500)", fontSize: 10 }}
                    tickLine={false}
                    axisLine={false}
                    allowDecimals={false}
                  />
                  <Tooltip
                    cursor={{ fill: "var(--color-ink-800)" }}
                    contentStyle={{
                      background: "var(--color-ink-850)",
                      border: "1px solid var(--color-ink-700)",
                      borderRadius: 6,
                      fontSize: 12,
                    }}
                  />
                  <Bar dataKey="count" fill="var(--color-accent-dim)" radius={[2, 2, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </div>
      </div>

      <Card
        title="Recent alerts"
        subtitle="Only review and block consume analyst capacity"
        actions={
          <Link to="/alerts" className="text-xs text-accent hover:underline">
            Open queue →
          </Link>
        }
      >
        {alerts.length === 0 ? (
          <Empty
            message="No alerts in the current window"
            hint="At a ~0.5% fraud rate and a 0.53% alert rate, alerts are rare by design."
          />
        ) : (
          <ul className="divide-y divide-ink-850">
            {alerts.slice(0, 6).map((alert, index) => (
              <li
                key={`${alert.transaction_id}-${index}`}
                className="flex items-center gap-3 py-2"
              >
                <BandChip band={alert.band} />
                <span className="font-mono text-xs text-ink-500">
                  {alert.transaction_id.slice(0, 10)}…
                </span>
                <span className="flex-1 truncate text-xs text-ink-300">
                  {alert.reason_codes[0]?.text ?? "No individual factor was decisive"}
                </span>
                <span className="tabular text-xs text-ink-400">
                  {alert.probability.toFixed(3)}
                </span>
              </li>
            ))}
          </ul>
        )}
      </Card>
    </div>
  );
}
