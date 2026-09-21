import { useDeferredValue, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Card, Empty, ErrorNote, Spinner, Stat, cx, fmt } from "@/components/ui";

interface CurvePoint {
  threshold: number;
  precision: number;
  recall: number;
  alert_rate: number;
  alerts_per_day: number;
  expected_cost: number;
}

interface HistogramPoint {
  score: number;
  legitimate: number;
  fraud: number;
}

interface SimulationPoint {
  threshold: number;
  precision: number;
  recall: number;
  alert_rate: number;
  false_positive_rate: number;
  true_positives: number;
  false_positives: number;
  false_negatives: number;
  alerts_per_day: number;
  expected_cost: number;
  value_detection_rate: number;
}

export default function ThresholdSimulator() {
  const [threshold, setThreshold] = useState(0.25);
  const [investigationCost, setInvestigationCost] = useState(4);
  const [frictionCost, setFrictionCost] = useState(18);

  // The slider updates at pointer speed; the query follows a beat behind so a
  // drag does not fire a request per pixel.
  const deferred = useDeferredValue(threshold);

  const point = useQuery({
    queryKey: ["simulate", deferred, investigationCost, frictionCost],
    queryFn: async () => {
      const params = new URLSearchParams({
        threshold: String(deferred),
        investigation_cost: String(investigationCost),
        friction_cost: String(frictionCost),
      });
      const response = await fetch(`/api/simulate/threshold?${params}`);
      if (!response.ok) throw new Error((await response.json()).detail ?? "Simulation failed");
      return (await response.json()) as {
        point: SimulationPoint;
        optimal: SimulationPoint;
        shipped_threshold: number | null;
        test_rows: number;
        test_frauds: number;
      };
    },
  });

  const curve = useQuery({
    queryKey: ["simulate-curve", investigationCost, frictionCost],
    queryFn: async () => {
      const params = new URLSearchParams({
        investigation_cost: String(investigationCost),
        friction_cost: String(frictionCost),
      });
      const response = await fetch(`/api/simulate/curve?${params}`);
      if (!response.ok) throw new Error((await response.json()).detail ?? "Curve failed");
      return (await response.json()) as {
        curve: CurvePoint[];
        optimal_threshold: number;
        histogram: HistogramPoint[];
      };
    },
    staleTime: 60_000,
  });

  const shipped = point.data?.shipped_threshold ?? null;
  const optimal = curve.data?.optimal_threshold ?? null;

  // Log-scaled so the legitimate class (three orders of magnitude larger) does
  // not flatten the fraud distribution into the axis.
  const histogram = useMemo(
    () =>
      (curve.data?.histogram ?? []).map((bin) => ({
        score: Number(bin.score.toFixed(3)),
        legitimate: bin.legitimate > 0 ? Math.log10(bin.legitimate + 1) : 0,
        fraud: bin.fraud > 0 ? Math.log10(bin.fraud + 1) : 0,
        rawLegit: bin.legitimate,
        rawFraud: bin.fraud,
      })),
    [curve.data],
  );

  if (point.error) return <ErrorNote error={point.error} />;

  const current = point.data?.point;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-semibold text-ink-100">Threshold simulator</h1>
        <p className="text-xs text-ink-400">
          What each operating point would have cost on the held-out test fold
          {point.data && (
            <>
              {" "}— {fmt.number(point.data.test_rows)} transactions,{" "}
              {fmt.number(point.data.test_frauds)} fraud
            </>
          )}
          .
        </p>
      </div>

      <div className="rounded-lg border border-band-challenge/25 bg-band-challenge/8 px-4 py-3 text-xs text-band-challenge">
        <strong className="font-semibold">This visualises trade-offs; it does not
        select the threshold.</strong>{" "}
        The shipped operating point was chosen on the <em>validation</em> fold
        during training and is frozen in the model artefact. Dragging until the
        test numbers look good is precisely the leakage this project is built to
        avoid.
      </div>

      <Card>
        <div className="space-y-5">
          <div>
            <div className="mb-2 flex items-baseline justify-between">
              <label htmlFor="threshold" className="text-sm font-medium text-ink-200">
                Decision threshold
              </label>
              <span className="font-mono text-lg tabular text-accent">
                {threshold.toFixed(4)}
              </span>
            </div>
            <input
              id="threshold"
              type="range"
              min={0}
              max={1}
              step={0.001}
              value={threshold}
              onChange={(event) => setThreshold(Number(event.target.value))}
              className="w-full accent-accent"
            />
            <div className="mt-1 flex justify-between text-[11px] text-ink-500">
              <span>0 — alert on everything</span>
              <span>1 — alert on nothing</span>
            </div>
            <div className="mt-2 flex flex-wrap gap-2">
              {shipped !== null && (
                <button
                  type="button"
                  onClick={() => setThreshold(shipped)}
                  className="rounded border border-accent/40 bg-accent/10 px-2 py-1 text-[11px] text-accent hover:bg-accent/20"
                >
                  Shipped ({shipped.toFixed(3)})
                </button>
              )}
              {optimal !== null && (
                <button
                  type="button"
                  onClick={() => setThreshold(optimal)}
                  className="rounded border border-ink-600 bg-ink-800 px-2 py-1 text-[11px] text-ink-300 hover:bg-ink-700"
                >
                  Test-optimal ({optimal.toFixed(3)})
                </button>
              )}
            </div>
          </div>

          <div className="grid gap-4 border-t border-ink-800 pt-4 sm:grid-cols-2">
            <CostInput
              label="Investigation cost"
              hint="Analyst time per alert, right or wrong"
              value={investigationCost}
              onChange={setInvestigationCost}
              max={50}
            />
            <CostInput
              label="False-positive friction"
              hint="Call-centre handling plus attrition risk"
              value={frictionCost}
              onChange={setFrictionCost}
              max={300}
            />
          </div>
          <p className="text-[11px] text-ink-600">
            Raise the friction cost and the optimum climbs — the system becomes
            more conservative as wrongly declining a customer gets more
            expensive. That is the whole argument for choosing a threshold on
            cost rather than on F1.
          </p>
        </div>
      </Card>

      {point.isLoading && !current ? (
        <Spinner label="Simulating" />
      ) : current ? (
        <>
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
            <Stat
              label="Precision"
              value={current.precision.toFixed(3)}
              hint="of alerts, real fraud"
              tone={current.precision > 0.8 ? "good" : current.precision > 0.5 ? "warn" : "bad"}
            />
            <Stat
              label="Recall"
              value={current.recall.toFixed(3)}
              hint="of fraud, caught"
              tone={current.recall > 0.75 ? "good" : current.recall > 0.5 ? "warn" : "bad"}
            />
            <Stat
              label="Alerts / day"
              value={current.alerts_per_day.toFixed(1)}
              hint="analyst workload"
              tone={current.alerts_per_day > 100 ? "bad" : "default"}
            />
            <Stat
              label="Value detected"
              value={fmt.percent(current.value_detection_rate, 1)}
              hint="of fraud value, prevented"
            />
            <Stat
              label="Expected cost"
              value={fmt.money(current.expected_cost)}
              hint="lower is better"
              tone={
                point.data && current.expected_cost <= point.data.optimal.expected_cost * 1.05
                  ? "good"
                  : "warn"
              }
            />
          </div>

          <div className="grid gap-4 sm:grid-cols-3">
            <Confusion label="Caught (TP)" value={current.true_positives} tone="text-band-approve" />
            <Confusion
              label="False alarms (FP)"
              value={current.false_positives}
              tone="text-band-challenge"
            />
            <Confusion label="Missed (FN)" value={current.false_negatives} tone="text-band-block" />
          </div>
        </>
      ) : null}

      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Precision and recall" subtitle="Across the threshold range">
          {curve.isLoading ? (
            <Spinner />
          ) : curve.error ? (
            <ErrorNote error={curve.error} />
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={curve.data?.curve ?? []} margin={{ top: 4, right: 8, left: -24 }}>
                  <CartesianGrid stroke="var(--color-ink-800)" />
                  <XAxis
                    dataKey="threshold"
                    type="number"
                    domain={[0, 1]}
                    tick={{ fill: "var(--color-ink-500)", fontSize: 10 }}
                    tickLine={false}
                  />
                  <YAxis
                    domain={[0, 1]}
                    tick={{ fill: "var(--color-ink-500)", fontSize: 10 }}
                    tickLine={false}
                    axisLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      background: "var(--color-ink-850)",
                      border: "1px solid var(--color-ink-700)",
                      borderRadius: 6,
                      fontSize: 12,
                    }}
                    formatter={(v: number) => v.toFixed(3)}
                    labelFormatter={(v: number) => `threshold ${Number(v).toFixed(3)}`}
                  />
                  <Line
                    type="monotone"
                    dataKey="precision"
                    stroke="var(--color-band-approve)"
                    dot={false}
                    strokeWidth={2}
                  />
                  <Line
                    type="monotone"
                    dataKey="recall"
                    stroke="var(--color-accent)"
                    dot={false}
                    strokeWidth={2}
                  />
                  <ReferenceLine x={threshold} stroke="var(--color-ink-300)" strokeDasharray="3 3" />
                </LineChart>
              </ResponsiveContainer>
              <Legend
                items={[
                  { label: "Precision", color: "var(--color-band-approve)" },
                  { label: "Recall", color: "var(--color-accent)" },
                ]}
              />
            </div>
          )}
        </Card>

        <Card title="Expected cost" subtitle="The curve the operating point is chosen from">
          {curve.isLoading ? (
            <Spinner />
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={curve.data?.curve ?? []} margin={{ top: 4, right: 8, left: 4 }}>
                  <CartesianGrid stroke="var(--color-ink-800)" />
                  <XAxis
                    dataKey="threshold"
                    type="number"
                    domain={[0, 1]}
                    tick={{ fill: "var(--color-ink-500)", fontSize: 10 }}
                    tickLine={false}
                  />
                  <YAxis
                    scale="log"
                    domain={["auto", "auto"]}
                    tick={{ fill: "var(--color-ink-500)", fontSize: 10 }}
                    tickLine={false}
                    axisLine={false}
                    tickFormatter={(v: number) => `£${(v / 1000).toFixed(0)}k`}
                  />
                  <Tooltip
                    contentStyle={{
                      background: "var(--color-ink-850)",
                      border: "1px solid var(--color-ink-700)",
                      borderRadius: 6,
                      fontSize: 12,
                    }}
                    formatter={(v: number) => fmt.money(v)}
                    labelFormatter={(v: number) => `threshold ${Number(v).toFixed(3)}`}
                  />
                  <Line
                    type="monotone"
                    dataKey="expected_cost"
                    stroke="var(--color-band-review)"
                    dot={false}
                    strokeWidth={2}
                  />
                  <ReferenceLine x={threshold} stroke="var(--color-ink-300)" strokeDasharray="3 3" />
                  {optimal !== null && (
                    <ReferenceLine x={optimal} stroke="var(--color-band-approve)" strokeDasharray="2 4" />
                  )}
                </LineChart>
              </ResponsiveContainer>
              <p className="mt-1 text-[11px] text-ink-600">
                Log scale. The green marker is the cost-minimising point under the
                current cost assumptions.
              </p>
            </div>
          )}
        </Card>
      </div>

      <Card
        title="Score distribution by true class"
        subtitle="Log-scaled counts — legitimate traffic outnumbers fraud roughly 170 to 1"
      >
        {histogram.length === 0 ? (
          <Empty message="No distribution available" />
        ) : (
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={histogram} margin={{ top: 4, right: 8, left: -24 }}>
                <CartesianGrid stroke="var(--color-ink-800)" />
                <XAxis
                  dataKey="score"
                  tick={{ fill: "var(--color-ink-500)", fontSize: 10 }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: "var(--color-ink-500)", fontSize: 10 }}
                  tickLine={false}
                  axisLine={false}
                  tickFormatter={(v: number) => (v === 0 ? "0" : `10^${v.toFixed(0)}`)}
                />
                <Tooltip
                  contentStyle={{
                    background: "var(--color-ink-850)",
                    border: "1px solid var(--color-ink-700)",
                    borderRadius: 6,
                    fontSize: 12,
                  }}
                  formatter={(_: number, name: string, entry: { payload?: HistogramPoint }) => [
                    fmt.number(
                      name === "legitimate"
                        ? ((entry.payload as unknown as { rawLegit: number })?.rawLegit ?? 0)
                        : ((entry.payload as unknown as { rawFraud: number })?.rawFraud ?? 0),
                    ),
                    name,
                  ]}
                />
                <Area
                  type="monotone"
                  dataKey="legitimate"
                  stroke="var(--color-ink-400)"
                  fill="var(--color-ink-700)"
                  fillOpacity={0.6}
                />
                <Area
                  type="monotone"
                  dataKey="fraud"
                  stroke="var(--color-band-block)"
                  fill="var(--color-band-block)"
                  fillOpacity={0.35}
                />
                <ReferenceLine x={threshold} stroke="var(--color-accent)" strokeDasharray="3 3" />
              </AreaChart>
            </ResponsiveContainer>
            <Legend
              items={[
                { label: "Legitimate", color: "var(--color-ink-400)" },
                { label: "Fraud", color: "var(--color-band-block)" },
              ]}
            />
          </div>
        )}
      </Card>
    </div>
  );
}

function CostInput({
  label,
  hint,
  value,
  onChange,
  max,
}: {
  label: string;
  hint: string;
  value: number;
  onChange: (value: number) => void;
  max: number;
}) {
  return (
    <div>
      <div className="mb-1 flex items-baseline justify-between">
        <label className="text-xs font-medium text-ink-300">{label}</label>
        <span className="font-mono text-sm tabular text-ink-200">£{value}</span>
      </div>
      <input
        type="range"
        min={0}
        max={max}
        step={1}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className="w-full accent-accent"
        aria-label={label}
      />
      <p className="mt-0.5 text-[11px] text-ink-600">{hint}</p>
    </div>
  );
}

function Confusion({ label, value, tone }: { label: string; value: number; tone: string }) {
  return (
    <div className="rounded-lg border border-ink-700 bg-ink-900 px-4 py-3">
      <div className="text-[11px] uppercase tracking-wider text-ink-400">{label}</div>
      <div className={cx("mt-1 text-xl font-semibold tabular", tone)}>{fmt.number(value)}</div>
    </div>
  );
}

function Legend({ items }: { items: { label: string; color: string }[] }) {
  return (
    <div className="mt-1 flex items-center justify-center gap-4">
      {items.map((item) => (
        <span key={item.label} className="flex items-center gap-1.5 text-[11px] text-ink-400">
          <span
            className="inline-block h-0.5 w-4 rounded"
            style={{ backgroundColor: item.color }}
          />
          {item.label}
        </span>
      ))}
    </div>
  );
}
