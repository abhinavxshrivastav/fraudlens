import { useQuery } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "@/lib/api";
import { label as featureLabel } from "@/components/ShapWaterfall";
import {
  Card,
  DriftBadge,
  Empty,
  ErrorNote,
  Spinner,
  Stat,
  cx,
  fmt,
} from "@/components/ui";
import type { FeatureDrift } from "@/types/api";

/** PSI action bands. Industry convention, and what the alert rules use. */
const PSI_STABLE = 0.1;
const PSI_INVESTIGATE = 0.25;

export default function ModelPerformance() {
  const model = useQuery({ queryKey: ["model"], queryFn: api.model });
  const drift = useQuery({
    queryKey: ["drift"],
    queryFn: api.drift,
    refetchInterval: 15_000,
  });
  const rules = useQuery({ queryKey: ["rules"], queryFn: api.rules });

  if (model.isLoading) return <Spinner label="Loading model" />;
  if (model.error) return <ErrorNote error={model.error} />;

  const info = model.data;
  const driftFeatures = drift.data?.features ?? [];
  const summary = drift.data?.summary;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-semibold text-ink-100">Model</h1>
        <p className="text-xs text-ink-400">
          Provenance, live drift, and the rule set running alongside it.
        </p>
      </div>

      {info && (
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          <Stat label="Type" value={info.model_type} hint={info.calibration_method} />
          <Stat
            label="Training rows"
            value={fmt.number(info.n_train_rows)}
            hint={`${fmt.number(info.n_train_frauds)} fraud (${fmt.percent(info.train_fraud_rate, 3)})`}
          />
          <Stat
            label="Class weight"
            value={info.scale_pos_weight.toFixed(1)}
            hint="scale_pos_weight — no resampling"
          />
          <Stat label="Features" value={String(info.feature_names.length)} />
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-3">
        <Card title="Provenance" subtitle="Recorded with every decision">
          {info && (
            <dl className="space-y-2 text-xs">
              <Row label="Version" value={info.version} mono />
              <Row label="Trained" value={new Date(info.trained_at).toLocaleString("en-GB")} />
              <Row label="Calibration" value={info.calibration_method} />
              {Object.entries(info.data_window).map(([fold, window]) => (
                <Row key={fold} label={fold} value={window} mono />
              ))}
              {Object.entries(info.thresholds).map(([name, value]) => (
                <Row
                  key={name}
                  label={name.replace(/_/g, " ")}
                  value={value.toFixed(4)}
                  mono
                />
              ))}
            </dl>
          )}
          <p className="mt-3 border-t border-ink-800 pt-3 text-[11px] text-ink-600">
            The operating threshold travels with the model artefact, so serving
            cannot drift onto a different point than the one selected during
            training.
          </p>
        </Card>

        <Card
          title="Feature drift"
          subtitle="PSI against the training distribution"
          className="lg:col-span-2"
          actions={
            summary && (
              <span className="text-xs text-ink-500">
                {fmt.number(summary.observations)} observations ·{" "}
                <DriftBadge status={summary.status} />
              </span>
            )
          }
        >
          {drift.isLoading ? (
            <Spinner />
          ) : !drift.data?.enabled ? (
            <Empty
              message="Drift monitoring is unavailable"
              hint={drift.data?.reason ?? "Run scripts/train.py to generate the reference."}
            />
          ) : driftFeatures.length === 0 ? (
            <Empty message="No features tracked" />
          ) : (
            <>
              <div className="mb-3 flex flex-wrap gap-4 text-[11px] text-ink-500">
                <span>
                  <span className="text-band-approve">■</span> stable &lt; 0.10
                </span>
                <span>
                  <span className="text-band-challenge">■</span> monitor 0.10–0.25
                </span>
                <span>
                  <span className="text-band-block">■</span> investigate &gt; 0.25
                </span>
              </div>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={driftFeatures.slice(0, 14).map((f) => ({
                      ...f,
                      name: featureLabel(f.feature),
                    }))}
                    layout="vertical"
                    margin={{ top: 4, right: 24, bottom: 4, left: 8 }}
                  >
                    <XAxis
                      type="number"
                      tick={{ fill: "var(--color-ink-500)", fontSize: 10 }}
                      tickLine={false}
                      axisLine={{ stroke: "var(--color-ink-700)" }}
                    />
                    <YAxis
                      type="category"
                      dataKey="name"
                      width={170}
                      tick={{ fill: "var(--color-ink-300)", fontSize: 10 }}
                      tickLine={false}
                      axisLine={false}
                    />
                    <Tooltip
                      cursor={{ fill: "var(--color-ink-800)" }}
                      contentStyle={{
                        background: "var(--color-ink-850)",
                        border: "1px solid var(--color-ink-700)",
                        borderRadius: 6,
                        fontSize: 12,
                      }}
                      formatter={(value: number) => [value.toFixed(4), "PSI"]}
                    />
                    <ReferenceLine x={PSI_STABLE} stroke="var(--color-band-challenge)" strokeDasharray="3 3" />
                    <ReferenceLine x={PSI_INVESTIGATE} stroke="var(--color-band-block)" strokeDasharray="3 3" />
                    <Bar dataKey="psi" radius={[0, 2, 2, 0]} barSize={12}>
                      {driftFeatures.slice(0, 14).map((f) => (
                        <Cell key={f.feature} fill={psiColor(f)} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="mt-2 text-[11px] text-ink-600">
                Cyclical features (hour, day of week) are excluded: over a window
                shorter than a full cycle they score PSI above 12 while nothing
                has changed, and a false drift alarm teaches the team to ignore
                the real ones.
              </p>
            </>
          )}
        </Card>
      </div>

      <Card
        title="Rule set"
        subtitle={rules.data ? `version ${rules.data.version}` : undefined}
      >
        {rules.isLoading ? (
          <Spinner />
        ) : rules.error ? (
          <ErrorNote error={rules.error} />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="text-ink-500">
                <tr className="border-b border-ink-800">
                  <th className="py-2 pr-3 font-medium">Rule</th>
                  <th className="py-2 pr-3 font-medium">Action</th>
                  <th className="py-2 pr-3 font-medium">Severity</th>
                  <th className="py-2 pr-3 font-medium">Code</th>
                  <th className="py-2 font-medium">Why it exists</th>
                </tr>
              </thead>
              <tbody>
                {(rules.data?.rules ?? []).map((rule) => (
                  <tr key={rule.id} className="border-b border-ink-850/60 align-top">
                    <td className="py-2 pr-3">
                      <div className="font-mono text-ink-200">{rule.id}</div>
                      <div className="text-[11px] text-ink-500">v{rule.version}</div>
                    </td>
                    <td className="py-2 pr-3">
                      <span
                        className={cx(
                          "rounded px-1.5 py-0.5 text-[10px] uppercase",
                          rule.action === "block"
                            ? "bg-band-block/12 text-band-block"
                            : rule.action === "review"
                              ? "bg-band-review/12 text-band-review"
                              : rule.action === "allow"
                                ? "bg-band-approve/12 text-band-approve"
                                : "bg-ink-800 text-ink-400",
                        )}
                      >
                        {rule.action}
                      </span>
                    </td>
                    <td className="py-2 pr-3 text-ink-400">{rule.severity}</td>
                    <td className="py-2 pr-3 font-mono text-accent">{rule.reason_code}</td>
                    <td className="max-w-xl py-2 text-ink-300">{rule.description}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <div className="rounded-lg border border-ink-700 bg-ink-900 px-4 py-3 text-[11px] text-ink-500">
        Trained on synthetic data. The methodology, serving path and evaluation
        are real; the model weights are not transferable to production fraud. See{" "}
        <code className="font-mono text-ink-400">docs/MODEL_CARD.md</code> for
        limitations, known calibration weaknesses and retraining triggers.
      </div>
    </div>
  );
}

function psiColor(feature: FeatureDrift): string {
  if (feature.status === "insufficient_data") return "var(--color-ink-600)";
  if (feature.psi >= PSI_INVESTIGATE) return "var(--color-band-block)";
  if (feature.psi >= PSI_STABLE) return "var(--color-band-challenge)";
  return "var(--color-band-approve)";
}

function Row({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="flex items-baseline justify-between gap-3">
      <dt className="shrink-0 capitalize text-ink-500">{label}</dt>
      <dd
        className={cx("truncate text-right text-ink-200", mono && "font-mono text-[11px]")}
        title={value}
      >
        {value}
      </dd>
    </div>
  );
}
