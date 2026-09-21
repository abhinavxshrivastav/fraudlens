/**
 * SHAP contribution waterfall.
 *
 * Shows which features pushed *this* decision toward or away from fraud, ordered
 * by absolute magnitude.
 *
 * Two choices worth noting. Contributions are drawn as a diverging bar chart
 * rather than a cumulative waterfall: the cumulative form is the textbook
 * rendering but is hard to read at a glance, and an analyst working a queue
 * needs "what drove this" in under a second. And factors arguing *for* the
 * customer are shown too — an explanation that lists only incriminating evidence
 * is an accusation, not an explanation.
 */

import {
  Bar,
  BarChart,
  Cell,
  LabelList,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Empty } from "@/components/ui";
import type { Contribution } from "@/types/api";

/** Feature names are internal; these are what an analyst should read. */
const FEATURE_LABELS: Record<string, string> = {
  amt: "Amount",
  amt_log: "Amount (log)",
  amt_zscore_30d: "Amount vs card norm (σ)",
  amt_ratio_mean_30d: "Amount ÷ 30d average",
  amt_ratio_max_30d: "Amount ÷ 30d maximum",
  txn_count_1h: "Transactions in 1h",
  txn_count_24h: "Transactions in 24h",
  txn_count_7d: "Transactions in 7d",
  txn_count_30d: "Transactions in 30d",
  amt_sum_1h: "Spend in 1h",
  amt_sum_24h: "Spend in 24h",
  amt_sum_7d: "Spend in 7d",
  dist_home_merch_km: "Distance from home",
  dist_prev_txn_km: "Distance from last txn",
  implied_speed_kmh: "Implied travel speed",
  is_impossible_travel: "Impossible travel",
  hour: "Hour of day",
  day_of_week: "Day of week",
  is_night: "Overnight",
  is_weekend: "Weekend",
  secs_since_prev_txn: "Time since last txn",
  is_new_merchant: "New merchant",
  is_new_category: "New category",
  distinct_merchants_24h: "Distinct merchants 24h",
  distinct_categories_7d: "Distinct categories 7d",
  age_years: "Cardholder age",
  city_pop_log: "City population",
  card_history_count: "History depth",
};

export function label(feature: string): string {
  return FEATURE_LABELS[feature] ?? feature;
}

export default function ShapWaterfall({
  contributions,
  height = 320,
}: {
  contributions: Contribution[];
  height?: number;
}) {
  if (contributions.length === 0) {
    return (
      <Empty
        message="No SHAP explanation for this decision"
        hint="Explanations are computed on the alert path only, and a rule block bypasses the model entirely."
      />
    );
  }

  const data = [...contributions]
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
    .slice(0, 10)
    .reverse()
    .map((item) => ({
      name: label(item.feature),
      feature: item.feature,
      value: Number(item.contribution.toFixed(4)),
    }));

  return (
    <div style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 48, bottom: 4, left: 8 }}>
          <XAxis
            type="number"
            tick={{ fill: "var(--color-ink-500)", fontSize: 10 }}
            tickLine={false}
            axisLine={{ stroke: "var(--color-ink-700)" }}
          />
          <YAxis
            type="category"
            dataKey="name"
            width={168}
            tick={{ fill: "var(--color-ink-300)", fontSize: 11 }}
            tickLine={false}
            axisLine={false}
          />
          <ReferenceLine x={0} stroke="var(--color-ink-600)" />
          <Tooltip
            cursor={{ fill: "var(--color-ink-800)" }}
            contentStyle={{
              background: "var(--color-ink-850)",
              border: "1px solid var(--color-ink-700)",
              borderRadius: 6,
              fontSize: 12,
            }}
            formatter={(value: number) => [
              value.toFixed(4),
              value > 0 ? "toward fraud" : "away from fraud",
            ]}
          />
          <Bar dataKey="value" radius={[2, 2, 2, 2]} barSize={14}>
            {data.map((entry) => (
              <Cell
                key={entry.feature}
                fill={
                  entry.value > 0
                    ? "var(--color-band-block)"
                    : "var(--color-band-approve)"
                }
              />
            ))}
            <LabelList
              dataKey="value"
              position="right"
              style={{ fill: "var(--color-ink-400)", fontSize: 10 }}
              formatter={(value: number) => value.toFixed(3)}
            />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <p className="mt-1 px-2 text-[11px] text-ink-600">
        Red pushed the score toward fraud; green argued against it.
      </p>
    </div>
  );
}
