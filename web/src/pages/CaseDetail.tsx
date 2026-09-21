import { Link, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "@/lib/api";
import ShapWaterfall from "@/components/ShapWaterfall";
import { BandChip, Card, Empty, ErrorNote, Spinner, cx, fmt } from "@/components/ui";
import type { Disposition } from "@/types/api";

const DISPOSITIONS: { value: Disposition; label: string; className: string }[] = [
  {
    value: "confirmed_fraud",
    label: "Confirm fraud",
    className: "border-band-block/40 bg-band-block/12 text-band-block",
  },
  {
    value: "false_positive",
    label: "False positive",
    className: "border-band-approve/40 bg-band-approve/12 text-band-approve",
  },
  {
    value: "escalated",
    label: "Escalate",
    className: "border-band-challenge/40 bg-band-challenge/12 text-band-challenge",
  },
];

export default function CaseDetail() {
  const { transactionId = "" } = useParams();
  const queryClient = useQueryClient();

  const alerts = useQuery({
    queryKey: ["alerts", undefined, false],
    queryFn: () => api.alerts({ limit: 200 }),
  });

  // Fetched from the server rather than mined out of the live stream. An
  // analyst opens a case minutes or hours after the transaction was scored, by
  // which point it has long scrolled out of any client-side buffer.
  const decisionQuery = useQuery({
    queryKey: ["alert", transactionId],
    queryFn: () => api.alert(transactionId),
    enabled: Boolean(transactionId),
    retry: false,
  });

  const disposition = useMutation({
    mutationFn: (value: Disposition) => api.setDisposition(transactionId, value),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["alerts"] }),
  });

  const summary = alerts.data?.alerts.find((a) => a.transaction_id === transactionId);
  const decision = decisionQuery.data;

  if (alerts.isLoading) return <Spinner label="Loading case" />;
  if (alerts.error) return <ErrorNote error={alerts.error} />;

  if (!summary) {
    return (
      <div className="space-y-4">
        <Link to="/alerts" className="text-xs text-accent hover:underline">
          ← Back to queue
        </Link>
        <Empty
          message="This alert is no longer in the queue"
          hint="The queue holds the most recent 500 alerts in memory; older ones are evicted."
        />
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <Link to="/alerts" className="text-xs text-accent hover:underline">
            ← Back to queue
          </Link>
          <h1 className="mt-1 flex items-center gap-3 text-lg font-semibold text-ink-100">
            <BandChip band={summary.band} size="md" />
            <span className="font-mono text-sm text-ink-300">{transactionId}</span>
          </h1>
          <p className="mt-1 text-xs text-ink-500">
            Decided {fmt.ago(summary.decided_at)} · score{" "}
            <span className="tabular text-ink-300">{summary.probability.toFixed(4)}</span>
          </p>
        </div>

        {summary.disposition ? (
          <span className="rounded-md border border-ink-700 bg-ink-900 px-3 py-1.5 text-xs text-ink-300">
            Dispositioned: {summary.disposition.replace("_", " ")}
          </span>
        ) : (
          <div className="flex gap-2">
            {DISPOSITIONS.map((item) => (
              <button
                key={item.value}
                type="button"
                disabled={disposition.isPending}
                onClick={() => disposition.mutate(item.value)}
                className={cx(
                  "rounded-md border px-3 py-1.5 text-xs font-medium transition-opacity disabled:opacity-40",
                  item.className,
                )}
              >
                {item.label}
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <Card title="Transaction" className="lg:col-span-1">
          <dl className="space-y-2.5 text-xs">
            <Field label="Amount" value={fmt.money(summary.amount)} mono />
            <Field label="Merchant" value={summary.merchant} />
            <Field label="Category" value={summary.category} />
            <Field label="Card" value={`•••• ${summary.card_last4}`} mono />
            <Field label="Decided at" value={fmt.time(summary.decided_at)} mono />
            {decision && (
              <>
                <Field
                  label="Decided by"
                  value={decision.decided_by_rule ? "Rule (model bypassed)" : "Model"}
                />
                <Field label="Latency" value={`${decision.latency_ms.toFixed(2)} ms`} mono />
                <Field label="Model" value={decision.model_version} mono />
                <Field label="Rule set" value={decision.rule_set_version} mono />
                <Field label="Feature hash" value={decision.feature_hash} mono />
              </>
            )}
          </dl>
          {decision && (
            <p className="mt-3 border-t border-ink-800 pt-3 text-[11px] text-ink-600">
              These identifiers are persisted with every decision so it can be
              reproduced exactly.
            </p>
          )}
        </Card>

        <Card
          title="Why this was flagged"
          subtitle="Reason codes, ranked by contribution"
          className="lg:col-span-2"
        >
          {summary.reason_codes.length === 0 ? (
            <Empty message="No individually notable factors" />
          ) : (
            <ul className="space-y-2">
              {(decision?.reason_codes ?? []).length > 0
                ? decision?.reason_codes.map((code) => (
                    <li
                      key={code.code}
                      className="flex items-start gap-3 rounded-md border border-ink-800 bg-ink-850/50 px-3 py-2"
                    >
                      <span className="mt-0.5 rounded bg-ink-800 px-1.5 py-0.5 font-mono text-[10px] text-accent">
                        {code.code}
                      </span>
                      <span className="flex-1 text-xs text-ink-200">{code.message}</span>
                      {code.contribution !== 0 && (
                        <span className="tabular text-[11px] text-ink-500">
                          +{code.contribution.toFixed(3)}
                        </span>
                      )}
                    </li>
                  ))
                : summary.reason_codes.map((code) => (
                    <li
                      key={code}
                      className="flex items-center gap-3 rounded-md border border-ink-800 bg-ink-850/50 px-3 py-2"
                    >
                      <span className="rounded bg-ink-800 px-1.5 py-0.5 font-mono text-[10px] text-accent">
                        {code}
                      </span>
                      <span className="text-xs text-ink-400">
                        {decisionQuery.isLoading
                          ? "Loading…"
                          : "This alert is no longer retained in full."}
                      </span>
                    </li>
                  ))}
            </ul>
          )}

          {decision && decision.rules_fired.length > 0 && (
            <div className="mt-4 border-t border-ink-800 pt-3">
              <h3 className="mb-2 text-xs font-medium text-ink-300">Rules fired</h3>
              <div className="flex flex-wrap gap-2">
                {decision.rules_fired.map((rule) => (
                  <span
                    key={rule.rule_id}
                    className="rounded border border-ink-700 bg-ink-850 px-2 py-1 text-[11px]"
                    title={rule.name}
                  >
                    <span className="font-mono text-ink-300">
                      {rule.rule_id}@v{rule.version}
                    </span>
                    <span className="ml-1.5 text-ink-500">{rule.action}</span>
                  </span>
                ))}
              </div>
            </div>
          )}
        </Card>
      </div>

      <Card
        title="Model contributions (SHAP)"
        subtitle="What moved this score, and by how much"
      >
        <ShapWaterfall contributions={decision?.contributions ?? []} />
      </Card>
    </div>
  );
}

function Field({
  label,
  value,
  mono,
}: {
  label: string;
  value: string;
  mono?: boolean;
}) {
  return (
    <div className="flex items-baseline justify-between gap-3">
      <dt className="shrink-0 text-ink-500">{label}</dt>
      <dd
        className={cx(
          "truncate text-right text-ink-200",
          mono && "font-mono text-[11px]",
        )}
        title={value}
      >
        {value}
      </dd>
    </div>
  );
}
