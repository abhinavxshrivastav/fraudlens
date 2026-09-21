/**
 * Types mirroring the FastAPI response models.
 *
 * Hand-written rather than generated from the OpenAPI schema. For a surface this
 * small the generator's output is harder to read than the contract itself, and
 * these carry doc comments explaining what each field *means* — which a
 * generated file cannot. `tests/contract.test.ts` guards the pairing by
 * asserting these shapes against captured API responses.
 */

/** The action taken on a transaction. Ordered by severity. */
export type RiskBand = "approve" | "challenge" | "review" | "block";

/** Only these two consume analyst capacity. */
export const ALERTING_BANDS: readonly RiskBand[] = ["review", "block"];

export const BAND_ORDER: Record<RiskBand, number> = {
  approve: 0,
  challenge: 1,
  review: 2,
  block: 3,
};

export interface ReasonCode {
  /** Stable identifier, e.g. "R12". Never reused for a different meaning. */
  code: string;
  /** Code and explanation together, e.g. "R12 - Implied travel speed ...". */
  text: string;
  /** The explanation alone; the console renders the code as its own chip. */
  message: string;
  category: string;
  /** Empty for rule-derived codes, which are not tied to a single feature. */
  feature: string;
  value: number;
  /** SHAP contribution. Zero when the code came from a rule rather than the model. */
  contribution: number;
}

export interface RuleHit {
  rule_id: string;
  version: number;
  name: string;
  action: "block" | "review" | "flag" | "allow";
  severity: "low" | "medium" | "high" | "critical";
  reason_code: string;
}

export interface Contribution {
  feature: string;
  contribution: number;
}

export interface ScoreResponse {
  transaction_id: string;
  band: RiskBand;
  /** Calibrated probability of fraud. */
  probability: number;
  creates_alert: boolean;
  /** True when a deterministic rule block decided it, bypassing the model. */
  decided_by_rule: boolean;
  reason_codes: ReasonCode[];
  rules_fired: RuleHit[];
  /** SHAP values, present only on the alert path. */
  contributions: Contribution[];
  model_version: string;
  rule_set_version: string;
  policy_version: string;
  /** Fingerprint of the exact feature vector, for audit reproduction. */
  feature_hash: string;
  latency_ms: number;
  decided_at: string;
}

export interface AlertSummary {
  transaction_id: string;
  decided_at: string;
  band: RiskBand;
  probability: number;
  amount: number;
  merchant: string;
  category: string;
  card_last4: string;
  reason_codes: string[];
  top_reason: string;
  disposition: Disposition | null;
}

export type Disposition = "confirmed_fraud" | "false_positive" | "escalated";

export interface AlertPage {
  alerts: AlertSummary[];
  total: number;
  open_count: number;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  version: string;
  model_loaded: boolean;
  model_version: string | null;
  rule_set_version: string | null;
  explainer_available: boolean;
  profile: string;
}

export interface ModelInfo {
  version: string;
  model_type: string;
  trained_at: string;
  feature_names: string[];
  n_train_rows: number;
  n_train_frauds: number;
  train_fraud_rate: number;
  scale_pos_weight: number;
  calibration_method: string;
  metrics: Record<string, number>;
  thresholds: Record<string, number>;
  data_window: Record<string, string>;
}

export interface Stats {
  scored_total: number;
  alerts_total: number;
  alert_rate: number;
  blocked_total: number;
  mean_latency_ms: number;
  p99_latency_ms: number;
  band_counts: Partial<Record<RiskBand, number>>;
  uptime_seconds: number;
}

export type DriftStatus =
  | "stable"
  | "moderate"
  | "significant"
  | "insufficient_data";

export interface FeatureDrift {
  feature: string;
  psi: number;
  status: DriftStatus;
  reference_mean: number;
  live_mean: number;
  mean_shift: number;
  n_live: number;
}

export interface DriftResponse {
  enabled: boolean;
  reason?: string;
  summary?: {
    observations: number;
    features_tracked: number;
    features_drifting: number;
    worst_feature: string | null;
    worst_psi: number;
    status: DriftStatus;
  };
  bands?: Record<string, string>;
  features: FeatureDrift[];
}

export interface StreamStatus {
  broker: string | null;
  replay_running: boolean;
  replay: {
    published: number;
    loops: number;
    started_at: string | null;
    last_published_at: string | null;
  } | null;
  subscribers: Record<string, number>;
  dropped_total: number;
}

export interface RuleDefinition {
  id: string;
  name: string;
  action: string;
  severity: string;
  reason_code: string;
  description: string;
  version: number;
  enabled: boolean;
  features: string[];
}

export interface RulesResponse {
  version: string;
  rules: RuleDefinition[];
}

export interface ReasonCodeCatalogueEntry {
  code: string;
  feature: string;
  category: string;
  description: string;
}

/** Envelope every WebSocket message arrives in. */
export interface StreamEnvelope<T> {
  topic: string;
  key: string;
  published_at: string;
  payload: T;
}
