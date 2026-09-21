/**
 * HTTP client for the FraudLens API.
 *
 * Paths are relative and prefixed with `/api`, which Vite proxies in
 * development and the FastAPI service serves directly in production. That means
 * no build-time base URL and no environment-specific configuration — the same
 * bundle works in both places.
 */

import type {
  AlertPage,
  Disposition,
  DriftResponse,
  HealthResponse,
  ModelInfo,
  RiskBand,
  RulesResponse,
  ScoreResponse,
  Stats,
  StreamStatus,
} from "@/types/api";

const BASE = "/api";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly detail?: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });

  if (!response.ok) {
    // Surface the API's own `detail` where present. A 503 from the scoring
    // endpoint means "no model loaded", which is actionable; a bare
    // "Request failed" is not.
    let detail: string | undefined;
    try {
      const body = (await response.json()) as { detail?: string };
      detail = body.detail;
    } catch {
      detail = undefined;
    }
    throw new ApiError(
      detail ?? `${response.status} ${response.statusText}`,
      response.status,
      detail,
    );
  }

  return (await response.json()) as T;
}

export const api = {
  health: () => request<HealthResponse>("/health"),
  stats: () => request<Stats>("/stats"),
  model: () => request<ModelInfo>("/model"),
  drift: () => request<DriftResponse>("/drift"),
  rules: () => request<RulesResponse>("/rules"),
  streamStatus: () => request<StreamStatus>("/stream/status"),

  alerts: (options: { limit?: number; band?: RiskBand; openOnly?: boolean } = {}) => {
    const params = new URLSearchParams();
    if (options.limit) params.set("limit", String(options.limit));
    if (options.band) params.set("band", options.band);
    if (options.openOnly) params.set("open_only", "true");
    const query = params.toString();
    return request<AlertPage>(`/alerts${query ? `?${query}` : ""}`);
  },

  alert: (transactionId: string) =>
    request<ScoreResponse>(`/alerts/${encodeURIComponent(transactionId)}`),

  setDisposition: (transactionId: string, disposition: Disposition, analyst = "console") =>
    request<{ transaction_id: string; disposition: string }>(
      `/alerts/${encodeURIComponent(transactionId)}/disposition`,
      {
        method: "POST",
        body: JSON.stringify({ disposition, analyst, note: "" }),
      },
    ),

  score: (transaction: Record<string, unknown>) =>
    request<ScoreResponse>("/score", {
      method: "POST",
      body: JSON.stringify(transaction),
    }),
};

/** Absolute WebSocket URL for a topic, respecting http/https. */
export function websocketUrl(path: string): string {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}${path}`;
}
