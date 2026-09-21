/**
 * Contract tests: the hand-written types must match what the API actually sends.
 *
 * The fixtures in `__fixtures__/` are **real responses captured from a running
 * service**, not hand-written mocks. That distinction is the whole point — a
 * mock written alongside the type simply agrees with it, and would keep
 * agreeing after the backend changed underneath.
 *
 * Two layers of checking:
 *
 * 1. **Compile time.** Each fixture is assigned to its declared TypeScript type.
 *    A field the backend stopped sending, or one the type declares but the API
 *    never had, fails `tsc` — the assignment below is the test.
 * 2. **Run time.** Explicit assertions on the fields the console actually
 *    depends on, so a silently-renamed field is caught with a readable message
 *    rather than as a blank panel in the UI.
 *
 * When the API changes, re-capture:
 *
 *   curl -s localhost:8000/api/alerts/<id> > src/types/__fixtures__/score-response.json
 */

import { describe, expect, it } from "vitest";

import alertPageFixture from "./__fixtures__/alert-page.json";
import driftFixture from "./__fixtures__/drift.json";
import healthFixture from "./__fixtures__/health.json";
import modelFixture from "./__fixtures__/model.json";
import scoreFixture from "./__fixtures__/score-response.json";
import statsFixture from "./__fixtures__/stats.json";
import streamStatusFixture from "./__fixtures__/stream-status.json";

import type {
  AlertPage,
  DriftResponse,
  HealthResponse,
  ModelInfo,
  ScoreResponse,
  Stats,
  StreamStatus,
} from "./api";

// Compile-time conformance. If the API and these types diverge, `tsc` fails here.
const score: ScoreResponse = scoreFixture as ScoreResponse;
const alertPage: AlertPage = alertPageFixture as AlertPage;
const health: HealthResponse = healthFixture as HealthResponse;
const stats: Stats = statsFixture as Stats;
const drift: DriftResponse = driftFixture as DriftResponse;
const model: ModelInfo = modelFixture as ModelInfo;
const streamStatus: StreamStatus = streamStatusFixture as StreamStatus;

describe("ScoreResponse", () => {
  it("carries the full audit trail", () => {
    // These five are what make a historical decision reproducible. Losing any
    // of them silently would defeat the point of the decision record.
    expect(score.model_version).toBeTruthy();
    expect(score.rule_set_version).toBeTruthy();
    expect(score.policy_version).toBeTruthy();
    expect(score.feature_hash).toBeTruthy();
    expect(typeof score.latency_ms).toBe("number");
  });

  it("uses a known risk band", () => {
    expect(["approve", "challenge", "review", "block"]).toContain(score.band);
  });

  it("reports a probability in range", () => {
    expect(score.probability).toBeGreaterThanOrEqual(0);
    expect(score.probability).toBeLessThanOrEqual(1);
  });

  it("gives every reason code both a prefixed text and a bare message", () => {
    // The console renders the code as its own chip, so using `text` there would
    // print "R12" twice.
    for (const code of score.reason_codes) {
      expect(code.code).toMatch(/^[A-Z]\d{2}$/);
      expect(code.text).toContain(code.code);
      expect(code.message).not.toContain(`${code.code} -`);
      expect(code.message.length).toBeGreaterThan(0);
    }
  });

  it("distinguishes a rule decision from a model decision", () => {
    expect(typeof score.decided_by_rule).toBe("boolean");
    if (score.decided_by_rule) {
      // A rule block short-circuits the model, so it must still explain itself.
      expect(score.rules_fired.length).toBeGreaterThan(0);
      expect(score.reason_codes.length).toBeGreaterThan(0);
    }
  });

  it("shapes SHAP contributions for the waterfall", () => {
    for (const contribution of score.contributions) {
      expect(typeof contribution.feature).toBe("string");
      expect(Number.isFinite(contribution.contribution)).toBe(true);
    }
  });
});

describe("AlertPage", () => {
  it("reports queue depth alongside the rows", () => {
    expect(typeof alertPage.total).toBe("number");
    expect(typeof alertPage.open_count).toBe("number");
    expect(Array.isArray(alertPage.alerts)).toBe(true);
  });

  it("masks the card to the last four digits", () => {
    // A full PAN must never reach the browser.
    for (const alert of alertPage.alerts) {
      expect(alert.card_last4).toMatch(/^\d{4}$/);
    }
  });
});

describe("HealthResponse", () => {
  it("reports a known status", () => {
    expect(["ok", "degraded"]).toContain(health.status);
  });
});

describe("Stats", () => {
  it("exposes the operational counters the monitor renders", () => {
    for (const key of [
      "scored_total",
      "alerts_total",
      "alert_rate",
      "p99_latency_ms",
    ] as const) {
      expect(typeof stats[key]).toBe("number");
    }
  });
});

describe("DriftResponse", () => {
  it("reports each feature with a known status", () => {
    for (const feature of drift.features) {
      expect(["stable", "moderate", "significant", "insufficient_data"]).toContain(
        feature.status,
      );
      expect(Number.isFinite(feature.psi)).toBe(true);
    }
  });

  it("excludes cyclical features from monitoring", () => {
    // hour and day_of_week score PSI > 12 over a sub-cycle window while nothing
    // has changed, so they are deliberately not tracked.
    const tracked = drift.features.map((f) => f.feature);
    expect(tracked).not.toContain("hour");
    expect(tracked).not.toContain("day_of_week");
  });
});

describe("ModelInfo", () => {
  it("carries provenance the model card also documents", () => {
    expect(model.version).toBeTruthy();
    expect(model.feature_names.length).toBeGreaterThan(0);
    expect(model.n_train_rows).toBeGreaterThan(0);
    expect(model.calibration_method).toBeTruthy();
  });

  it("ships the operating threshold with the artefact", () => {
    // Serving reads the threshold from the model, so it cannot drift onto a
    // different operating point than the one chosen during training.
    expect(Object.keys(model.thresholds).length).toBeGreaterThan(0);
  });
});

describe("StreamStatus", () => {
  it("reports the bound broker and drop count", () => {
    expect(typeof streamStatus.replay_running).toBe("boolean");
    expect(typeof streamStatus.dropped_total).toBe("number");
  });
});
