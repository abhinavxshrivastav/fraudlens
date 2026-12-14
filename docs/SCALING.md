# Scaling and production readiness

What it would take to run FraudLens on a real issuer's authorisation traffic,
which constraints actually bind, and what is still missing.

This document is deliberately specific about the gaps. A design note that only
lists strengths is not an engineering document.

---

## 1. Where the system currently stands

Measured, not estimated:

| Property | Value | How it was obtained |
|---|---|---|
| Throughput | **135–147 txn/s**, single process | `scripts/benchmark_latency.py --requests 10000` |
| Latency, approve path (99.5% of traffic) | 6.78 ms mean, 10.33 ms p99 | same |
| Latency, alert path (with SHAP) | 10.70 ms mean, 13.97 ms p99 | same |
| Latency, combined | 6.80 ms mean, **10.74 ms p99** | same, against a 50 ms budget |
| Resident memory | ~347 MB with the replay stream running | observed on the deployed instance |

The alert path costs about 60% more on the mean because SHAP runs only there.
That asymmetry is deliberate — see [`ARCHITECTURE.md`](ARCHITECTURE.md) §6 — and
it matters for capacity planning: the expensive path is the rare one, so the
marginal cost of explanation scales with the *alert rate* (0.49%), not with
traffic.

The deployed free-tier instance is slower, as expected on 0.1 vCPU: mean ~5 ms
but p99 starting near 51 ms immediately after a cold start and settling toward
16 ms as caches warm. The benchmark above measures the scoring path in
isolation; the deployed figure includes serving under contention.

---

## 2. Throughput is not the binding constraint

The instinct is to treat this as a volume problem. The numbers do not support
that.

UK debit cards carried **26.6 billion payments in 2025**, roughly **840 per
second** averaged across the country and every issuer in it. On Black Friday
2025 — the busiest retail day of the year — Nationwide reported a peak of about
**255 payments per second** across its entire customer base.

At ~140 txn/s per process, one major UK retail bank's annual peak is **two or
three processes**. A larger issuer is a handful more. On server hardware rather
than a development laptop, fewer.

**So horizontal scale is not the interesting problem here, and an answer that
begins "add more replicas" has misread the system.** The interesting problem is
that the replicas cannot be independent.

---

## 3. The binding constraint is state

Every decision depends on *that card's* recent history:

```
txn_count_1h / 24h / 7d / 30d          velocity
amt_sum_1h / 24h / 7d                  velocity by value
amt_zscore_30d, amt_ratio_max_30d      amount deviation
secs_since_prev_txn                    tempo
dist_prev_txn_km, implied_speed_kmh    geography, impossible travel
distinct_merchants_24h, is_new_merchant  card testing, novelty
```

Of the 28 features, **19 are derived from card history**. Only amount,
geography-from-home, the cyclical time features and the demographic columns can
be computed from the transaction alone.

Those come from a `CardState` held in the `FeatureStore`, advanced once per
transaction. FraudLens is therefore a **stateful stream processor** wearing a
web service's clothes.

Put ten replicas behind a round-robin load balancer and each sees roughly a
tenth of any given card's activity. Every velocity feature reads low. Nothing
errors, nothing crashes, and the p99 stays beautiful:

> A card tested with six small authorisations in four minutes — split across
> ten replicas — looks to each one like a card with a single transaction.
> `distinct_merchants_24h` reads 1. `txn_count_1h` reads 1. The card-testing
> typology, currently detected at **0.952 recall**, stops being detected at all.

The failure is silent, and it degrades precisely the typology the system is
second-best at. This is why the scaling decision below is a **correctness**
decision rather than a performance one.

---

## 4. The scaling primitive: partition by card

All of one card's transactions must be handled by one consumer, which then owns
that card's state exclusively.

```
                 ingest topic, keyed by cc_num
                             │
      ┌──────────┬───────────┼───────────┬──────────┐
      ▼          ▼           ▼           ▼          ▼
   part-0     part-1      part-2      part-3     part-N
      │          │           │           │          │
   worker-0   worker-1    worker-2    worker-3   worker-N
      │          │           │           │          │
   cards        cards       cards       cards      cards
   hash→0       hash→1      hash→2      hash→3     hash→N
```

Properties this buys:

- **Single writer per card.** No locks, no compare-and-swap, no lost updates.
- **State stays local.** A dictionary lookup, not a network round trip.
- **Ordering per card is preserved**, which the velocity features require.
- **Scale by adding partitions**, with cards redistributing by hash.

### What already exists

The seam is in the repository, not hypothetical:

```python
# streaming/replay.py:149 — transactions are published keyed by card
await self.broker.publish(
    StreamMessage(
        topic=self.topic,
        payload=payload,
        key=str(payload.get(C.CARD_COL, "")),
    )
)

# streaming/broker.py:266 — KafkaBroker routes on that key
await self._producer.send_and_wait(
    message.topic,
    value=message.to_json(),
    key=message.key.encode("utf-8") if message.key else None,
)
```

Kafka partitions by message key, so keying on `cc_num` produces the layout above
with no further work. `StreamBroker` is a Protocol with two implementations
(`InProcessBroker`, `KafkaBroker`), so the application code never learns which
one it is talking to.

The output topics (`decisions`, `alerts`) are keyed by `transaction_id`
instead — deliberately. They fan out to consoles and sinks that have no
per-card ordering requirement, and keying them by card would needlessly hot-spot
partitions on the busiest cards.

### What is untested

`KafkaBroker` has never run against a real broker. It is written against
`aiokafka` and type-checks, but there is no Docker daemon on the development
machine, so the integration tests cover `InProcessBroker` only. **Treat it as a
design sketch with a plausible implementation, not as working code.**

---

## 5. The failure mode if you scale it the wrong way

`RedisFeatureStore` looks like it solves the state problem by sharing state
between replicas. It does not, and the reason is worth stating precisely:

```python
# features/store.py:167
def update(self, card: int, event: TransactionEvent) -> None:
    state = self.get(card)  # read
    state.update(event)  # modify
    self._client.setex(self._key(card), self._ttl, pickle.dumps(state))  # write
```

Read-modify-write, with no `WATCH`/`MULTI` and no Lua script. Two workers
handling the same card concurrently: both read the same state, both apply their
own event, the second write wins, and the first transaction vanishes from that
card's history.

Under partition-by-card this race is **structurally impossible** — one writer
per card, by construction. Under naive replication it is a live data-corruption
bug whose only symptom is gradually worse detection.

Making the Redis path safe independently would need either an atomic server-side
update (a Lua script, so read and write are one operation) or optimistic
concurrency with `WATCH` and a retry loop. Neither is written. **Redis is
currently a single-writer convenience, not a concurrency solution.**

---

## 6. Rebalancing: the problem partitioning does not solve

When a worker dies or a partition moves, the new owner starts with empty local
state. Those cards look brand new: velocity reads zero, `card_history_count`
reads zero, and detection degrades until history rebuilds.

This is the same cold-start problem the demo already solves, and the same
mitigation applies. `FraudLensService.warm_feature_store()` replays a trailing
window to rebuild `CardState` before scoring begins, and drift observation is
suppressed below `MIN_HISTORY_FOR_DRIFT = 20` transactions so a cold card does
not raise false alarms.

Three production options, in increasing order of cost:

1. **Warm from a trailing window on assignment.** Reuses what exists. Costs a
   replay of ~30 days of that partition's transactions before the worker is
   ready.
2. **Changelog topic.** Every state mutation is published to a compacted Kafka
   topic; a new owner replays only its own partition's changelog. This is the
   Kafka Streams model, and it is the standard answer.
3. **Externalise state to Redis**, accepting a network hop per transaction
   (~1 ms, so still inside budget) *and* fixing §5's race first.

Option 2 is correct for production. Option 1 is what the code does today.

---

## 7. The audit gap

`Decision.to_audit_record()` captures everything Model Risk Policy requires:

```
transaction_id · timestamp · model_version · rule_set_version · policy_version
feature_hash · raw_score · calibrated_probability · band · rules_fired
reason_codes · latency_ms
```

`audit_line()` (`scoring/decision.py:256`) serialises it to newline-delimited
JSON. It is unit-tested.

**Neither is called in the serving path.** Today a decision reaches only:

- Prometheus, as aggregate counters — no per-decision record;
- an in-memory `deque(maxlen=500)` of recent alerts, lost on restart.

So a decision made last month cannot be reproduced, which is exactly the
property a regulated deployment must have. The gap is narrow, because the hard
part — deciding what constitutes a reproducible record — is already solved and
versioned. What is missing is a durable sink: append `audit_line()` output to a
Kafka topic and land it in object storage, or insert into Postgres on the
decision path.

This is listed as a gap rather than quietly omitted because the model card
claims reproducibility as a design property, and today that claim holds for the
record's *content* but not for its *persistence*.

---

## 8. Where this sits in a real payment flow

FraudLens belongs in the **authorisation path**: the issuer receives an auth
request and must approve or decline in-line, before the terminal responds.

```
terminal → acquirer → card network → ISSUER ─┬→ FraudLens  /score   (blocking)
                                             │     ↓
                                             │  approve / challenge / review / block
                                             ├→ balance and limit checks
                                             └→ auth response
```

Consequences of sitting there:

- **The scoring call blocks a customer at a till.** This is why the latency
  budget is 50 ms and why it is enforced in CI rather than aspired to.
- **Explanations must not block.** SHAP runs on the alert path only, and a
  production deployment would compute it asynchronously, after the
  approve/decline has already been returned. The band is what the authorisation
  needs; the reason codes are what the analyst needs, seconds later.
- **Degraded beats dead.** `/health` reports `degraded` rather than failing when
  the model is missing, and the rule engine still scores. An issuer cannot stop
  authorising cards because a model artefact failed to load.

---

## 9. The model lifecycle, which is harder than the serving

### Shadow mode

A new model scores live traffic alongside the champion without influencing
decisions, for weeks, while the two are compared on real distributions. The
`champion` / `challenger` framing in `scripts/train.py` anticipates this; the
serving path does not yet support dual scoring.

### The feedback loop

The console's disposition endpoints already capture analyst outcomes — Confirm
Fraud, False Positive, Escalate. Those are training labels, and the path from
disposition to retraining set is the loop that keeps a fraud model alive.

### Late labels — the genuinely hard problem

**Chargebacks arrive 30 to 90 days after the transaction.** This breaks naive
retraining in a way that is easy to miss:

- The most recent two to three months of traffic are effectively **unlabelled**.
  Training on them teaches the model that recent fraud does not exist.
- Labels that *have* matured are biased toward fraud detected or disputed
  quickly. Slow-burn fraud is systematically under-represented in any training
  set assembled too soon.
- A model evaluated on recent data will therefore look better than it is, since
  its false negatives have not been discovered yet.

The temporal split with an embargo (see [`EVALUATION.md`](EVALUATION.md)) is the
right foundation, because it already refuses to let future information reach
training. Production adds a second constraint on top: a **label maturation
window**, excluding any period too recent for its labels to be trustworthy.
FraudLens does not implement this, because synthetic data has complete labels
from the moment it is generated. It is the first thing that would have to change
against real chargeback data.

---

## 10. Summary: what exists, what does not

| Capability | Status |
|---|---|
| Sub-50 ms scoring, measured | **Done** — 10.7 ms p99 |
| Rules / model / policy layering | **Done** |
| Per-decision explanations and reason codes | **Done** |
| Train/serve feature parity, enforced by test | **Done** |
| Drift monitoring (PSI, KS) with action bands | **Done** |
| Cold-start state warming | **Done** |
| Container image, CI, deployed demo | **Done** |
| Audit record *content*, versioned and hashed | **Done** |
| Audit record *persistence* | **Missing** — §7 |
| Partition-by-card scale-out | **Designed, unproven** — §4 |
| `KafkaBroker` against a real broker | **Untested** — §4 |
| Concurrency-safe shared state | **Not solved** — §5 |
| State recovery on rebalance | **Warm-window only** — §6 |
| Shadow / dual scoring | **Not built** — §9 |
| Label maturation handling | **Not applicable to synthetic data** — §9 |

The honest summary: the *decisioning* is production-shaped, and the
*operational substrate around it* — durable audit, proven partitioning, safe
shared state, lifecycle management — is where the remaining work is.

---

## Sources

- [UK Finance, UK Payment Markets 2026](https://www.ukfinance.org.uk/system/files/2026-08/PaymentMarketsReport_2026Summary.pdf)
  — 26.6 billion debit card payments in 2025.
- [Black Friday 2025 card spending](https://ts2.tech/en/black-friday-2025-uk-card-spending-surges-as-nationwide-reports-13-6-jump-in-transactions/)
  — Nationwide peak of ~255 payments per second.
