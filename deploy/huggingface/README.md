---
title: FraudLens
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Real-time card fraud detection with explainable decisions
---

# FraudLens

Real-time card-fraud detection combining a versioned rule engine, a calibrated
LightGBM model, and per-decision SHAP explanations rendered as analyst-readable
reason codes.

**[Source on GitHub](https://github.com/abhinavxshrivastav/fraudlens)**

## What you are looking at

The **live monitor** replays the held-out test fold — data the model has never
seen — through the real scoring path. The alerts are genuine detections, not a
scripted animation.

The **threshold simulator** is the page worth opening. It answers the question
the whole project is about: where should the decision line go? Drag it and watch
precision, recall, analyst workload and expected cost move together. Raise the
false-positive friction cost and the optimum climbs, because declining a genuine
customer got more expensive.

## Results

Test fold, scored once, thresholds selected on validation:

| Model | PR-AUC | Precision | Recall | Alert rate | Expected cost |
|---|---:|---:|---:|---:|---:|
| Rules only | 0.4282 | 0.551 | 0.695 | 0.751% | £43,594 |
| **LightGBM** | 0.8277 | **0.958** | 0.788 | **0.491%** | **£29,108** |

33% lower expected cost than the rules baseline — nearly double the precision on
a third fewer alerts.

## Two honest caveats

**Trained on synthetic data.** The generator is realistic in structure but easier
than reality. These figures demonstrate methodology, not production performance.

**Cold start.** The Space sleeps after 48 hours idle; the first request after
that takes 30–90 seconds while the container starts and the feature store warms.

Limitations, known calibration weaknesses and retraining triggers are documented
in the [model card](https://github.com/abhinavxshrivastav/fraudlens/blob/main/docs/MODEL_CARD.md).
