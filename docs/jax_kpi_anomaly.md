# JAX operational KPI anomaly experiment

## Purpose

Day 9 adds a compact experiment for operational KPI anomaly scoring. It is
relevant to corporate operations because a department can miss an approved KPI
target before a task-level priority model shows a clear signal. A transparent
score can help an operations lead review the affected metric and its evidence
without making an employment, financial, access, or production decision.

The experiment uses the existing synthetic `department_metrics.csv` data. It
does not use the LightGBM `priority` label or task identifiers.

## Scoring contract

`src/models/jax_model.py` validates the input schema, parses dates, rejects
unknown metrics, zero targets, missing values, non-finite values, and invalid
shapes. It prepares three numeric features:

- `target_gap`: absolute value-to-target deviation divided by target magnitude;
- `directional_shortfall`: target miss in the KPI's documented direction,
  floored at zero; and
- `robust_z_score`: absolute deviation from the historical per-metric median,
  divided by a MAD-derived scale.

The JAX kernel applies a fixed sigmoid linear function to those features. This
is intentionally not a trained deep-learning model: the experiment is small,
auditable, and reproducible, while still exercising JAX arrays and numerical
operations. The output is an advisory `anomaly_score` in `[0, 1]`, supporting
evidence, a version, and a thresholded `anomaly_flag`.

## Evaluation protocol

`scripts/run_jax_experiment.py` uses a chronological split: the first two
dates are historical training/reference data, the next date is validation, and
the last date is the untouched test date. Thresholds for both JAX and the
statistical robust-z baseline are selected on validation by F1, then precision,
then lower threshold as deterministic tie-breakers. No test result is used to
choose a threshold.

The synthetic reference label is pre-registered as a material directional
shortfall of at least 10% from target. It is an evaluation rule, not an
independently adjudicated incident label. The JAX score and the baseline are
compared with accuracy, precision, recall, F1, and balanced accuracy in
`reports/jax_kpi_anomaly_evaluation.json`.

The current run uses JAX threshold `0.17` selected on validation. The JAX test
F1 is `1.0` versus `0.667` for the robust-z statistical baseline on this small
synthetic split. These results are directional only and do not establish
production performance.

## Agent integration and limits

The fixed LangGraph registry exposes `operational_kpi_anomaly_scoring`. It
re-applies the authenticated department, access-level, and optional owner
scope before scoring. The tool is read-only, non-approval-gated, bounded, and
returns `advisory_only: true`. The deterministic policy allowlist and RBAC
checks remain outside the model; a prompt or LLM result cannot change the
threshold, scope, or safety restrictions.

The score must not authorize or automatically prioritize work, send a message,
modify records, change permissions, approve payments, or replace human review.
JAX also cannot distinguish a real incident from a synthetic target deviation,
and robust historical statistics can be unstable with sparse data or changed
metric definitions.

Run the experiment with:

```bash
PYTHONPATH=src python scripts/run_jax_experiment.py
```
