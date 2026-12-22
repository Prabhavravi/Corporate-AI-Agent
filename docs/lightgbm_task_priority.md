# LightGBM Task-Priority Model

## Target and scope

The model predicts the existing synthetic `operational_tasks.priority` label
(`low`, `medium`, `high`, or `critical`) as a multiclass classification task.
The score is analytical and advisory. It does not authorize, execute, reorder,
or otherwise mutate work, and it must not be used as an employment or
disciplinary decision.

Training is separate from inference:

```bash
PYTHONPATH=src python scripts/train_lightgbm.py
```

The LightGBM text artifact and its load configuration are written to the
ignored `models/` directory. Reviewable evaluation outputs are written to:

- `reports/lightgbm_task_priority_evaluation.json`
- `reports/lightgbm_task_priority_feature_importance.csv`
- `reports/lightgbm_task_priority_feature_definitions.json`
- `reports/lightgbm_task_priority_config.json`

Model binaries are not committed; the training command is the reproducible
artifact-generation path.

## Features and leakage controls

The source `priority` column is the label and is excluded from every feature
matrix. The approved feature contract contains:

- days until due and an overdue indicator relative to the server-supplied
  `as_of` timestamp;
- task age, current lifecycle status, team/department, and source `risk_score`;
- team workload, team completion rate, and team mean risk calculated from
  lifecycle/risk fields only.

`updated_at`, `completed_at`, descriptions, owners, access classifications, and
task identifiers are not model features. Validation rejects missing required
inputs, unknown statuses, invalid dates, and risk values outside 0–1.

## Evaluation

The fixed seed is `20261218`. The 120 synthetic rows are split by class into
70 training, 25 validation, and 25 test rows. The test results from the saved
run are:

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC (OVR macro) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LightGBM | 0.1600 | 0.1146 | 0.1307 | 0.1167 | 0.3701 |
| Majority baseline | 0.4400 | 0.1100 | 0.2500 | 0.1528 | 0.5000 |

The model does not beat the simple baseline on this split. That is an actual
evaluation result, not a tuning target to hide; the artifact is therefore a
development/evaluation model and not evidence of production utility.

The largest global gain importances in this run are `task_age_days`,
`team_workload`, `risk_score`, `days_until_due`, and `team_mean_risk_score`.
These describe associations in a small synthetic snapshot, not causal drivers.

## Agent integration

The fixed `task_priority_scoring` registry entry loads the reviewed artifact,
re-applies team/access/owner scope filtering, and returns:

- predicted priority;
- a continuous `priority_score` in `[0, 1]`, calculated from class
  probabilities using low=0.25, medium=0.50, high=0.75, critical=1.00;
- confidence and per-class probabilities;
- model version, score interpretation, and global feature importance.

The tool has no threshold-setting or action-execution capability. The model
cannot override authorization, policy, cancellation, approval, or human review.
The separate `escalation_risk_scoring` entry fails closed until a separately
defined and evaluated escalation target is approved.

## Limitations and follow-up

The dataset is synthetic, small, and a single snapshot. Status and team
aggregates are contextual features, not causal or historical evidence. Before
any operational use, add a versioned time-based evaluation set, calibration and
uncertainty review, drift monitoring, governance review, and an explicit human
decision policy.
