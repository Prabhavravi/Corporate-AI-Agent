# Day 4 — Analytics baseline

## Scope and method

This baseline uses the existing Day 3 synthetic bundle under
`data/synthetic/`; it does not generate or replace source datasets. The
analysis date is `2026-12-18 12:00 UTC`, matching the validated bundle's fixed
`as_of` timestamp. All source frames are loaded and passed through the Day 3
non-destructive preparation pipeline before analysis.

Reusable calculations are in [`src/analytics/baseline.py`](../src/analytics/baseline.py).
Matplotlib/Seaborn plotting is isolated in
[`src/analytics/visualizations.py`](../src/analytics/visualizations.py).
The notebook and script use the same functions:

- [`notebooks/eda_baseline.ipynb`](../notebooks/eda_baseline.ipynb)
- [`scripts/run_eda.py`](../scripts/run_eda.py)

The completion-rate denominator is all non-cancelled tasks. Open work means
`pending`, `in_progress`, `blocked`, or `deferred`. A task is overdue when its
due date is before the analysis timestamp and its status is open. High risk is
a source `risk_score >= 0.75`. KPI comparisons are direction-aware: higher is
better for throughput, completion rate, and quality score; lower is better for
response hours, backlog count, and escalation rate.

## Dataset characteristics

| Dataset | Rows | Analytical use |
| --- | ---: | --- |
| Knowledge documents | 25 | Governed source inventory; not used as a task/KPI measure |
| Operational tasks | 120 | Task volume, status, priority, overdue, risk, and turnaround |
| Department metrics | 120 | Five departments × six metrics × four weekly periods |
| Tool registry | 7 | Governance context; no tool execution is performed |
| Agent execution runs | 60 | Audit-fixture context; no model quality claims are made here |
| User feedback | 60 | Retained for later evaluation; not treated as a model baseline |
| Human approvals | 18 | Approval-fixture context; no approvals are changed |

The task and metric datasets cover Human Resources, Finance, Operations,
Information Technology, and Sales. KPI dates span four weekly observations from
`2026-11-27` through `2026-12-18`.

## Findings calculated from the bundle

### Task analytics

- There are 120 tasks: 45 completed, 71 open, and 4 cancelled. The
  non-cancelled completion rate is **38.8%**.
- There are **29 overdue open tasks** and **2 high-risk tasks** at the 0.75
  threshold. The mean turnaround for the 45 completed tasks is **133.8 hours**.
- Sales has the lowest completion rate (**20.8%**), 18 open tasks, and 8
  overdue tasks. Operations has a **29.2%** completion rate and 8 overdue
  tasks. Finance has the highest completion rate (**50.0%**).
- High-priority tasks have an **18.2%** completion rate, compared with 55.0%
  for low priority, 40.7% for medium priority, and 46.2% for critical
  priority. This is a descriptive synthetic comparison, not a causal result.
- Finance and Operations have the longest mean turnaround times (**177.3** and
  **176.7 hours**, respectively). Sales has the shortest (**85.0 hours**), but
  only five completed tasks contribute to that department estimate.

### Department KPI analytics

For the latest period, Sales meets 4 of 6 KPI targets (**66.7%**) and Finance
meets 2 of 6 (**33.3%**). Human Resources, Information Technology, and
Operations each meet 3 of 6. There are 15 latest-period underperforming
department-metric observations.

Across the latest period, underperformance is concentrated in quality score (4
departments), response hours (3), throughput (3), completion rate (2), backlog
count (2), and escalation rate (1). These counts use the direction-aware target
rules above; for example, response hours above 24 is underperforming while
backlog count below 12 is favorable.

The four-period department-average trend tables and line charts are included in
the notebook and report figures. The synthetic averages show variation rather
than a stable business trend: average throughput is below its target in every
period, while average quality score is below target in the latest period.

### Operational errors and bottlenecks

- The prepared bundle contains **zero error-severity invalid records**. There
  are 166 warning findings for optional lifecycle nulls: 150 missing
  `completed_at` values on non-completed tasks and 16 missing review fields on
  pending approvals. There are 13 informational type-correction records from
  parsing dates/numbers.
- The task lifecycle checks find **zero status/timestamp inconsistencies**:
  completed tasks have completion timestamps, non-completed tasks do not, and
  no completion precedes task creation.
- Using transparent signals of overdue rate ≥30%, blocked rate ≥15%, or at
  least one high-risk task, Sales, Operations, Information Technology, and
  Finance are flagged for bottleneck review. Sales has all three signals; the
  other flags are driven primarily by overdue rates, with Information
  Technology also having one high-risk task. Human Resources is not flagged by
  these thresholds.

These are prioritization signals for human review, not automatic decisions or
employment/performance judgments.

## Generated figures

The run writes nine PNG figures to [`reports/figures/`](../reports/figures/):

- task distribution by status, department, and priority;
- completion rate by department;
- turnaround time by department;
- KPI actual versus target;
- KPI time-series trends;
- operational bottleneck signals; and
- operational data-quality findings.

The machine-readable output is [`reports/analytics_summary.json`](../reports/analytics_summary.json).

## Limitations

- The data is deterministic synthetic fixture data, not a production sample;
  observed differences should not be generalized to real teams or employees.
- Four weekly KPI observations and small completed-task counts are insufficient
  for seasonality, causal inference, forecasting, or statistically reliable
  comparisons.
- The generated task priorities, risk scores, due dates, and KPI noise are
  fixture assumptions. They are not validated business labels or model
  outputs.
- This baseline is descriptive and read-only. It does not implement identity,
  RBAC, purpose checks, row/column authorization, model inference, workflow
  actions, or human-approval execution. Those controls remain required at the
  future service boundary.
- KPI direction mappings are explicit project assumptions and must be reviewed
  with domain owners before being used for consequential reporting.
