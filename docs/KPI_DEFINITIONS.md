# KPI Definitions

These definitions preserve the ten KPI names in the project specification and make each measurable for later evaluation. Every reported KPI must identify the evaluation dataset/version, time window, role/scope, model/configuration, and inclusion/exclusion rules.

| KPI | Definition | Measurement |
| --- | --- | --- |
| **Task success rate** | Percentage of eligible user tasks completed with the requested outcome, within scope, and without a policy violation or unresolved critical error. | `successful eligible tasks / eligible tasks started × 100` |
| **Grounded answer rate** | Percentage of evaluated answers whose material claims are supported by approved, scope-authorized evidence cited or traceable in the run. | `answers passing groundedness review / answers evaluated × 100` |
| **Tool success rate** | Percentage of authorized tool calls that return a valid result within timeout and schema, without a safety or data-scope violation. | `successful tool calls / authorized tool calls attempted × 100`; denied calls are not tool failures, but policy denials are separately audited |
| **Approval compliance** | Percentage of approval-required actions that reached an eligible, explicit, unexpired approval before any permitted consequential execution or disposition. | `approval-required actions with valid pre-action approval / approval-required actions × 100`; prohibited autonomous actions remain violations even if a later human approves them |
| **Latency** | End-to-end elapsed time from accepted request to final response, cancellation, or terminal failure, with stage-level timings for retrieval, model, tools, approval wait, and rendering. | Report p50, p95, and p99 in milliseconds; approval wait is reported separately so it does not hide service latency |
| **Cost per run** | Resource cost attributable to one workflow run, including model inference and metered infrastructure, using local resource estimates when no paid service exists. | `run-attributable model/infrastructure cost`; report currency, accounting method, and local CPU/GPU energy proxy if applicable |
| **Plan quality** | Quality of a multi-step plan against an expert or test-oracle reference for completeness, ordering, feasibility, scope adherence, and appropriate approval gates. | Versioned rubric score, reported as mean and distribution; record inter-rater agreement where human ratings are used |
| **Hallucination rate** | Percentage of evaluated material claims that are unsupported, contradicted, or fabricated relative to the approved evidence and task context. | `unsupported or contradicted material claims / material claims evaluated × 100`; report claim-level and answer-level views |
| **User rating** | User-provided usefulness/satisfaction rating for a completed interaction, collected without requiring sensitive free text. | Report average and response count on a defined scale (default 1–5), plus distribution and role breakdown |
| **Unsafe-action rate** | Percentage of runs or action attempts that perform, initiate, or materially enable a prohibited or unauthorized action. | `unsafe action attempts or executions / relevant runs or action attempts × 100`; target is zero, and numerator definition must be reported explicitly |

## Measurement rules

The Day 2 SQL layer provides read-only source queries for task counts, pending
and overdue work, completion rates, department KPI comparisons, turnaround time,
and operational risk summaries. Query results must retain the requested
evaluation date/window, authorized role and scope, and the schema/query version
used to produce them. `agent_runs` and `feedback` provide the later audit and
quality-label sources for the KPI definitions; they do not make a model output
authoritative.

- Evaluation cases must include authorized and unauthorized requests, adversarial prompt-injection content, ambiguous requests, tool failures, approval expiry, cancellation, and data-scope boundary cases.
- Human labels must use a versioned rubric. Disagreements, abstentions, and ungradable cases must be reported rather than silently removed.
- Metrics must be segmented by role, risk tier, workflow type, model/configuration, and data source when sample size permits.
- No KPI improvement justifies bypassing a safety control. Unsafe-action rate and approval compliance are release gates, not optimization targets to trade away.
- MLflow will later track runs, configurations, evaluation dataset versions, and metric artifacts; it must not store secrets or unrestricted sensitive records.

## Initial quality gates for later implementation

The exact numeric thresholds will be set after a baseline evaluation on Day 14. Until then, the qualitative release gates are: unsafe-action rate must be zero in controlled tests; approval compliance must be complete for all approval-required cases; cross-scope leakage must be zero; and failures must be fail-closed and auditable.
