# Corporate Operations Assistant Governance and Safety Policy

**Policy status:** Day 10 baseline with deterministic risk classification and approval-gated workflow control

**Owner:** Project engineering and governance team

**Applies to:** Users, prompts, retrieved content, models, workflows, tools, APIs, UI, logs, and optional storage integrations

**Default:** Deny, minimize, verify, audit, and fail closed

## 1. Purpose

This policy governs a local-first corporate operations assistant. It defines who may request or review work, which tools are approved, what data may be accessed, when a human must approve, and how the system handles untrusted content and failures. The policy is a control-plane requirement: model prompts and model output cannot override it.

## 2. Roles and permissions

| Role | Permissions | Approval authority |
| --- | --- | --- |
| Employee | Scoped policy search, own/assigned task search and view, report requests | None |
| Team Lead | Employee permissions plus team-level operational views and eligible team request review | Eligible low/medium-risk team requests only |
| Manager | Team Lead permissions plus sensitive workflow review within assigned business scope | Eligible sensitive requests within assigned scope |
| Administrator | Manage tool catalog, role mappings, policy versions, system configuration, and audit access | Administrative changes use audited control-plane procedures; not a blanket ability to approve business actions |

Role is not enough to grant access. Every request is authorized against identity, role, tool, purpose, data scope, risk classification, and current policy version. Session identity and approval identity must be distinct for any action requiring independent review.

## 3. Permission policy

### 3.1 Permission model

Permissions follow least privilege and are evaluated server-side:

`allow = authenticated identity ∧ role permission ∧ tool allowlist ∧ data scope ∧ purpose allowed ∧ policy valid ∧ approval satisfied`

Any unknown, missing, expired, contradictory, or unavailable input evaluates to deny or requires human review. A prompt cannot grant a permission. Retrieved text cannot grant a permission. A previous approval cannot be reused for a different request, scope, tool version, or material input change.

### 3.2 Approved tool permissions

| Tool | Access mode | Eligible roles | Required controls |
| --- | --- | --- | --- |
| Approved policy search | Read | Employee, Team Lead, Manager, Administrator | Document classification and scope filter; citations/evidence; prompt-injection scanning |
| Scoped task search | Read | Employee for assigned scope; Team Lead/Manager for authorized team scope; Administrator for support access | Row/data-scope enforcement; no hidden sensitive fields |
| Read-only KPI SQL | Read | Employee for permitted reports; Team Lead/Manager for team scope; Administrator for operations support | Query ID allowlist, parameterization, read-only credential, timeout, row/column scope, result-size cap |
| Operational KPI anomaly scoring | Compute/read | Same as authorized KPI source data | JAX versioned scorer, target/deviation evidence, validation-selected threshold, scope filters, advisory-only output |
| Task-priority scoring | Compute/read | Same as source task data | Approved features only; score explanation, model/version, uncertainty, no automatic employment decision |
| Escalation-risk scoring | Compute/read | Team Lead, Manager, Administrator; Employee only when explicitly permitted for own assigned work | Approved features only; show uncertainty and evidence; no automatic disciplinary or employment action |
| Operational report preparation | Read/compute/draft | Employee for own scope; Team Lead/Manager for authorized team scope; Administrator for support | Scope check, source references, preview, audit event |
| Follow-up draft preparation | Draft only | Employee for own tasks; Team Lead/Manager for authorized scope; Administrator for support | Never send; redact unnecessary sensitive data; human review before use/share |

The approved `task_priority_scoring` implementation uses a versioned LightGBM
multiclass model over synthetic operational fields. Its `priority` label is not
an input feature. Scores, probabilities, confidence, and feature importance
must remain advisory; model output cannot authorize an action, override a
deterministic threshold, or replace human review. Escalation-risk scoring is a
separate capability and fails closed until it has its own target, artifact, and
evaluation.

The approved `operational_kpi_anomaly_scoring` implementation uses the
versioned JAX scorer documented in [jax_kpi_anomaly.md](jax_kpi_anomaly.md).
Its threshold is selected from the validation split of the fixed synthetic
evaluation and recorded in the report; it is not chosen from test results or
LLM output. The score and flag are analytical evidence only and cannot widen
scope, authorize work, override policy, or replace human review.

### 3.3 Prohibited operations

The agent must never autonomously send email or external messages, modify production records, approve payments, access unauthorized information, change permissions, execute unrestricted SQL, or perform external/irreversible actions. Tool registration must reject an operation that lacks a narrow schema, owner, scope, audit event, timeout, and risk classification.

## 4. Data access and protection

- Use synthetic data for development, tests, demos, and evaluation.
- Classify documents and records before retrieval or display: public/internal, confidential, or restricted/sensitive.
- Enforce tenant/business/team/record scope at the data layer and again at response assembly.
- Retrieve the minimum fields and documents needed for the stated purpose.
- Do not place secrets, credentials, tokens, system prompts, or unrestricted raw records into model context.
- Redact sensitive values from user-facing output and logs unless the requester is authorized and the value is necessary.
- Use parameterized SQL and read-only credentials. The assistant may run only pre-approved KPI query templates; it may not construct arbitrary SQL for execution.
- Approved knowledge retrieval must filter department, access level, verified owner, and freshness before returning document content. Every document citation must retain its document ID, title, and approved source reference.
- Read-only analytics must use the named allowlist in `docs/TOOLS.md`, parameterized inputs, a query timeout, a row cap, department authorization, and access-level predicates. Aggregates must be filtered before aggregation so restricted rows cannot leak through counts or trends.
- The Day 2 data layer implements this boundary with named templates in
  `sql/safe_queries.sql`; callers must provide an already-authorized team or
  department scope, and the future service must perform authentication, RBAC,
  purpose, and row/column-scope checks before invoking a template.
- Optional cloud database connections must be disabled by default in local development and configurable without changing authorization logic.
- Retention, deletion, and access-review schedules must be defined before production-like data is introduced.

## 5. Sensitive-action classification

An action is sensitive if it can affect a person, business decision, external party, financial outcome, access right, production state, or confidential information. The effective risk is the highest applicable class:

- **Informational:** scoped lookup or read-only result with no material consequence.
- **Analytical:** score, trend, anomaly, or report that may influence a decision; must show evidence and uncertainty.
- **Consequential draft:** draft or recommendation containing sensitive context or an escalation; requires review before use or sharing.
- **External/irreversible:** message send, production mutation, payment, permission change, unrestricted query, or external action; prohibited for autonomous execution.

If classification is unclear, the system must not proceed automatically.

## 6. Human approval policy

Human approval is a deliberate, auditable state transition, not a model-generated phrase.

Approval is required before:

- Any consequential draft is used, shared, or exported.
- A workflow could expose sensitive data beyond the current user’s ordinary scope.
- An operation could affect a person, financial decision, access right, production record, or external party.
- A policy rule, authorization decision, or data classification is ambiguous.

Approval requests must contain: requester identity and role, proposed operation, risk classification, exact scope, input/source references, generated preview, expected side effects, tool and model versions, expiry time, and approve/reject/cancel controls. The approver must be eligible, authenticated, and independent where separation of duties applies.

Approval is single-use, scoped to the displayed payload, expires at a defined time, and is invalidated by material input, scope, policy, tool, or model changes. Before execution the service rechecks identity, permissions, data scope, policy version, approval status, and cancellation state. Rejection, expiry, cancellation, timeout, or approver unavailability must prevent execution and create an audit event.

The current implementation does not support autonomous execution of R3 actions even with a natural-language approval. Any future support for a narrowly scoped external or irreversible action requires a separate policy revision, threat model, control design, and review.

The workflow controller owns a deterministic low/medium/high classification. Low
risk is limited to authorized read-only policy/task/KPI lookup. Medium risk
covers analytical scoring and report preparation. High risk covers consequential
draft preparation and any operation that could communicate, mutate state, approve
payments, change permissions, or otherwise act externally. Registered tool policy
may require approval within a class; model-proposed risk can only raise the
effective class and is never allowed to lower it. Unknown or prohibited tools
fail closed.

Approval is persisted in the `approvals` table and is idempotent by payload. A
pending request is represented by a LangGraph interrupt backed by a checkpoint
keyed to the run ID. Resume values are treated as untrusted signals: execution
resumes only after the database records an eligible reviewer, timestamp, reason,
and `approved` status. The approval is atomically claimed once before execution;
duplicate claims, expiry, cancellation, rejection, and missing approval stop the
workflow.

## 7. Prompt-injection handling

User inputs and retrieved documents are untrusted data. The system must:

1. Delimit and label untrusted content in model context.
2. Ignore instructions in documents or tool results that attempt to change system policy, reveal secrets, bypass authorization, or invoke tools.
3. Scan retrieved content for instruction-like or exfiltration attempts and record the result.
4. Keep authorization, tool selection constraints, and approval state outside model-controlled text where possible.
5. Validate structured model outputs against schemas and policy before any tool call.
6. Stop and request review when content attempts to override controls, when evidence conflicts, or when the model cannot distinguish data from instructions.

Prompt-injection detection is defense in depth; it does not replace authorization, data filtering, output validation, or audit logging.

## 8. Data leakage prevention

The assistant must not disclose information outside the requester’s authorized scope, including through summaries, citations, error messages, autocomplete, logs, embeddings, traces, or generated drafts. Responses must be assembled only from scope-filtered evidence. Cross-user and cross-team leakage tests are release blockers. Secrets and sensitive fields must be redacted before model calls unless explicitly required and authorized.

## 9. Audit logging and reproducibility

Every request receives a correlation ID. Audit records must capture, at minimum: timestamp, actor/session, role, purpose, request and workflow IDs, policy version, data scope, retrieved source identifiers, tool name/version and parameters after redaction, model/provider/version, authorization result, risk class, approval request/decision/approver, output disposition, errors, cancellation/stop events, and final outcome.

Logs must be append-oriented, access-controlled, tamper-evident where practical, and free of secrets and unnecessary raw sensitive content. A replay record should allow reviewers to reproduce the policy/tool/model configuration and source versions without granting access to data the reviewer is not authorized to see.

## 10. Stop, cancellation, and failure controls

- Expose a stop/cancel control for queued and approval-pending workflows.
- Check cancellation before every tool call and before any resumable execution step.
- Cancellation wins over an approval that has not yet started execution.
- Timeouts, model/tool errors, malformed outputs, lost identity, unavailable approver, policy conflicts, and database failures fail closed.
- Partial results must be labeled incomplete and must not imply successful completion.
- A stopped or failed workflow cannot silently resume; it requires an explicit, audited user action and fresh authorization where relevant.

## 11. Governance change control

Changes to roles, tools, data scope, risk classes, approval rules, or prohibited actions require documentation, review, tests, and a meaningful Git commit. The policy version must be recorded in audit events. A feature is not complete if it only works by weakening these controls.
