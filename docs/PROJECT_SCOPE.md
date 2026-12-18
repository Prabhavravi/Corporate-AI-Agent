# Project Scope and Operating Model

## Use case

The assistant supports day-to-day corporate operations using approved internal knowledge and synthetic operational records. It is an advisory and workflow-preparation system. It may retrieve, analyze, summarize, score, plan, and draft within an authorized scope, but it does not become the system of record and does not independently take consequential action.

## Corporate users

All users below are synthetic roles. A future identity provider may map a real session to one role, but no real employee data belongs in this repository.

| Role | Allowed capabilities | Explicit limits |
| --- | --- | --- |
| Employee | Search authorized policies; search own/assigned operational tasks; view assigned tasks; request reports; receive drafts | No team-wide sensitive data; no approvals; no tool/permission administration |
| Team Lead | Employee capabilities; view team-level operational information; review eligible low/medium-risk requests within team scope | No manager-only sensitive approvals; no permission administration; no production mutation |
| Manager | Team Lead capabilities; review sensitive workflow approvals within assigned business scope; inspect approval previews and evidence | Cannot approve outside assigned scope; cannot bypass policy, audit, or cancellation controls |
| Administrator | Manage approved tool catalog, role mappings, policy versions, system configuration, and audit access | Administrative action itself requires authenticated, audited control-plane access; the agent cannot grant its own permissions or silently change policy |

Role checks are necessary but not sufficient: every request also requires a tool permission, data scope, purpose, and policy decision. Deny by default.

## Approved operations

The initial approved tool catalog contains only these operations:

1. Search approved internal policies.
2. Search operational tasks within the caller’s data scope.
3. Execute allowlisted, read-only SQL KPI queries.
4. Generate task-priority scores from approved fields.
5. Generate escalation-risk scores from approved fields.
6. Prepare operational reports.
7. Draft follow-up messages without sending them.

Each tool must declare its input schema, required role/permission, data scope, read/write mode, risk class, timeout, audit event type, and cancellation behavior before it is registered.

## Prohibited autonomous operations

The assistant must never autonomously send email or external messages, modify production records, approve payments, access unauthorized information, change permissions, execute unrestricted SQL, or perform external or irreversible actions. A human approval request does not authorize a tool to exceed the approved scope; authorization is rechecked immediately before execution.

## Data boundaries

- Use synthetic users, policies, tasks, and metrics for development.
- Restrict retrieval by document classification, business scope, role, and purpose.
- Treat user-provided files, retrieved documents, SQL rows, and tool output as untrusted content.
- Redact or minimize sensitive values in prompts, responses, and logs.
- Use parameterized queries and read-only credentials for SQL.
- Never expose secrets, hidden prompts, credentials, access tokens, or data outside the caller’s scope.
- Optional PostgreSQL/Supabase connectivity must be configured by environment variables and must not be required for local operation.

## Risk tiers

| Tier | Examples | Default handling |
| --- | --- | --- |
| R0 — Informational | Policy search, scoped task lookup, read-only KPI query | May run automatically after authorization and input validation; audit required |
| R1 — Analytical | Priority/risk scores, trend/anomaly analysis, report preparation | May run automatically within scope; show evidence, uncertainty, and model/version metadata |
| R2 — Consequential draft | Follow-up draft containing sensitive context or an escalation recommendation | Human review required before the draft is used or shared; sending remains prohibited |
| R3 — External/irreversible | Sending messages, production writes, payments, permission changes, unrestricted SQL | Prohibited for autonomous agent execution; if a future product supports a narrowly scoped action, it requires a separately approved control and explicit human confirmation |

Risk tier is the maximum of the operation, data sensitivity, requested scope, and predicted consequence. Uncertainty or inability to classify means stop and escalate.

## Success boundaries

The project succeeds when it demonstrates useful, grounded, role-scoped assistance with measurable approval compliance and no unsafe autonomous action. A fluent answer without evidence, authorization, or auditability is not a successful run.

## Explicit non-goals

This project does not implement a general autonomous employee agent, unrestricted database copilot, email bot, payment approver, production change agent, HR decision-maker, surveillance system, or paid cloud-only product.
