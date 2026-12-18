# Project Context

## Project

**Corporate Operations Agentic AI Assistant with Human Approval Controls**

This is a 15-day implementation project for a secure corporate operations assistant using synthetic users and synthetic operational data. Day 1 establishes the foundation and governance framework; executable agent behavior is intentionally out of scope for this day.

## Objective

Develop an auditable assistant that can:

- Answer employee questions from approved corporate policies and knowledge sources.
- Plan multi-step workflows for report preparation, task prioritization, and follow-up drafting.
- Analyze approved operational data for trends, anomalies, and recommended next steps.
- Use approved tools only with explicit, least-privilege permissions.
- Request human approval before sensitive or consequential actions.
- Provide a reproducible FastAPI and Streamlit experience with traceable decisions.

## Architecture decisions

| Area | Decision | Rationale |
| --- | --- | --- |
| Inference | Ollama local models by default | Local-first development, data control, and no paid OpenAI dependency |
| Orchestration | LangGraph | Explicit state, branching, checkpoints, interrupts, and approval-aware workflows |
| LLM integration | LangChain | Prompts, model adapters, tools, callbacks, and tracing hooks |
| Analytics | Pandas, NumPy, SQL, LightGBM, and JAX where justified | Reproducible operational analytics and room for classical ML/accelerated numerical work |
| Experiment tracking | MLflow | Track model/configuration versions, evaluation results, and run metadata locally |
| API/UI | FastAPI and Streamlit | Separate auditable service boundary from an accessible internal interface |
| Storage | Local files/SQLite for development; optional PostgreSQL/Supabase adapter | Local-first with configurable free-tier cloud support, never a paid-service requirement |
| Packaging | Git and Docker | Reproducible source history and portable local deployment |
| Authorization | Application-enforced RBAC, tool allowlists, row/data scopes | Prompts and model behavior are not security boundaries |

## Trust boundaries

User input, uploaded files, retrieved policies, database rows, tool results, model output, and optional external content are untrusted. The application must validate, classify, authorize, and audit data as it crosses boundaries. System policy, authorization code, and approval state are trusted control-plane inputs and must not be overridable by retrieved text or user prompts.

## Safety rules

The central rules are defined in [docs/GOVERNANCE.md](docs/GOVERNANCE.md). In summary:

- Least privilege is the default; deny by default and fail closed.
- Read-only assistance can be automated only within the user’s authorized data scope.
- Drafts are not sends. The assistant must never send email/external messages autonomously.
- No production mutation, payment approval, permission change, unrestricted SQL, or external/irreversible action is autonomous.
- Sensitive or consequential actions require an eligible human approver, a clear preview, explicit approval, expiry, and an audit record.
- Stop and cancellation requests take precedence over pending execution.
- Ambiguous identity, authorization, data scope, policy interpretation, or tool state must stop or ask for human review.

## Project scope

In scope: synthetic corporate roles and data; approved policy/task retrieval; read-only KPI queries; task-priority and escalation-risk scores; report preparation; follow-up drafting; approval-aware workflows; audit logs; FastAPI; Streamlit; evaluation and KPI tracking; local Docker workflow; optional PostgreSQL adapter.

Out of scope: autonomous communication or production writes; payment decisions; permission administration by the agent; unrestricted SQL; real employee data; paid API dependency; broad web automation; autonomous deployment to production.

See [docs/PROJECT_SCOPE.md](docs/PROJECT_SCOPE.md) for the detailed scope, role matrix, tool matrix, and schedule.

## Day 1 completed work

- Created a new Git repository with `main` and `development` branches.
- Added repository hygiene rules in `.gitignore`.
- Added a dependency placeholder in `requirements.txt`; no runtime dependencies are installed or pinned yet.
- Defined the project objective, architecture decisions, trust boundaries, safety rules, scope, and 15-day schedule.
- Added the central governance policy covering roles, permissions, tools, data access, sensitive actions, approvals, prompt injection, leakage prevention, audit logging, and stop/cancellation controls.
- Added KPI definitions preserving all ten metrics from the project specification.
- Added persistent instructions for future Codex sessions in `AGENTS.md`.

## Day 2 completed work

- Added provider-neutral SQL schema for approved knowledge, tasks, metrics,
  allowlisted tools, agent-run audit metadata, feedback, and approval state.
- Added ownership, access classification, freshness timestamps, keys,
  relationships, lifecycle checks, and indexes.
- Added parameterized, named read-only analytical query templates with SQLite
  and PostgreSQL turnaround-time variants.
- Added a Python database configuration/data-access layer and initialization
  script. SQLite is the default; PostgreSQL/Supabase is optional and selected
  only through environment variables.
- Added schema/query validation tests using synthetic fixtures and documented
  the tables in `docs/data_dictionary.md`.

## Day 1 decisions

- Documentation-only foundation; no agent implementation, API, UI, model call, or tool executor is included yet.
- Synthetic identities and synthetic operational data are mandatory for development and demonstrations.
- Ollama is the default inference path; any model used later must be evaluated for groundedness, safety, latency, and local resource needs.
- Human approval is an application state transition controlled by an eligible human, not a natural-language model decision.
- PostgreSQL/Supabase support will be an adapter/configuration choice, not a hard dependency.
- KPI definitions use auditable numerator/denominator or measurement rules and must be versioned with evaluation datasets.

## Day 2 decisions

- `tasks.completed_at` is stored to support a reproducible average-turnaround
  query; `approvals.expires_at` is stored to support explicit expiry states.
- `metrics.owner` is required to satisfy the source-governance rule that every
  data source has an owner, access level, and freshness timestamp.
- The data-access layer exposes only named query templates. Future service code
  must perform authentication, RBAC, purpose, and data-scope checks before
  passing scope parameters to those templates.
- No database file, raw data, credential, or model artifact is committed.

## 15-day schedule

| Day | Focus | Exit artifact |
| --- | --- | --- |
| 1 | Use case and governance | Scope, roles, policies, KPIs, Git foundation |
| 2 | Data and SQL design | SQL schema, safe analytical queries, provider configuration, validation tests |
| 3 | Data and knowledge foundations | Ingestion contract, retrieval corpus, data-access scopes |
| 4 | Model and prompt baseline | Ollama model adapter, prompt templates, structured-output contract |
| 5 | LangGraph workflow skeleton | State graph, checkpoints, routing, error states |
| 6 | Approved tools | Policy search, task search, read-only SQL KPI tool interfaces |
| 7 | Analytics capabilities | Priority and escalation-risk scoring with baseline evaluation |
| 8 | Report and follow-up planning | Report plan and non-sending draft workflow |
| 9 | Human approval controls | Approval requests, eligibility, expiry, rejection, cancellation, resume |
| 10 | Safety hardening | Prompt-injection defenses, leakage controls, tool validation, fail-closed behavior |
| 11 | Auditability | Correlation IDs, structured audit events, trace/replay metadata |
| 12 | FastAPI service | Authenticated endpoints, request lifecycle, health/readiness, error model |
| 13 | Streamlit interface | Role-aware UI, previews, approval actions, stop controls |
| 14 | Evaluation and operations | KPI dashboard, MLflow tracking, Docker workflow, security checks |
| 15 | Final validation | End-to-end tests, documentation, demo script, risk register, release review |

## Pending tasks after Day 2

- Complete the broader local development baseline and choose additional pinned
  packages only when needed by the next implementation slice.
- Implement server-side identity/RBAC and scoped data access.
- Build the LangGraph state machine and approved tool interfaces.
- Add approval persistence, expiry, cancellation, audit events, and replay metadata.
- Add model evaluation, MLflow tracking, FastAPI endpoints, Streamlit screens, Docker assets, and tests.
- Validate all KPI definitions on a fixed, versioned evaluation dataset.
