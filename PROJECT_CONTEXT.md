# Project Context

## Project

**Corporate Operations Agentic AI Assistant with Human Approval Controls**

This is a 15-day implementation project for a secure corporate operations assistant using synthetic users and synthetic operational data. Day 1 established the foundation and governance framework; Day 6 now adds the bounded LangGraph/LangChain agent core while keeping external and irreversible actions out of scope.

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

## Day 3 completed work

- Added deterministic Pandas/NumPy generators for knowledge documents,
  operational tasks, department metrics, tool registry, agent execution runs,
  user feedback, and human approvals across Human Resources, Finance,
  Operations, Information Technology, and Sales.
- Generated 25 knowledge documents, 120 tasks, 120 KPI observations, 7 tools,
  60 execution runs, 60 feedback records, and 18 approval records using seed
  `20261218`. All records are synthetic and schema-aligned with Day 2.
- Added fixed evaluation fixtures with 16 cases covering normal questions,
  task searches, KPI questions, ambiguity, unauthorized and sensitive actions,
  prompt injection, invalid tool arguments, and missing information.
- Added reusable non-destructive Pandas/NumPy preparation functions for missing
  values, duplicates, type correction, date/status/priority/access validation,
  ownership, freshness, risk scores, and referential integrity.
- Added bundle loading, explicit access-level/scope filtering, row-level
  validation annotations, and a retained validation issue report. The generated
  bundle produced zero error-severity findings; 166 warnings are documented
  optional lifecycle nulls and 13 info records are type corrections.
- Added Day 3 tests for reproducibility, governance metadata, authorization and
  restricted access behavior, stale data, invalid values, duplicates,
  references, and non-destructive handling of invalid rows.
- Documented the generation and preparation contract in
  `docs/DATA_PREPARATION.md` and pinned tested Pandas/NumPy versions.

## Day 4 completed work

- Added reusable, read-only Pandas/NumPy analytics for task volume, status and
  priority, overdue and high-risk work, completion rate, turnaround time,
  department KPI performance, direction-aware actual-versus-target comparison,
  underperforming metrics, operational bottlenecks, lifecycle inconsistencies,
  and validation findings.
- Added separate Matplotlib/Seaborn plotting functions and generated nine
  report figures under `reports/figures/` from the existing validated synthetic
  bundle without regenerating source datasets.
- Added `notebooks/eda_baseline.ipynb`, `scripts/run_eda.py`,
  `docs/analytics_baseline.md`, `reports/analytics_summary.json`, and
  `tests/test_analytics.py`.
- Pinned tested Matplotlib and Seaborn versions in `requirements.txt`.

## Day 4 decision

- The requested Day 4 analytics baseline was implemented before the original
  schedule's model/prompt baseline. Model integration remains out of scope for
  this slice; analytics are descriptive, deterministic, and read-only.

## Day 5 completed work

- Added strict Pydantic structured-output schemas for intent results, plan
  steps/tool calls, agent plans, evidence context, citations, and final
  responses.
- Added centralized environment-configured Ollama settings and a LangChain
  `ChatOllama` adapter with bounded retries, timeout/provider failure handling,
  fenced/embedded JSON recovery, deterministic validation, and safe fallbacks.
- Added independent intent identification, plan generation, and response
  generation components with prompt templates.
- Added deterministic plan checks for the approved tool allowlist and
  approval-gated draft tools. Unauthorized and ambiguous intents do not enter
  plan generation. Response citations/actions must match caller-supplied
  evidence/actions; the model cannot fabricate them.
- Added mocked unit tests for valid outputs, malformed JSON, missing fields,
  invalid tools, permission-field rejection, unauthorized/ambiguous intents,
  citation grounding, model unavailability, timeouts, and retry bounds.

## Day 5 decisions

- The model layer is advisory only. It cannot authenticate, authorize, grant
  permissions, execute tools, approve actions, or change records.
- `CORP_OLLAMA_BASE_URL`, `CORP_OLLAMA_MODEL`, `CORP_OLLAMA_TEMPERATURE`,
  `CORP_OLLAMA_TIMEOUT_SECONDS`, and `CORP_LLM_RETRY_LIMIT` centralize model
  configuration; common unprefixed aliases are accepted as fallbacks.
- Invalid or incomplete output fails closed to an ambiguous intent, a no-step
  plan, or a response that states no validated answer was produced. Raw prompts
  and model output are not written to validation logs.

## Day 6 completed work

- Added `src/agent/state.py` with a typed LangGraph state separating one
  workflow execution, short-term conversation context, and redacted audit
  events. It includes bounded tool/recovery/workflow controls and cancellation
  state.
- Added `src/agent/graph.py` with explicit planner-executor-verifier nodes for
  goal interpretation, permission checking, plan creation/validation, approval
  routing, tool selection/execution, observation, verification, bounded
  reflection/recovery, and cited response generation.
- Added `src/agent/policies.py` with deterministic role/tool authorization and
  data-scope checks. Model output cannot widen identity, role, access levels,
  team scope, approval state, or the tool allowlist.
- Added `src/agent/executor.py` with a fixed registry for policy lookup, scoped
  task search, named read-only KPI queries, priority scoring, escalation-risk
  scoring, report preparation, and non-sending follow-up drafts. Tool inputs
  use Pydantic schemas and every definition has a permission scope, approval
  flag, timeout, and handler.
- Added mocked graph tests for normal execution, unauthorized requests,
  invalid-plan recovery, tool failure/retry termination, approval gating,
  argument validation, data-scope denial, and cancellation.
- Added the LangGraph workflow diagram and state/tool boundary documentation in
  `docs/ARCHITECTURE.md`; pinned tested `langgraph==1.3.3`.

## Day 6 decisions

- The graph receives authenticated identity and already-authorized data scopes
  from its caller. This slice does not invent authentication or persist
  approvals; it fails closed when role, scope, plan, tool, or approval checks
  are unavailable.
- Tool registration is application-owned and static. No model-generated tool,
  unrestricted SQL, production mutation, message send, payment action,
  permission change, or irreversible operation is executable.
- Recovery is bounded separately for invalid plans and tool/verification
  failures. A failed or cancelled run does not silently resume.
- Final source citations are rebuilt from tool results so the model can draft
  wording but cannot invent or remove the workflow’s evidence references.

## Day 7 completed work

- Added `src/tools/knowledge.py` with keyword retrieval over the approved
  synthetic knowledge corpus, explicit department and access-level filtering,
  verified synthetic ownership, freshness validation, bounded results, and no
  unauthorized document exposure.
- Added `src/tools/sql_tool.py` with a typed allowlist for task counts, pending
  and overdue tasks, KPI comparisons, completion, turnaround time, operational
  risk, and operational trends. Arbitrary SQL text is not accepted.
- Connected both tools to the existing Day 6 static LangGraph registry while
  preserving the `approved_policy_search` and `readonly_kpi_query` tool names.
  The existing executor validates arguments, enforces scope, cancellation, and
  timeouts, and returns structured results.
- Added SQL access-level predicates before aggregation, stricter SELECT-only
  template validation, SQLite read-query timeout handling, and bounded result
  fetching.
- Extended deterministic citations to retain knowledge document titles and
  source references. Empty evidence now produces an explicit ungrounded
  response.
- Added `docs/TOOLS.md`, updated architecture/governance/data dictionary
  documentation, and added tests for authorization, department filtering,
  access restrictions, stale/unowned documents, citations, SQL injection,
  unauthorized departments, row limits, and missing evidence.

## Day 7 decisions

- Keyword retrieval is the default local implementation; semantic embeddings
  are not required for the approved synthetic corpus and remain modular future
  work.
- Freshness and ownership are deterministic data-layer checks. Model output,
  prompts, and document text cannot widen access or override them.
- SQL query names are allowlisted application inputs. Query templates remain
  parameterized, SELECT-only, department scoped, access-level filtered, time
  bounded, and row capped.
- The existing planner/executor/verifier LangGraph remains the only agent
  architecture. Tools are registered through its fixed registry.

## Day 8 completed work

- Added a separate LightGBM training pipeline in
  `scripts/train_lightgbm.py` for multiclass prediction of the existing
  synthetic task-priority label.
- Added `src/models/lightgbm_model.py` with target-free feature engineering,
  artifact loading, input validation, score-range checks, class probabilities,
  confidence, and global feature importance.
- Added reproducible class-preserving train/validation/test splits, a majority
  baseline, actual accuracy/precision/recall/F1/ROC-AUC evaluation, feature
  definitions, model configuration, and a saved local artifact under ignored
  `models/`.
- Registered the LightGBM scorer as the fixed `task_priority_scoring` tool with
  existing authorization scope filters and an explicit advisory-only result.
  The pre-existing escalation-risk entry now fails closed until it has a
  separately approved target and model.
- Added model loading, validation, reproducibility, score-range, feature
  leakage, evaluation, and agent-integration tests.
- Documented the model contract, actual held-out metrics, feature importance,
  limitations, and governance controls in `docs/lightgbm_task_priority.md`.

## Day 8 decisions

- The existing `priority` field is the target, not a feature. Features use due
  urgency, lifecycle state, team workload/completion patterns, task age, and
  validated risk indicators without task identifiers or completion timestamps.
- The LightGBM test result is below the majority baseline on the fixed
  synthetic split. This is reported without embellishment and blocks any claim
  of production readiness.
- Model artifacts are generated locally and ignored by Git. Reviewable metrics,
  feature definitions, importance, and configuration are committed instead.
- Scores cannot authorize or execute work, set policy thresholds, override
  permissions, or replace a human approval decision.

## Day 9 completed work

- Selected operational KPI anomaly scoring because it complements the existing
  task-priority LightGBM model with department-level target and historical
  deviation evidence.
- Added `src/models/jax_model.py` with strict input validation, numeric feature
  preparation, a compact JAX array/scoring kernel, reproducible output, a
  robust-z statistical baseline, binary evaluation metrics, and validation-only
  threshold selection.
- Added `scripts/run_jax_experiment.py` and the committed evaluation report in
  `reports/jax_kpi_anomaly_evaluation.json`. The chronological split uses the
  first two dates for reference history, the third for validation, and the
  fourth as an untouched test date. The selected JAX threshold is `0.17`.
- Registered `operational_kpi_anomaly_scoring` in the fixed LangGraph tool
  registry and deterministic model/role allowlists. The tool reapplies
  department, access-level, and optional owner scope and returns advisory
  evidence only.
- Added model, threshold, invalid-input, reproducibility, scope, and agent
  integration tests, plus the scoring contract in `docs/jax_kpi_anomaly.md`.

## Day 9 decisions

- This is a transparent fixed numerical experiment, not unnecessary deep
  learning and not a production predictor. No fitted artifact or model-driven
  authorization is introduced.
- The synthetic evaluation reference label is a direction-aware KPI shortfall
  of at least 10% from target. It is explicitly a proxy label, not an incident
  adjudication; the small synthetic results do not establish production
  performance.
- Both JAX and statistical-baseline thresholds are selected only on validation
  by deterministic F1/precision/tie-break rules. Test results are reporting
  only and cannot change the configured threshold.

## Day 10 completed work

- Added a deterministic low/medium/high risk classifier in `src/agent/risk.py`.
  Risk is derived from the fixed tool policy; model output may raise risk but
  cannot lower it. Unknown and prohibited operations fail closed.
- Added `src/agent/review.py` to validate every proposed tool name and Pydantic
  argument schema, role/data scope, duplicate calls, and approval requirements
  before execution.
- Added `src/agent/approvals.py` with a SQLite approval queue backed by the Day 2
  `approvals` table. It records request/reviewer identity, timestamps, review
  rationale, expiry, rejection, cancellation, idempotency, and an atomic
  single-use execution claim.
- Integrated LangGraph `interrupt`/`Command(resume=...)` behavior with a local
  SQLite checkpoint saver keyed by `run_id`. Resume values are untrusted; only
  an approved database record can resume execution.
- Added approval lifecycle tests for low-risk execution, high-risk interruption,
  unauthorized review, approval, rejection, cancellation, expiry, duplicate
  execution, missing approval, resume, and prompt-injection attempts.

## Day 10 decisions

- Consequential follow-up drafts require an eligible manager approval and remain
  non-sending previews. No message-send, production-write, payment, permission,
  or unrestricted-SQL tool exists in the executable registry.
- Approval requests are single-use and payload-idempotent. A failed, expired,
  cancelled, rejected, or duplicate execution does not silently retry or treat a
  missing decision as approval.
- Local SQLite is the default persistence boundary for approvals and graph
  checkpoints. External service/API/UI integration remains a later scope item.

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
| 8 | LightGBM task-priority scoring | Reproducible model, evaluation report, feature importance, and advisory tool |
| 9 | JAX KPI anomaly scoring | Reproducible JAX experiment, validation-selected threshold, baseline comparison, and advisory tool |
| 10 | Safety hardening | Prompt-injection defenses, leakage controls, tool validation, fail-closed behavior |
| 11 | Auditability | Correlation IDs, structured audit events, trace/replay metadata |
| 12 | FastAPI service | Authenticated endpoints, request lifecycle, health/readiness, error model |
| 13 | Streamlit interface | Role-aware UI, previews, approval actions, stop controls |
| 14 | Evaluation and operations | KPI dashboard, MLflow tracking, Docker workflow, security checks |
| 15 | Final validation | End-to-end tests, documentation, demo script, risk register, release review |

## Pending tasks after Day 10

- Integrate prepared datasets with authenticated service-layer identity, RBAC,
  purpose, policy, and row/column scope enforcement at the service boundary.
- Connect the controller to authenticated service-layer identity/RBAC and expose
  the approval queue through the future API/UI boundary.
- Add MLflow tracking, FastAPI endpoints, Streamlit screens, Docker assets, and tests.
- Validate all KPI definitions on a fixed, versioned evaluation dataset.
