# Corporate Operations Agent Architecture

## Day 10 agent core

The agent is a single bounded LangGraph execution graph. LangChain supplies the
Ollama-backed intent, plan, and response components; model output remains
advisory. Authentication, role authorization, data scope, allowlisted tools,
approval state, cancellation, risk classification, and final citation assembly
are deterministic application controls. The Day 10 controller persists approval
records in SQLite and uses a LangGraph checkpointer keyed by `run_id` for
interrupt/resume behavior.

```mermaid
flowchart TD
    START([Request + authenticated scope]) --> I[interpret_goal\nLangChain/Ollama]
    I --> P[check_permissions\nserver-side RBAC]
    P -- denied or ambiguous --> R[generate_response\nfail closed]
    P -- allowed --> C[create_plan\nLangChain/Ollama]
    C --> V[validate_plan\nallowlist + role + scope]
    V -- invalid --> X[reflect_and_recover\nbounded re-plan]
    X -- retries remain --> C
    X -- exhausted --> R
    V -- valid --> A{approval_gate}
    A -- pending --> H[interrupt + persisted approval request]
    H -- approved + single-use claim --> S
    H -- rejected/expired/cancelled --> R
    A -- not required/approved --> S[select_tool\nfixed registry]
    S -- calls remain --> E[execute_tool\nvalidated args + timeout]
    E --> O[observe_result\nredacted structured result]
    O -- failure --> X2[reflect_and_recover\nbounded retry]
    X2 -- retry remains --> S
    X2 -- exhausted --> R
    O -- success + calls remain --> S
    O -- all calls complete --> Q[verify_result\ncompletion + evidence checks]
    Q -- failed --> X2
    Q -- passed --> R
    R --> END([Cited final response + audit events])
```

## Risk and approval boundaries

`src/agent/risk.py` classifies each registered operation into low, medium, or
high risk. `src/agent/review.py` validates every tool name and argument schema,
checks role and data scope, rejects prohibited operations, and raises risk to the
policy-owned level when model output proposes a lower level. The model never
creates a permission, approval, or tool registration.

`SQLiteApprovalStore` uses the existing `approvals` table for queueing,
reviewer identity, review timestamps, review rationale, expiry, cancellation,
idempotency, and one-time execution claims. `CorporateOperationsAgent.resume`
uses `Command(resume=...)`, but the resume value is never interpreted as an
approval. A decision must already be present in the approval row.

## State boundaries

- `AgentState` is one workflow execution and includes the current short-term
  conversation context. It is not persistent memory.
- The authenticated caller supplies `user_id`, `user_role`, allowed teams, and
  allowed access levels. The model cannot add or widen these values.
- `tool_results`, `retrieved_context`, and `citations` are collected only from
  fixed registry handlers. Final citations are rebuilt from those results.
- `audit_events` are redacted event metadata for a caller-owned append-only
  audit sink. Approval transitions include correlation, approval, and reviewer
  identifiers without copying sensitive action payloads into the event.

## Tool controls

`ToolRegistry` is fixed in application code and registers permission-aware
knowledge retrieval, scoped task search, named read-only KPI queries, JAX KPI
anomaly scoring, priority scoring, escalation-risk scoring, report preparation,
and follow-up draft preparation. Every definition has an input schema,
permission scope, approval flag, timeout, and handler. Knowledge retrieval,
SQL analytics, and anomaly scoring are documented in [TOOLS.md](TOOLS.md).
There is no model-controlled registration or arbitrary SQL execution. Draft
handlers return previews with `send: false`; they do not send messages or write
records.

Knowledge results are filtered for department scope, access level, approved
ownership, and freshness before content is exposed. Each document result keeps
its ID, title, owner, department, access level, updated timestamp, and source
reference. SQL calls use only named templates, parameterized scope values,
access-level predicates, read-only validation, timeouts, and row caps.

The graph carries document titles through `SourceCitation` and deterministically
rebuilds final citations from tool results. When a tool returns no evidence,
the response is explicitly marked ungrounded rather than inferred from the
model.

## Recovery and termination

Invalid plans may be regenerated only within `max_recovery_attempts`. A failed
tool is retried against the same request index within that bound. Tool calls,
workflow iterations, timeouts, cancellation checks, and LangGraph recursion are
bounded. Any limit, policy failure, malformed arguments, timeout, cancellation,
or unavailable approval path fails closed and produces a labeled final state.
