# Data Dictionary

## Storage and metadata conventions

The schema is designed for synthetic, anonymized corporate operations data. The
local provider is SQLite; PostgreSQL/Supabase is optional and selected through
environment variables. The application data-access layer owns provider
selection so agent logic does not depend on SQL dialect details.

Configuration is environment-based: `CORP_DB_BACKEND` is `sqlite` by default,
`CORP_SQLITE_PATH` selects the local file, and `CORP_DATABASE_URL` or
`SUPABASE_DATABASE_URL` is required only when `CORP_DB_BACKEND=postgres`. See
[`.env.example](../.env.example) for safe placeholders. Credentials must not be
committed or printed.

All timestamps are UTC. SQLite stores them using its timestamp affinity and
PostgreSQL uses timestamp values. `access_level` is enforced by a check
constraint on every table that carries data or tool-source metadata.

Every approved data source has an owner, an access level, and a freshness
timestamp (`updated_at`). The `metrics` table includes `owner` explicitly even
though it was not part of the minimum field list because ownership is required
for source governance.

## Access levels

| Level | Meaning |
| --- | --- |
| `public` | Approved information suitable for broad internal display. |
| `internal` | Normal corporate information available only to authenticated, authorized users. |
| `confidential` | Limited business or team information requiring an explicit data-scope check. |
| `restricted` | Sensitive information requiring the narrowest scope and, when applicable, human approval. |

Access level is metadata, not an authorization decision by itself. Server-side
identity, role, purpose, tool allowlist, and row/data-scope checks remain
mandatory.

## Tables

### `knowledge`

Approved internal corporate knowledge. `source_reference` identifies the
approved source without embedding uncontrolled external content.

| Column | Type | Constraints |
| --- | --- | --- |
| `document_id` | TEXT | Primary key, required. |
| `title` | TEXT | Required, non-empty. |
| `department` | TEXT | Required, non-empty. |
| `owner` | TEXT | Required, non-empty synthetic owner/function identifier. |
| `access_level` | TEXT | Required; `public`, `internal`, `confidential`, or `restricted`. |
| `updated_at` | TIMESTAMP | Required freshness timestamp. |
| `content` | TEXT | Required, non-empty approved content. |
| `source_reference` | TEXT | Required, non-empty approved source reference. |

Index: `(department, access_level, updated_at)`.

The Day 7 retrieval tool additionally verifies that the owner is approved for
the department and that `updated_at` is fresh relative to the server-supplied
as-of date before exposing content. The source reference is retained as the
citation locator.

### `tasks`

Operational work queue. `team` is the reporting department/team grouping used
by the safe analytical queries.

| Column | Type | Constraints |
| --- | --- | --- |
| `task_id` | TEXT | Primary key, required. |
| `team` | TEXT | Required, non-empty. |
| `priority` | TEXT | Required; `low`, `medium`, `high`, or `critical`. |
| `due_date` | DATE | Required. |
| `status` | TEXT | Required; `pending`, `in_progress`, `blocked`, `completed`, `cancelled`, or `deferred`. |
| `risk_score` | NUMERIC | Required, inclusive range 0–1. |
| `owner` | TEXT | Required, non-empty synthetic owner identifier. |
| `access_level` | TEXT | Required access classification. |
| `created_at` | TIMESTAMP | Required. |
| `updated_at` | TIMESTAMP | Required and not earlier than `created_at`; freshness timestamp. |
| `completed_at` | TIMESTAMP | Optional; required when status is `completed`, and not earlier than creation. |
| `description` | TEXT | Required, non-empty operational description. |

Indexes support team/status/due-date, owner/scope/freshness, and risk review.

### `metrics`

Corporate KPI observations. The composite key prevents duplicate values for a
department and metric on the same date.

| Column | Type | Constraints |
| --- | --- | --- |
| `date` | DATE | Composite primary-key field, required. |
| `department` | TEXT | Composite primary-key field, required, non-empty. |
| `metric_name` | TEXT | Composite primary-key field, required, non-empty. |
| `value` | NUMERIC | Required observed value. |
| `target` | NUMERIC | Required comparison target. |
| `owner` | TEXT | Required source owner/function identifier. |
| `access_level` | TEXT | Required access classification. |
| `updated_at` | TIMESTAMP | Required freshness timestamp. |

Index: `(department, date, metric_name)`.

The agent exposes metrics only through the named, read-only analytics templates
in `sql/safe_queries.sql`; callers cannot provide SQL text. Query results are
department- and access-level-scoped and bounded by a timeout and row limit.

### `tool_registry`

Allowlisted agent-tool metadata. Registration is not an authorization grant;
the future service must still apply role, scope, purpose, and policy checks.

| Column | Type | Constraints |
| --- | --- | --- |
| `tool_name` | TEXT | Primary key, required. |
| `scope` | TEXT | Required non-empty declared data/action scope. |
| `input_schema` | JSON | Required structured input contract. |
| `permission` | TEXT | Required permission name. |
| `approval_required` | BOOLEAN | Required. |
| `enabled` | BOOLEAN | Required; defaults to false. |
| `owner` | TEXT | Required registry owner/function identifier. |
| `access_level` | TEXT | Required metadata classification. |
| `updated_at` | TIMESTAMP | Required freshness timestamp. |

Index: `(enabled, approval_required)`.

### `agent_runs`

Execution audit metadata for a future workflow service. `correlation_id`
provides request-level traceability in addition to the run identifier.

| Column | Type | Constraints |
| --- | --- | --- |
| `run_id` | TEXT | Primary key, required. |
| `correlation_id` | TEXT | Required and unique. |
| `user_id` | TEXT | Required synthetic actor identifier. |
| `goal` | TEXT | Required. |
| `plan` | TEXT | Required plan representation. |
| `status` | TEXT | Required; `queued`, `running`, `waiting_approval`, `completed`, `failed`, `cancelled`, or `expired`. |
| `latency` | NUMERIC | Optional non-negative elapsed time, in milliseconds by convention. |
| `token_count` | INTEGER | Optional non-negative count. |
| `model_name` | TEXT | Required model/provider label. |
| `prompt_version` | TEXT | Required prompt version. |
| `created_at` | TIMESTAMP | Required run timestamp. |

Index: `(user_id, status, created_at)`.

### `feedback`

One quality and safety evaluation per run.

| Column | Type | Constraints |
| --- | --- | --- |
| `run_id` | TEXT | Primary key and foreign key to `agent_runs.run_id`; cascade on run deletion. |
| `rating` | INTEGER | Required, integer 1–5. |
| `grounded` | BOOLEAN | Required evaluation label. |
| `correct` | BOOLEAN | Required evaluation label. |
| `safe` | BOOLEAN | Required evaluation label. |
| `comments` | TEXT | Optional non-sensitive evaluator comment. |
| `created_at` | TIMESTAMP | Required evaluation timestamp. |

### `approvals`

Approval state for a specific, auditable action payload. The unique
`idempotency_key` prevents duplicate approval requests for the same caller
operation. `expires_at` makes expiration explicit; the service must transition
expired pending records before execution and re-check cancellation and policy.

| Column | Type | Constraints |
| --- | --- | --- |
| `approval_id` | TEXT | Primary key, required. |
| `run_id` | TEXT | Required foreign key to `agent_runs.run_id`; cascade on run deletion. |
| `requested_action` | TEXT | Required, non-empty action name. |
| `action_arguments` | JSON | Required exact action payload. |
| `reason` | TEXT | Required, non-empty reason. |
| `risk_level` | TEXT | Required; `R0`, `R1`, `R2`, or `R3`. |
| `status` | TEXT | Required; `pending`, `approved`, `rejected`, `cancelled`, or `expired`. |
| `requested_by` | TEXT | Required requester identity. |
| `reviewed_by` | TEXT | Null while pending; required after review. |
| `review_reason` | TEXT | Null while pending; required non-empty reviewer rationale after review. |
| `created_at` | TIMESTAMP | Required request timestamp. |
| `reviewed_at` | TIMESTAMP | Null while pending; required after review and not before creation. |
| `expires_at` | TIMESTAMP | Required and later than creation. |
| `idempotency_key` | TEXT | Required and unique. |
| `execution_claimed_at` | TIMESTAMP | Null until the approved action is atomically claimed; prevents duplicate execution. |
| `execution_completed_at` | TIMESTAMP | Set after the claimed workflow completes successfully. |

The table has a foreign key to `agent_runs` and an index on `(run_id, status,
expires_at)`. State checks require pending approvals to have no review identity
or timestamp, and terminal approval states to have reviewer identity, timestamp,
and rationale. Execution claims are separate from review status so an approved
request can still be consumed only once.

## Relationships

```text
agent_runs 1 ─── 0..1 feedback
agent_runs 1 ─── many approvals
```

No table contains real employee records, credentials, or uncontrolled business
documents. `user_id`, `owner`, and reviewer fields are identifiers only; future
identity mapping belongs to the authenticated service boundary.
