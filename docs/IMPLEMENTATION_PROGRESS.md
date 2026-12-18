# Implementation Progress

## Day 2 — Data and SQL design

Status: complete for the requested database-design scope.

Completed:

- Added a portable SQL schema for knowledge, tasks, metrics, tool registry,
  agent runs, feedback, and approval state.
- Added access-level checks, ownership/freshness metadata, primary keys,
  foreign keys, lifecycle checks, and supporting indexes.
- Added named, parameterized, read-only analytical query templates for task
  counts, pending and overdue work, completion rates, KPI comparisons,
  turnaround time, and operational risk summaries.
- Added a provider-neutral Python connection/configuration layer with SQLite as
  the default and optional environment-configured PostgreSQL/Supabase support.
- Added an initialization script and schema/query safety tests using synthetic
  rows only.
- Added the data dictionary and documented the query allowlist boundary.

Decisions:

- SQLite is the default local provider; no database file is committed.
- PostgreSQL credentials are read from `CORP_DATABASE_URL` or
  `SUPABASE_DATABASE_URL` only.
- `tasks.completed_at` and `approvals.expires_at` are included because the
  requested turnaround and approval-expiry behavior cannot be represented
  safely without them.
- `metrics.owner` is included because every data source must declare an owner.
- Query callers must supply already-authorized team/department scope values;
  authentication and RBAC remain outside this Day 2 data layer.

Validation:

- `python -m unittest discover -s tests -v`
- `python scripts/init_db.py --sqlite-path /tmp/corporate_ops_day2.sqlite3`

Pending for later days:

- Server-side authentication, RBAC, identity mapping, and full row/column
  scope enforcement.
- LangGraph workflows, model adapters, tool execution, approval UI/API,
  cancellation handling, and audit-event orchestration.
- PostgreSQL integration testing against a local or CI PostgreSQL service.
