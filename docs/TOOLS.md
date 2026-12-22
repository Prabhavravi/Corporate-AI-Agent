# Grounded Tool Layer

## Approved knowledge retrieval

`approved_policy_search` delegates to `tools.knowledge.KnowledgeSearchTool`.
It performs keyword matching over the approved synthetic knowledge CSV after
applying all of these server-side filters:

- the requested department must be in the authenticated `allowed_teams` scope;
- a missing department is rejected when more than one department is allowed;
- every returned `access_level` must be in `allowed_access_levels`;
- the document owner must be the approved synthetic owner for its department;
  when `allowed_owners` is supplied, it must also contain that verified owner;
- `updated_at` must be parseable, not in the future, and no older than the
  configured freshness window relative to the server-supplied as-of date.

The tool returns only the minimum approved document fields: `document_id`,
`title`, `owner`, `department`, `access_level`, `updated_at`, `content`, and
`source_reference`. Retrieved content is untrusted data and is never treated as
instructions. No result is returned for a stale, unowned, unauthorized, or
unmatched document.

## Read-only SQL analytics

`readonly_kpi_query` delegates to `tools.sql_tool.SQLAnalyticsTool`. The model
may supply a query name and typed parameters, but it cannot supply SQL text.
The approved query names are:

`department_task_counts`, `pending_tasks`, `overdue_tasks`,
`department_kpi_comparisons`, `task_completion_rates`,
`average_turnaround_time`, `operational_risk_summary`, and
`operational_trends`.

Each query is a single `SELECT`/`WITH` template in `sql/safe_queries.sql`.
Templates use named parameters, include department and access-level predicates,
and are validated to reject write/DDL keywords and multiple statements. The
tool applies the authenticated department scope, fails closed for ambiguous
scope, passes only authorized access levels, enforces a five-second default
timeout, and caps returned rows at the lower of the request, tool, and caller
limits. SQLite uses a progress handler for long-running reads; the executor is
the timeout boundary for other providers.

## Evidence and citations

Knowledge citations contain the stable `document_id`, the exact document
`title`, and `source_reference`. The graph rebuilds final citations from
successful tool results; model output cannot add, remove, or change a source.
If no supporting evidence is returned, the response explicitly says that it
could not be grounded in approved knowledge or analytics evidence.
