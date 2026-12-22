"""Allowlisted, read-only analytical data access.

This module intentionally has no public method that accepts arbitrary SQL.
Named templates are loaded from ``sql/safe_queries.sql`` and validated before
execution. Authentication, RBAC, and business-scope authorization remain
server-side responsibilities of the future service layer; this repository
requires the caller to pass the already-authorized scope parameters.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


class QuerySafetyError(ValueError):
    """Raised when a query is unknown or fails the read-only contract."""


class QueryTimeoutError(TimeoutError):
    """Raised when a provider aborts a read query at its timeout boundary."""


@dataclass(frozen=True)
class QueryTemplate:
    name: str
    dialect: str
    sql: str


def _load_templates(path: Path) -> dict[str, dict[str, QueryTemplate]]:
    templates: dict[str, dict[str, QueryTemplate]] = {}
    current_name: str | None = None
    current_dialect: str | None = None
    body: list[str] = []

    def flush() -> None:
        nonlocal current_name, current_dialect, body
        if current_name is None:
            return
        if current_dialect is None:
            raise QuerySafetyError(f"Query {current_name!r} has no dialect")
        sql = "\n".join(body).strip()
        _validate_read_only_sql(current_name, sql)
        templates.setdefault(current_name, {})[current_dialect] = QueryTemplate(
            current_name, current_dialect, sql
        )
        current_name = None
        current_dialect = None
        body = []

    for line in path.read_text(encoding="utf-8").splitlines():
        name_match = re.match(r"^--\s*name:\s*(\S+)\s*$", line)
        dialect_match = re.match(r"^--\s*dialect:\s*(\S+)\s*$", line)
        if name_match:
            flush()
            current_name = name_match.group(1)
            continue
        if dialect_match and current_name is not None:
            current_dialect = dialect_match.group(1)
            continue
        if current_name is not None:
            if not line.startswith("--") or line.startswith("-- sql:"):
                body.append(line)
    flush()
    if not templates:
        raise QuerySafetyError(f"No query templates found in {path}")
    return templates


def _validate_read_only_sql(name: str, sql: str) -> None:
    without_comments = re.sub(r"--[^\n]*", "", sql).strip()
    if not re.match(r"^(SELECT|WITH)\b", without_comments, flags=re.IGNORECASE):
        raise QuerySafetyError(f"Query {name!r} is not read-only")
    if re.search(
        r"\b(INSERT|UPDATE|DELETE|REPLACE|UPSERT|MERGE|DROP|ALTER|CREATE|TRUNCATE|ATTACH|DETACH|VACUUM|PRAGMA)\b",
        without_comments,
        flags=re.IGNORECASE,
    ):
        raise QuerySafetyError(f"Query {name!r} contains a non-read-only SQL keyword")
    statements = [part.strip() for part in without_comments.split(";") if part.strip()]
    if len(statements) != 1:
        raise QuerySafetyError(f"Query {name!r} must contain exactly one statement")


class SafeQueryRepository:
    """Execute only named, parameterized read-only query templates."""

    def __init__(self, connection: Any, backend: str, query_path: Path | None = None):
        if backend not in {"sqlite", "postgres"}:
            raise QuerySafetyError("backend must be 'sqlite' or 'postgres'")
        self._connection = connection
        self._backend = backend
        default_path = Path(__file__).resolve().parents[2] / "sql" / "safe_queries.sql"
        self._templates = _load_templates(query_path or default_path)

    @property
    def query_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._templates))

    def run(
        self,
        query_name: str,
        params: Mapping[str, Any],
        *,
        timeout_seconds: float | None = None,
        max_rows: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run one approved query with named parameters and return row mappings."""

        if timeout_seconds is not None and timeout_seconds <= 0:
            raise QuerySafetyError("timeout_seconds must be positive")
        if max_rows is not None and max_rows < 1:
            raise QuerySafetyError("max_rows must be positive")

        variants = self._templates.get(query_name)
        if variants is None:
            raise QuerySafetyError(f"Unknown safe query: {query_name}")
        template = variants.get(self._backend) or variants.get("common")
        if template is None:
            raise QuerySafetyError(
                f"Query {query_name!r} has no variant for {self._backend}"
            )
        _validate_read_only_sql(query_name, template.sql)
        sql, bound_params = self._bind(template.sql, params)

        cursor = self._connection.cursor()
        started = time.monotonic()
        progress_handler_set = False
        if self._backend == "sqlite" and timeout_seconds is not None:
            # SQLite's progress handler aborts long-running read queries in the
            # same thread that owns the connection. The outer tool executor
            # remains the timeout boundary for other database providers.
            setter = getattr(self._connection, "set_progress_handler", None)
            if setter is not None:
                setter(
                    lambda: 1 if time.monotonic() - started > timeout_seconds else 0,
                    1000,
                )
                progress_handler_set = True
        try:
            cursor.execute(sql, bound_params)
            if cursor.description is None:
                raise QuerySafetyError(f"Query {query_name!r} did not return rows")
            columns = [description[0] for description in cursor.description]
            rows = cursor.fetchmany(max_rows) if max_rows is not None else cursor.fetchall()
            return [dict(zip(columns, row)) for row in rows]
        except sqlite3.OperationalError as exc:
            if "interrupted" in str(exc).casefold():
                raise QueryTimeoutError("read query exceeded timeout") from exc
            raise
        finally:
            cursor.close()
            if progress_handler_set:
                self._connection.set_progress_handler(None, 0)

    def _bind(
        self, sql: str, params: Mapping[str, Any]
    ) -> tuple[str, Mapping[str, Any]]:
        bound = dict(params)
        # Access placeholders are present in every template that reads a
        # scoped source. Supplying all four defaults preserves the lower-level
        # repository's backwards-compatible direct-query API; the SQL tool
        # always replaces them with the caller's authorized levels.
        bound.setdefault("access_level_1", "public")
        bound.setdefault("access_level_2", "internal")
        bound.setdefault("access_level_3", "confidential")
        bound.setdefault("access_level_4", "restricted")
        bound.setdefault("metric_date", None)
        bound.setdefault("as_of_date", None)
        bound.setdefault("start_date", None)
        bound.setdefault("end_date", None)
        if self._backend == "sqlite":
            if not isinstance(self._connection, sqlite3.Connection):
                raise QuerySafetyError("SQLite queries require a SQLite connection")
            return sql, bound
        # psycopg uses %(name)s placeholders. The template set is controlled by
        # this repository, so conversion is not applied to user-provided SQL.
        return re.sub(r":([A-Za-z_][A-Za-z0-9_]*)", r"%(\1)s", sql), bound
