"""Allowlisted, read-only SQL analytics tool adapter."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Iterable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from corporate_ops.data_access import QuerySafetyError, SafeQueryRepository


APPROVED_QUERY_NAMES = frozenset(
    {
        "department_task_counts",
        "pending_tasks",
        "overdue_tasks",
        "department_kpi_comparisons",
        "task_completion_rates",
        "average_turnaround_time",
        "operational_risk_summary",
        "operational_trends",
    }
)


class SQLQueryInput(BaseModel):
    """Validated parameters for one named analytics query."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query_name: str = Field(min_length=1, max_length=80)
    team_scope: str | None = Field(default=None, max_length=100)
    department_scope: str | None = Field(default=None, max_length=100)
    metric_date: str | None = Field(default=None, max_length=20)
    as_of_date: str | None = Field(default=None, max_length=20)
    start_date: str | None = Field(default=None, max_length=20)
    end_date: str | None = Field(default=None, max_length=20)
    max_rows: int = Field(default=100, ge=1, le=100)

    @field_validator("query_name")
    @classmethod
    def safe_query_name(cls, value: str) -> str:
        if not value.replace("_", "").isalnum():
            raise ValueError("query_name must be an allowlisted name")
        return value

    @field_validator("metric_date", "as_of_date", "start_date", "end_date")
    @classmethod
    def iso_date_only(cls, value: str | None) -> str | None:
        if value is not None:
            date.fromisoformat(value)
        return value

    @model_validator(mode="after")
    def scopes_must_agree(self) -> "SQLQueryInput":
        if self.team_scope and self.department_scope and self.team_scope != self.department_scope:
            raise ValueError("team_scope and department_scope must identify the same department")
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("start_date must not be after end_date")
        return self

    @property
    def requested_department(self) -> str | None:
        return self.department_scope or self.team_scope


@dataclass(frozen=True)
class SQLAnalyticsResult:
    rows: tuple[dict[str, Any], ...]
    query_name: str
    truncated: bool = False


@dataclass(frozen=True)
class SQLAnalyticsContext:
    allowed_teams: tuple[str, ...]
    allowed_access_levels: tuple[str, ...]
    max_sql_rows: int = 100


class SQLAnalyticsTool:
    """Execute only approved, parameterized, scope-filtered query templates."""

    def __init__(
        self,
        repository: SafeQueryRepository,
        *,
        timeout_seconds: float = 5.0,
        max_rows: int = 100,
        approved_query_names: Iterable[str] = APPROVED_QUERY_NAMES,
    ) -> None:
        if timeout_seconds <= 0 or max_rows < 1:
            raise ValueError("timeout_seconds and max_rows must be positive")
        self.repository = repository
        self.timeout_seconds = timeout_seconds
        self.max_rows = max_rows
        self.approved_query_names = frozenset(approved_query_names)

    def execute(self, arguments: SQLQueryInput, context: SQLAnalyticsContext) -> SQLAnalyticsResult:
        if arguments.query_name not in self.approved_query_names:
            raise QuerySafetyError(f"Unknown approved analytics query: {arguments.query_name}")
        departments = tuple(str(item).strip() for item in context.allowed_teams if str(item).strip())
        if not departments:
            raise PermissionError("missing_data_scope")
        requested = arguments.requested_department
        if requested and requested not in departments:
            raise PermissionError("data_scope_denied")
        if not requested and len(departments) != 1:
            raise PermissionError("explicit_scope_required")
        scope = requested or departments[0]

        levels = frozenset(str(item).strip() for item in context.allowed_access_levels if str(item).strip())
        if not levels or not levels.issubset({"public", "internal", "confidential", "restricted"}):
            raise PermissionError("invalid_access_scope")
        if context.max_sql_rows < 1:
            raise PermissionError("invalid_row_limit")
        row_limit = min(arguments.max_rows, self.max_rows, int(context.max_sql_rows))
        params: dict[str, Any] = {
            "team_scope": scope,
            "department_scope": scope,
            "metric_date": arguments.metric_date,
            "as_of_date": arguments.as_of_date,
            "start_date": arguments.start_date,
            "end_date": arguments.end_date,
            # The fixed SQL templates use four named placeholders so access
            # restrictions remain in the query, including for aggregates.
            "access_level_1": "public" if "public" in levels else "__denied__",
            "access_level_2": "internal" if "internal" in levels else "__denied__",
            "access_level_3": "confidential" if "confidential" in levels else "__denied__",
            "access_level_4": "restricted" if "restricted" in levels else "__denied__",
        }
        rows = self.repository.run(
            arguments.query_name,
            params,
            timeout_seconds=self.timeout_seconds,
            max_rows=row_limit + 1,
        )
        truncated = len(rows) > row_limit
        return SQLAnalyticsResult(rows=tuple(rows[:row_limit]), query_name=arguments.query_name, truncated=truncated)
