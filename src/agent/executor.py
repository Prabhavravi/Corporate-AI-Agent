"""Centralized allowlisted tool registry and bounded executor."""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from corporate_ops.data_access import SafeQueryRepository
from llm.schemas import ToolCallRequest


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PolicyLookupInput(ToolInput):
    query: str = Field(min_length=1, max_length=300)
    team_scope: str | None = Field(default=None, max_length=100)
    max_results: int = Field(default=5, ge=1, le=20)


class TaskSearchInput(ToolInput):
    team_scope: str | None = Field(default=None, max_length=100)
    status: str | None = Field(default=None, max_length=40)
    priority: str | None = Field(default=None, max_length=20)
    max_results: int = Field(default=20, ge=1, le=100)


class KPIQueryInput(ToolInput):
    query_name: str = Field(min_length=1, max_length=80)
    team_scope: str | None = Field(default=None, max_length=100)
    department_scope: str | None = Field(default=None, max_length=100)
    metric_date: str | None = Field(default=None, max_length=20)
    as_of_date: str | None = Field(default=None, max_length=20)

    @field_validator("query_name")
    @classmethod
    def safe_query_name(cls, value: str) -> str:
        if not value.replace("_", "").isalnum():
            raise ValueError("query_name must be an allowlisted name")
        return value


class PriorityScoringInput(ToolInput):
    team_scope: str | None = Field(default=None, max_length=100)
    task_ids: list[str] = Field(default_factory=list, max_length=50)


class DraftGenerationInput(ToolInput):
    subject: str = Field(min_length=1, max_length=300)
    body_points: list[str] = Field(min_length=1, max_length=20)
    team_scope: str | None = Field(default=None, max_length=100)


@dataclass(frozen=True)
class ToolExecutionContext:
    run_id: str
    user_id: str
    user_role: str
    allowed_teams: tuple[str, ...]
    allowed_access_levels: tuple[str, ...]
    cancellation_requested: bool = False


@dataclass(frozen=True)
class ToolOutput:
    data: Any = None
    citations: tuple[dict[str, str], ...] = ()
    performed_action: str | None = None


@dataclass(frozen=True)
class ToolExecutionResult:
    tool_name: str
    success: bool
    data: Any = None
    citations: tuple[dict[str, str], ...] = ()
    error_code: str | None = None
    error_message: str | None = None
    performed_action: str | None = None

    def as_state(self, *, request_index: int, attempt: int) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "success": self.success,
            "data": self.data,
            "citations": list(self.citations),
            "error_code": self.error_code,
            "error_message": self.error_message,
            "performed_action": self.performed_action,
            "request_index": request_index,
            "attempt": attempt,
        }


class ToolHandler(Protocol):
    def __call__(self, arguments: ToolInput, context: ToolExecutionContext) -> ToolOutput: ...


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: type[ToolInput]
    permission_scope: str
    approval_required: bool
    timeout_seconds: float
    handler: ToolHandler


class ToolRegistry:
    """Reject duplicate or malformed registrations and expose no dynamic tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, definition: ToolDefinition) -> None:
        if definition.name in self._tools:
            raise ValueError(f"tool already registered: {definition.name}")
        if not definition.name or definition.timeout_seconds <= 0:
            raise ValueError("tool name and positive timeout are required")
        self._tools[definition.name] = definition

    def get(self, name: str) -> ToolDefinition:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"tool is not allowlisted: {name}") from exc

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))


class ToolExecutor:
    def __init__(self, registry: ToolRegistry, *, timeout_seconds: float | None = None) -> None:
        self.registry = registry
        self.timeout_seconds = timeout_seconds

    def execute(
        self,
        request: ToolCallRequest,
        context: ToolExecutionContext,
        *,
        request_index: int,
        attempt: int,
    ) -> ToolExecutionResult:
        if context.cancellation_requested:
            return ToolExecutionResult(request.tool_name, False, error_code="cancelled")
        try:
            definition = self.registry.get(request.tool_name)
        except KeyError:
            return ToolExecutionResult(request.tool_name, False, error_code="tool_not_allowlisted")
        try:
            arguments = definition.input_schema.model_validate(request.arguments)
        except ValidationError:
            return ToolExecutionResult(request.tool_name, False, error_code="invalid_arguments")

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = pool.submit(definition.handler, arguments, context)
        timeout = self.timeout_seconds or definition.timeout_seconds
        try:
            output = future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            return ToolExecutionResult(request.tool_name, False, error_code="timeout")
        except PermissionError as exc:
            future.cancel()
            error_code = str(exc) or "data_scope_denied"
            return ToolExecutionResult(request.tool_name, False, error_code=error_code)
        except Exception:
            return ToolExecutionResult(request.tool_name, False, error_code="tool_error")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        if not isinstance(output, ToolOutput):
            return ToolExecutionResult(request.tool_name, False, error_code="invalid_tool_result")
        return ToolExecutionResult(
            request.tool_name,
            True,
            output.data,
            output.citations,
            performed_action=output.performed_action,
        )


_ROOT = Path(__file__).resolve().parents[2]
_SYNTHETIC = _ROOT / "data" / "synthetic"


def _scope(requested: str | None, context: ToolExecutionContext) -> str:
    if requested:
        if requested not in context.allowed_teams:
            raise PermissionError("data_scope_denied")
        return requested
    if len(context.allowed_teams) != 1:
        raise PermissionError("explicit_scope_required")
    return context.allowed_teams[0]


def _policy_lookup(arguments: PolicyLookupInput, context: ToolExecutionContext) -> ToolOutput:
    team = _scope(arguments.team_scope, context)
    frame = pd.read_csv(_SYNTHETIC / "knowledge_documents.csv")
    frame = frame.loc[
        (frame["department"] == team)
        & frame["access_level"].isin(context.allowed_access_levels)
    ]
    terms = [term.lower() for term in arguments.query.split() if term.strip()]
    if terms:
        searchable = (frame["title"] + " " + frame["content"]).str.lower()
        frame = frame.loc[searchable.map(lambda text: all(term in text for term in terms))]
    rows = frame.head(arguments.max_results)
    data = rows.to_dict(orient="records")
    citations = tuple({"source_id": row["document_id"], "locator": row["source_reference"]} for row in data)
    return ToolOutput(data=data, citations=citations, performed_action="policy lookup completed")


def _task_search(arguments: TaskSearchInput, context: ToolExecutionContext) -> ToolOutput:
    team = _scope(arguments.team_scope, context)
    frame = pd.read_csv(_SYNTHETIC / "operational_tasks.csv")
    frame = frame.loc[
        (frame["team"] == team)
        & frame["access_level"].isin(context.allowed_access_levels)
    ]
    if arguments.status:
        frame = frame.loc[frame["status"] == arguments.status]
    if arguments.priority:
        frame = frame.loc[frame["priority"] == arguments.priority]
    rows = frame.head(arguments.max_results)
    return ToolOutput(data=rows.to_dict(orient="records"), performed_action="scoped task search completed")


def _kpi_query(repository: SafeQueryRepository | None) -> ToolHandler:
    def handler(arguments: KPIQueryInput, context: ToolExecutionContext) -> ToolOutput:
        if repository is None:
            raise RuntimeError("kpi_repository_not_configured")
        team = arguments.team_scope or arguments.department_scope
        scope = _scope(team, context)
        params: dict[str, Any] = {
            "team_scope": scope,
            "department_scope": scope,
            "metric_date": arguments.metric_date,
            "as_of_date": arguments.as_of_date,
        }
        rows = repository.run(arguments.query_name, params)
        return ToolOutput(data=rows, performed_action="read-only KPI query completed")

    return handler


def _priority_scoring(arguments: PriorityScoringInput, context: ToolExecutionContext) -> ToolOutput:
    team = _scope(arguments.team_scope, context)
    frame = pd.read_csv(_SYNTHETIC / "operational_tasks.csv")
    frame = frame.loc[(frame["team"] == team) & frame["access_level"].isin(context.allowed_access_levels)]
    if arguments.task_ids:
        frame = frame.loc[frame["task_id"].isin(arguments.task_ids)]
    weights = {"critical": 1.0, "high": 0.75, "medium": 0.5, "low": 0.25}
    frame = frame.assign(priority_score=frame["priority"].map(weights).fillna(0.0) * 0.6 + frame["risk_score"] * 0.4)
    data = frame[["task_id", "team", "priority", "risk_score", "priority_score"]].to_dict(orient="records")
    return ToolOutput(data=data, performed_action="task priority scoring completed")


def _draft_generation(arguments: DraftGenerationInput, context: ToolExecutionContext) -> ToolOutput:
    _scope(arguments.team_scope, context)
    return ToolOutput(
        data={"subject": arguments.subject, "body_points": arguments.body_points, "send": False},
        performed_action="non-sending draft prepared",
    )


def build_default_registry(*, kpi_repository: SafeQueryRepository | None = None) -> ToolRegistry:
    """Build the fixed initial registry; no model-controlled registration exists."""

    registry = ToolRegistry()
    registry.register(
        ToolDefinition("approved_policy_search", "Search approved policy documents", PolicyLookupInput, "policy:read", False, 5.0, _policy_lookup)
    )
    registry.register(
        ToolDefinition("scoped_task_search", "Search scoped operational tasks", TaskSearchInput, "task:read", False, 5.0, _task_search)
    )
    registry.register(
        ToolDefinition("readonly_kpi_query", "Run one named read-only KPI query", KPIQueryInput, "kpi:read", False, 5.0, _kpi_query(kpi_repository))
    )
    registry.register(
        ToolDefinition("task_priority_scoring", "Compute an advisory task priority score", PriorityScoringInput, "task:compute", False, 5.0, _priority_scoring)
    )
    registry.register(
        ToolDefinition("escalation_risk_scoring", "Placeholder for approved escalation-risk scoring", PriorityScoringInput, "risk:compute", False, 5.0, _priority_scoring)
    )
    registry.register(
        ToolDefinition("operational_report_prepare", "Prepare a report preview without sending or writing", DraftGenerationInput, "report:draft", True, 5.0, _draft_generation)
    )
    registry.register(
        ToolDefinition("follow_up_draft_prepare", "Prepare a follow-up draft without sending", DraftGenerationInput, "followup:draft", True, 5.0, _draft_generation)
    )
    return registry
