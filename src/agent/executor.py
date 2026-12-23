"""Centralized allowlisted tool registry and bounded executor."""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from corporate_ops.data_access import QuerySafetyError, SafeQueryRepository
from llm.schemas import ToolCallRequest
from models.jax_model import DEFAULT_SCORE_THRESHOLD, score_kpi_anomalies
from models.lightgbm_model import DEFAULT_AS_OF, LightGBMTaskPriorityScorer
from tools.knowledge import KnowledgeSearchInput, KnowledgeSearchTool
from tools.sql_tool import SQLAnalyticsContext, SQLAnalyticsTool, SQLQueryInput


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# Public compatibility names retained from the Day 6 registry contract.
PolicyLookupInput = KnowledgeSearchInput


class TaskSearchInput(ToolInput):
    team_scope: str | None = Field(default=None, max_length=100)
    status: str | None = Field(default=None, max_length=40)
    priority: str | None = Field(default=None, max_length=20)
    max_results: int = Field(default=20, ge=1, le=100)


KPIQueryInput = SQLQueryInput


class PriorityScoringInput(ToolInput):
    team_scope: str | None = Field(default=None, max_length=100)
    task_ids: list[str] = Field(default_factory=list, max_length=50)


class KPIAnomalyScoringInput(ToolInput):
    team_scope: str | None = Field(default=None, max_length=100)
    metric_names: list[str] = Field(default_factory=list, max_length=6)
    max_results: int = Field(default=100, ge=1, le=100)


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
    allowed_owners: tuple[str, ...] = ()
    as_of_date: str | None = None
    max_document_age_days: int = 30
    max_sql_rows: int = 100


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

    def validate_request(self, request: ToolCallRequest) -> ToolInput:
        """Validate a proposed call without executing its handler."""

        definition = self.get(request.tool_name)
        return definition.input_schema.model_validate(request.arguments)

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
        except TimeoutError:
            future.cancel()
            return ToolExecutionResult(request.tool_name, False, error_code="timeout")
        except PermissionError as exc:
            future.cancel()
            error_code = str(exc) or "data_scope_denied"
            return ToolExecutionResult(request.tool_name, False, error_code=error_code)
        except QuerySafetyError:
            return ToolExecutionResult(request.tool_name, False, error_code="query_not_allowed")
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


def _policy_lookup(knowledge_tool: KnowledgeSearchTool) -> ToolHandler:
    def handler(arguments: PolicyLookupInput, context: ToolExecutionContext) -> ToolOutput:
        result = knowledge_tool.search(
            arguments,
            context,
        )
        return ToolOutput(
            data=list(result.records),
            citations=result.citations,
            performed_action="policy lookup completed",
        )

    return handler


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
        result = SQLAnalyticsTool(repository).execute(
            arguments,
            SQLAnalyticsContext(
                allowed_teams=context.allowed_teams,
                allowed_access_levels=context.allowed_access_levels,
                max_sql_rows=context.max_sql_rows,
            ),
        )
        return ToolOutput(data=list(result.rows), performed_action="read-only KPI query completed")

    return handler


def _priority_scoring(
    scorer: LightGBMTaskPriorityScorer,
) -> ToolHandler:
    def handler(arguments: PriorityScoringInput, context: ToolExecutionContext) -> ToolOutput:
        team = _scope(arguments.team_scope, context)
        frame = pd.read_csv(_SYNTHETIC / "operational_tasks.csv")
        frame = frame.loc[
            (frame["team"] == team)
            & frame["access_level"].isin(context.allowed_access_levels)
        ]
        if context.allowed_owners:
            frame = frame.loc[frame["owner"].isin(context.allowed_owners)]
        reference_frame = frame.copy()
        if arguments.task_ids:
            frame = frame.loc[frame["task_id"].isin(arguments.task_ids)]
        if frame.empty:
            raise ValueError("no_tasks_in_authorized_scope")
        as_of = context.as_of_date or DEFAULT_AS_OF.isoformat()
        scored = scorer.score(frame, as_of=as_of, reference_tasks=reference_frame)
        return ToolOutput(
            data={
                "target": "priority",
                "model_version": scorer.model_version,
                "advisory_only": True,
                "score_interpretation": (
                    "priority_score is the expected ordinal priority from 0 to 1; "
                    "it is a recommendation and does not authorize or execute action"
                ),
                "feature_importance": scorer.feature_importance(limit=10),
                "scores": scored.to_dict(orient="records"),
            },
            performed_action="LightGBM task priority scoring completed",
        )

    return handler


def _unimplemented_escalation_scoring(arguments: PriorityScoringInput, context: ToolExecutionContext) -> ToolOutput:
    """Fail closed until a separately trained escalation model is approved."""

    raise RuntimeError("escalation_risk_model_not_implemented")


def _kpi_anomaly_scoring(arguments: KPIAnomalyScoringInput, context: ToolExecutionContext) -> ToolOutput:
    """Score only the authenticated department's KPI observations."""

    department = _scope(arguments.team_scope, context)
    frame = pd.read_csv(_SYNTHETIC / "department_metrics.csv")
    frame = frame.loc[
        (frame["department"] == department)
        & frame["access_level"].isin(context.allowed_access_levels)
    ]
    if context.allowed_owners:
        frame = frame.loc[frame["owner"].isin(context.allowed_owners)]
    if arguments.metric_names:
        requested = {str(metric).strip() for metric in arguments.metric_names if str(metric).strip()}
        frame = frame.loc[frame["metric_name"].isin(requested)]
    if frame.empty:
        raise ValueError("no_kpis_in_authorized_scope")
    scored = score_kpi_anomalies(
        frame[["date", "department", "metric_name", "value", "target"]],
        reference_metrics=frame[["date", "department", "metric_name", "value", "target"]],
        threshold=DEFAULT_SCORE_THRESHOLD,
    ).head(arguments.max_results)
    return ToolOutput(
        data={
            "target": "operational_kpi_anomaly",
            "model_version": scored["model_version"].iloc[0],
            "advisory_only": True,
            "threshold": DEFAULT_SCORE_THRESHOLD,
            "score_interpretation": (
                "anomaly_score combines target-relative deviation, direction-aware shortfall, "
                "and robust historical deviation; it supports review and does not authorize action"
            ),
            "scores": scored.to_dict(orient="records"),
        },
        performed_action="JAX operational KPI anomaly scoring completed",
    )


def _draft_generation(arguments: DraftGenerationInput, context: ToolExecutionContext) -> ToolOutput:
    _scope(arguments.team_scope, context)
    return ToolOutput(
        data={"subject": arguments.subject, "body_points": arguments.body_points, "send": False},
        performed_action="non-sending draft prepared",
    )


def build_default_registry(
    *,
    kpi_repository: SafeQueryRepository | None = None,
    knowledge_tool: KnowledgeSearchTool | None = None,
    priority_scorer: LightGBMTaskPriorityScorer | None = None,
) -> ToolRegistry:
    """Build the fixed initial registry; no model-controlled registration exists."""

    registry = ToolRegistry()
    knowledge_tool = knowledge_tool or KnowledgeSearchTool()
    registry.register(
        ToolDefinition("approved_policy_search", "Search approved policy documents", PolicyLookupInput, "policy:read", False, 5.0, _policy_lookup(knowledge_tool))
    )
    registry.register(
        ToolDefinition("scoped_task_search", "Search scoped operational tasks", TaskSearchInput, "task:read", False, 5.0, _task_search)
    )
    registry.register(
        ToolDefinition("readonly_kpi_query", "Run one named read-only KPI query", KPIQueryInput, "kpi:read", False, 5.0, _kpi_query(kpi_repository))
    )
    registry.register(
        ToolDefinition(
            "task_priority_scoring",
            "Compute an advisory LightGBM task priority score",
            PriorityScoringInput,
            "task:compute",
            False,
            5.0,
            _priority_scoring(priority_scorer or LightGBMTaskPriorityScorer()),
        )
    )
    registry.register(
        ToolDefinition(
            "escalation_risk_scoring",
            "Escalation-risk scoring is unavailable until a separately evaluated model is approved",
            PriorityScoringInput,
            "risk:compute",
            False,
            5.0,
            _unimplemented_escalation_scoring,
        )
    )
    registry.register(
        ToolDefinition(
            "operational_kpi_anomaly_scoring",
            "Compute an advisory JAX operational KPI anomaly score",
            KPIAnomalyScoringInput,
            "kpi:compute",
            False,
            5.0,
            _kpi_anomaly_scoring,
        )
    )
    registry.register(
        ToolDefinition("operational_report_prepare", "Prepare a report preview without sending or writing", DraftGenerationInput, "report:draft", True, 5.0, _draft_generation)
    )
    registry.register(
        ToolDefinition("follow_up_draft_prepare", "Prepare a follow-up draft without sending", DraftGenerationInput, "followup:draft", True, 5.0, _draft_generation)
    )
    return registry
