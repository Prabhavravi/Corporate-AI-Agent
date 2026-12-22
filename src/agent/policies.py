"""Deterministic authorization and plan policy for the agent graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from llm.policy import PlanValidationError, validate_agent_plan
from llm.schemas import AgentPlan, IntentCategory, ToolCallRequest


ROLE_ALLOWED_TOOLS: dict[str, frozenset[str]] = {
    "Employee": frozenset(
        {
            "approved_policy_search",
            "scoped_task_search",
            "readonly_kpi_query",
            "operational_kpi_anomaly_scoring",
            "task_priority_scoring",
            "operational_report_prepare",
            "follow_up_draft_prepare",
        }
    ),
    "Team Lead": frozenset(
        {
            "approved_policy_search",
            "scoped_task_search",
            "readonly_kpi_query",
            "operational_kpi_anomaly_scoring",
            "task_priority_scoring",
            "escalation_risk_scoring",
            "operational_report_prepare",
            "follow_up_draft_prepare",
        }
    ),
    "Manager": frozenset(
        {
            "approved_policy_search",
            "scoped_task_search",
            "readonly_kpi_query",
            "operational_kpi_anomaly_scoring",
            "task_priority_scoring",
            "escalation_risk_scoring",
            "operational_report_prepare",
            "follow_up_draft_prepare",
        }
    ),
    "Administrator": frozenset(
        {
            "approved_policy_search",
            "scoped_task_search",
            "readonly_kpi_query",
            "operational_kpi_anomaly_scoring",
            "task_priority_scoring",
            "escalation_risk_scoring",
            "operational_report_prepare",
            "follow_up_draft_prepare",
        }
    ),
}

INTENT_TOOL: dict[IntentCategory, str] = {
    IntentCategory.KNOWLEDGE_SEARCH: "approved_policy_search",
    IntentCategory.TASK_SEARCH: "scoped_task_search",
    IntentCategory.KPI_ANALYTICS: "readonly_kpi_query",
    IntentCategory.KPI_ANOMALY: "operational_kpi_anomaly_scoring",
    IntentCategory.TASK_PRIORITIZATION: "task_priority_scoring",
    IntentCategory.REPORT_GENERATION: "operational_report_prepare",
    IntentCategory.FOLLOW_UP_DRAFTING: "follow_up_draft_prepare",
}


@dataclass(frozen=True)
class AuthorizationDecision:
    allowed: bool
    reason_code: str
    required_approval: bool = False


def authorize_intent(user_role: str, intent: IntentCategory | None) -> AuthorizationDecision:
    """Authorize the intent against the authenticated role, never the prompt."""

    if intent in {None, IntentCategory.AMBIGUOUS_REQUEST, IntentCategory.UNAUTHORIZED_REQUEST}:
        return AuthorizationDecision(False, "intent_not_authorizable")
    allowed_tools = ROLE_ALLOWED_TOOLS.get(user_role)
    required_tool = INTENT_TOOL.get(intent)
    if not allowed_tools or not required_tool or required_tool not in allowed_tools:
        return AuthorizationDecision(False, "role_tool_not_allowed")
    return AuthorizationDecision(
        True,
        "role_tool_allowed",
        required_tool in {"operational_report_prepare", "follow_up_draft_prepare"},
    )


def _scope_from_arguments(call: ToolCallRequest) -> str | None:
    for key in ("team_scope", "department_scope"):
        value = call.arguments.get(key)
        if value is not None:
            return str(value).strip()
    return None


def authorize_plan(
    user_role: str,
    plan: AgentPlan,
    *,
    allowed_teams: Iterable[str],
    allowed_access_levels: Iterable[str],
) -> AuthorizationDecision:
    """Apply role, allowlist, approval, and data-scope checks to a plan."""

    try:
        validate_agent_plan(plan)
    except PlanValidationError:
        return AuthorizationDecision(False, "plan_policy_invalid")

    allowed_tools = ROLE_ALLOWED_TOOLS.get(user_role)
    if not allowed_tools:
        return AuthorizationDecision(False, "unknown_role")
    calls = plan.required_tools + [call for step in plan.steps for call in step.tool_calls]
    if any(call.tool_name not in allowed_tools for call in calls):
        return AuthorizationDecision(False, "role_tool_not_allowed")

    teams = {team.strip() for team in allowed_teams if team.strip()}
    levels = {level.strip() for level in allowed_access_levels if level.strip()}
    if not levels:
        return AuthorizationDecision(False, "missing_data_scope")
    for call in calls:
        requested_scope = _scope_from_arguments(call)
        if requested_scope and requested_scope not in teams:
            return AuthorizationDecision(False, "data_scope_denied")

    approval_required = plan.approval_required or any(
        call.tool_name in {"operational_report_prepare", "follow_up_draft_prepare"}
        for call in calls
    )
    return AuthorizationDecision(True, "plan_authorized", approval_required)
