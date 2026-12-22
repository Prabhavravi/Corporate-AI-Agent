"""Deterministic model-output policy checks.

The allowlist is not a permission system.  It only prevents a model from
inventing a tool name or an external operation.  Authentication, RBAC, data
scope, and approval state must be checked later by the service/workflow layer.
"""

from __future__ import annotations

from .schemas import AgentPlan, IntentCategory, RiskLevel, ToolCallRequest


APPROVED_TOOL_NAMES = frozenset(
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
)

TOOLS_REQUIRING_APPROVAL = frozenset(
    {"operational_report_prepare", "follow_up_draft_prepare"}
)


class PlanValidationError(ValueError):
    """Raised when a syntactically valid plan violates deterministic policy."""


def _all_tool_calls(plan: AgentPlan) -> list[ToolCallRequest]:
    return plan.required_tools + [call for step in plan.steps for call in step.tool_calls]


def validate_agent_plan(plan: AgentPlan) -> AgentPlan:
    """Reject unknown tools and model-assigned approval/permission behavior."""

    tool_calls = _all_tool_calls(plan)
    unknown_tools = {
        call.tool_name for call in tool_calls if call.tool_name not in APPROVED_TOOL_NAMES
    }
    if unknown_tools:
        raise PlanValidationError("plan contains an unknown tool")

    if plan.intent in {
        IntentCategory.UNAUTHORIZED_REQUEST,
        IntentCategory.AMBIGUOUS_REQUEST,
    }:
        if tool_calls or plan.steps:
            raise PlanValidationError("unauthorized or ambiguous requests cannot have executable steps")
        if not plan.requires_clarification:
            raise PlanValidationError("unauthorized or ambiguous requests require clarification")

    if any(call.tool_name in TOOLS_REQUIRING_APPROVAL for call in tool_calls):
        if not plan.approval_required:
            raise PlanValidationError("this tool requires an approval gate")
        if plan.risk_level not in {RiskLevel.CONSEQUENTIAL_DRAFT, RiskLevel.EXTERNAL_IRREVERSIBLE}:
            raise PlanValidationError("approval-gated tools require a consequential risk level")
        for step in plan.steps:
            if any(call.tool_name in TOOLS_REQUIRING_APPROVAL for call in step.tool_calls):
                if not step.approval_required:
                    raise PlanValidationError("approval-gated steps require an approval gate")

    if any(step.approval_required for step in plan.steps) and not plan.approval_required:
        raise PlanValidationError("an approval-gated step requires a plan approval gate")

    return plan
