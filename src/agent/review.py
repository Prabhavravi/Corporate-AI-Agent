"""Server-side plan review before any tool can execute."""

from __future__ import annotations

from dataclasses import dataclass

from llm.policy import PlanValidationError, validate_agent_plan
from llm.schemas import AgentPlan, RiskLevel, ToolCallRequest

from .executor import ToolRegistry
from .policies import AuthorizationDecision, authorize_plan
from .risk import RiskDecision, classify_plan


@dataclass(frozen=True)
class PlanReview:
    allowed: bool
    reason_code: str
    authorization: AuthorizationDecision
    risk: RiskDecision
    calls: tuple[ToolCallRequest, ...] = ()


def _all_calls(plan: AgentPlan) -> list[ToolCallRequest]:
    return plan.required_tools + [call for step in plan.steps for call in step.tool_calls]


def review_plan(
    *,
    user_role: str,
    plan: AgentPlan,
    registry: ToolRegistry,
    allowed_teams: tuple[str, ...],
    allowed_access_levels: tuple[str, ...],
    expected_intent: str | None = None,
) -> PlanReview:
    """Validate syntax, tool names, arguments, permissions, scope and risk."""

    no_tools = RiskDecision("low", RiskLevel.INFORMATIONAL, False, reason_code="not_reviewed")
    denied = AuthorizationDecision(False, "plan_not_reviewed")
    try:
        validate_agent_plan(plan)
    except PlanValidationError as exc:
        return PlanReview(False, "plan_policy_invalid", denied, no_tools)
    if expected_intent and plan.intent.value != expected_intent:
        return PlanReview(False, "plan_intent_mismatch", denied, no_tools)

    # ``required_tools`` intentionally mirrors the step calls in the existing
    # plan contract.  Validate both collections, but classify/execute the
    # required collection only once.
    proposed_calls = _all_calls(plan)
    calls = list(plan.required_tools)
    signatures = [call.model_dump_json() for call in calls]
    if len(signatures) != len(set(signatures)):
        return PlanReview(False, "duplicate_tool_call", denied, no_tools, tuple(calls))

    approval_requirements: dict[str, bool] = {}
    try:
        for call in proposed_calls:
            definition = registry.get(call.tool_name)
            # Validation is performed here and again in the executor immediately
            # before execution.  The model never controls the input schema.
            definition.input_schema.model_validate(call.arguments)
            approval_requirements[call.tool_name] = definition.approval_required
    except KeyError:
        return PlanReview(False, "tool_not_allowlisted", denied, no_tools, tuple(calls))
    except Exception:
        return PlanReview(False, "invalid_tool_arguments", denied, no_tools, tuple(calls))

    authorization = authorize_plan(
        user_role,
        plan,
        allowed_teams=allowed_teams,
        allowed_access_levels=allowed_access_levels,
    )
    if not authorization.allowed:
        return PlanReview(False, authorization.reason_code, authorization, no_tools, tuple(calls))

    risk = classify_plan(
        calls,
        tool_approval_requirements=approval_requirements,
        proposed_risk=plan.risk_level,
    )
    if risk.prohibited:
        return PlanReview(False, risk.reason_code, authorization, risk, tuple(calls))
    return PlanReview(True, "plan_authorized", authorization, risk, tuple(calls))
