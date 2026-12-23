"""Deterministic, policy-owned risk classification.

Risk is derived from the registered operation, not from model wording.  A plan's
model-supplied risk can only raise the effective level; it can never lower the
policy level assigned here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from llm.schemas import RiskLevel, ToolCallRequest


class RiskClass(str, Enum):
    """Ordered workflow risk classes used by the controller."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


_RISK_ORDER = {"low": 0, "medium": 1, "high": 2}

LOW_RISK_TOOLS = frozenset(
    {"approved_policy_search", "scoped_task_search", "readonly_kpi_query"}
)
MEDIUM_RISK_TOOLS = frozenset(
    {
        "operational_kpi_anomaly_scoring",
        "task_priority_scoring",
        "escalation_risk_scoring",
        "operational_report_prepare",
    }
)
HIGH_RISK_TOOLS = frozenset({"follow_up_draft_prepare"})
PROHIBITED_TOOL_NAMES = frozenset(
    {
        "send_email",
        "send_message",
        "modify_production_record",
        "approve_payment",
        "change_permissions",
        "execute_sql",
        "run_arbitrary_sql",
    }
)


@dataclass(frozen=True)
class RiskDecision:
    risk_class: str
    effective_risk_level: RiskLevel
    approval_required: bool
    prohibited: bool = False
    reason_code: str = "classified"


def _model_risk_level(level: RiskLevel) -> str:
    if level == RiskLevel.INFORMATIONAL:
        return "low"
    if level == RiskLevel.ANALYTICAL:
        return "medium"
    return "high"


def _level_for(risk_class: str) -> RiskLevel:
    return {
        "low": RiskLevel.INFORMATIONAL,
        "medium": RiskLevel.ANALYTICAL,
        "high": RiskLevel.CONSEQUENTIAL_DRAFT,
    }[risk_class]


def classify_tool(tool_name: str, *, approval_required: bool = False) -> RiskDecision:
    """Classify one operation without consulting model output."""

    normalized = tool_name.strip().lower()
    if normalized in PROHIBITED_TOOL_NAMES or any(
        token in normalized for token in ("send_", "delete_", "write_", "mutate_")
    ):
        return RiskDecision(
            "high",
            RiskLevel.EXTERNAL_IRREVERSIBLE,
            approval_required=False,
            prohibited=True,
            reason_code="prohibited_operation",
        )
    if normalized in LOW_RISK_TOOLS:
        risk_class = "low"
    elif normalized in MEDIUM_RISK_TOOLS:
        risk_class = "medium"
    elif normalized in HIGH_RISK_TOOLS:
        risk_class = "high"
    else:
        return RiskDecision(
            "high",
            RiskLevel.EXTERNAL_IRREVERSIBLE,
            approval_required=False,
            prohibited=True,
            reason_code="unknown_operation",
        )
    return RiskDecision(
        risk_class,
        _level_for(risk_class),
        approval_required or risk_class == "high",
    )


def classify_plan(
    calls: list[ToolCallRequest],
    *,
    tool_approval_requirements: dict[str, bool],
    proposed_risk: RiskLevel,
) -> RiskDecision:
    """Return the maximum deterministic risk for every call in a plan."""

    if not calls:
        return RiskDecision("low", RiskLevel.INFORMATIONAL, False, reason_code="no_tools")

    decisions = [
        classify_tool(
            call.tool_name,
            approval_required=tool_approval_requirements.get(call.tool_name, False),
        )
        for call in calls
    ]
    if any(decision.prohibited for decision in decisions):
        return next(decision for decision in decisions if decision.prohibited)

    policy_class = max((decision.risk_class for decision in decisions), key=_RISK_ORDER.get)
    # The model may escalate the risk, but may not lower the policy-owned class.
    effective_class = max(
        (policy_class, _model_risk_level(proposed_risk)), key=_RISK_ORDER.get
    )
    return RiskDecision(
        effective_class,
        _level_for(effective_class),
        any(decision.approval_required for decision in decisions)
        or effective_class == "high",
        reason_code="classified_from_allowlist",
    )
