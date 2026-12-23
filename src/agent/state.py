"""Typed state contracts for one in-memory agent workflow.

The state is execution-scoped.  It is deliberately not a persistent memory
store: a service may persist the redacted ``audit_events`` separately, but the
graph itself does not write conversation history or operational records.
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from llm.schemas import (
    AgentPlan,
    AgentResponse,
    EvidenceContext,
    IntentResult,
    RiskLevel,
    SourceCitation,
    ToolCallRequest,
)


ExecutionStatus = Literal[
    "received",
    "interpreted",
    "authorized",
    "unauthorized",
    "planning",
    "plan_invalid",
    "approval_pending",
    "tool_selected",
    "tool_running",
    "tool_succeeded",
    "recovering",
    "verified",
    "completed",
    "failed",
    "cancelled",
]
ApprovalStatus = Literal[
    "not_required",
    "not_requested",
    "pending",
    "approved",
    "rejected",
    "expired",
    "cancelled",
]


class ConversationTurn(TypedDict):
    """Short-term context supplied by the current session only."""

    role: Literal["user", "assistant"]
    content: str


class VerificationResult(TypedDict, total=False):
    passed: bool
    issues: list[str]
    checked_result_count: int


class AuditEvent(TypedDict, total=False):
    """Redacted event metadata suitable for a caller-owned audit sink."""

    event_type: str
    run_id: str
    correlation_id: str
    policy_version: str
    user_id: str
    user_role: str
    execution_status: str
    tool_name: str
    outcome: str
    error_code: str
    approval_id: str
    reviewer_id: str


class AgentState(TypedDict, total=False):
    """Shared LangGraph state for planner, executor, and verifier nodes."""

    run_id: str
    user_id: str
    user_role: str
    user_goal: str
    intent: IntentResult | None
    execution_plan: AgentPlan | None
    current_step: int
    tool_requests: list[ToolCallRequest]
    tool_results: list[dict[str, Any]]
    retrieved_context: list[EvidenceContext]
    citations: list[SourceCitation]
    risk_level: RiskLevel | None
    risk_class: Literal["low", "medium", "high"] | None
    approval_required: bool
    approval_status: ApprovalStatus
    approval_id: str | None
    approval_idempotency_key: str | None
    approval_expires_at: str | None
    execution_status: ExecutionStatus
    verification_result: VerificationResult
    final_response: AgentResponse | None
    error_history: list[str]
    retry_count: int

    # Authenticated, server-supplied scope.  These values are never inferred
    # from model output and are checked again before each tool call.
    allowed_teams: tuple[str, ...]
    allowed_access_levels: tuple[str, ...]
    conversation_context: list[ConversationTurn]
    audit_events: list[AuditEvent]

    # Bounded execution controls and transient routing fields.
    max_tool_calls: int
    max_recovery_attempts: int
    max_workflow_iterations: int
    workflow_iterations: int
    next_tool_index: int
    cancellation_requested: bool
    authorization_decision: Literal["unknown", "allowed", "denied"]
    plan_valid: bool
    recovery_target: Literal["none", "replan", "tool", "verification"]
    performed_actions: list[str]


def initial_state(
    *,
    run_id: str,
    correlation_id: str | None = None,
    user_id: str,
    user_role: str,
    user_goal: str,
    allowed_teams: tuple[str, ...] = (),
    allowed_access_levels: tuple[str, ...] = ("public", "internal"),
    conversation_context: list[ConversationTurn] | None = None,
    approval_status: ApprovalStatus = "not_requested",
    cancellation_requested: bool = False,
    max_tool_calls: int = 8,
    max_recovery_attempts: int = 2,
    max_workflow_iterations: int = 40,
) -> AgentState:
    """Create a fresh execution state with no persistent memory."""

    if not run_id.strip() or not user_id.strip() or not user_goal.strip():
        raise ValueError("run_id, user_id, and user_goal must be non-empty")
    if max_tool_calls < 1 or max_recovery_attempts < 0 or max_workflow_iterations < 1:
        raise ValueError("execution bounds must be positive, except recovery attempts may be zero")
    return AgentState(
        run_id=run_id,
        correlation_id=correlation_id or run_id,
        user_id=user_id,
        user_role=user_role,
        user_goal=user_goal,
        intent=None,
        execution_plan=None,
        current_step=-1,
        tool_requests=[],
        tool_results=[],
        retrieved_context=[],
        citations=[],
        risk_level=None,
        risk_class=None,
        approval_required=False,
        approval_status=approval_status,
        approval_id=None,
        approval_idempotency_key=None,
        approval_expires_at=None,
        execution_status="received",
        verification_result={},
        final_response=None,
        error_history=[],
        retry_count=0,
        allowed_teams=tuple(allowed_teams),
        allowed_access_levels=tuple(allowed_access_levels),
        conversation_context=list(conversation_context or []),
        audit_events=[],
        max_tool_calls=max_tool_calls,
        max_recovery_attempts=max_recovery_attempts,
        max_workflow_iterations=max_workflow_iterations,
        workflow_iterations=0,
        next_tool_index=0,
        cancellation_requested=cancellation_requested,
        authorization_decision="unknown",
        plan_valid=False,
        recovery_target="none",
        performed_actions=[],
    )
