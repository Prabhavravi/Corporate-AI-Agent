"""Execution-plan generation component."""

from __future__ import annotations

from .client import OllamaStructuredClient
from .policy import PlanValidationError, validate_agent_plan
from .prompts import plan_prompt
from .schemas import (
    AgentPlan,
    IntentCategory,
    IntentResult,
    RiskLevel,
)


class PlanGenerator:
    """Generate a proposed plan, never permissions or executable authority."""

    def __init__(self, client: OllamaStructuredClient | None = None) -> None:
        self.client = client or OllamaStructuredClient()

    def generate(self, request: str, intent: IntentResult) -> AgentPlan:
        if not request or not request.strip():
            return self.safe_fallback(IntentCategory.AMBIGUOUS_REQUEST)
        if intent.category in {
            IntentCategory.UNAUTHORIZED_REQUEST,
            IntentCategory.AMBIGUOUS_REQUEST,
        }:
            # Do not spend retries trying to turn a denied or unclear request
            # into an executable plan.
            return self.safe_fallback(intent.category)

        def validate_plan(plan: AgentPlan) -> AgentPlan:
            if plan.intent != intent.category:
                raise PlanValidationError("plan intent does not match the classified intent")
            return validate_agent_plan(plan)

        return self.client.invoke(
            schema=AgentPlan,
            prompt=plan_prompt(request, intent),
            fallback=lambda: self.safe_fallback(intent.category),
            post_validate=validate_plan,
        )

    @staticmethod
    def safe_fallback(intent: IntentCategory) -> AgentPlan:
        return AgentPlan(
            goal="No executable plan was generated.",
            intent=intent,
            steps=[],
            required_tools=[],
            expected_outputs=["clarification or human review required"],
            risk_level=RiskLevel.EXTERNAL_IRREVERSIBLE,
            approval_required=False,
            requires_clarification=True,
        )
