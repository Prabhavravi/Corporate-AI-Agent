"""LangChain/Ollama planner facade used by the LangGraph nodes."""

from __future__ import annotations

from typing import Protocol

from llm.intent import IntentIdentifier
from llm.plan import PlanGenerator
from llm.policy import validate_agent_plan
from llm.schemas import AgentPlan, IntentResult


class PlannerProtocol(Protocol):
    def interpret_goal(self, goal: str) -> IntentResult: ...

    def create_plan(self, goal: str, intent: IntentResult) -> AgentPlan: ...

    def validate_plan(self, plan: AgentPlan) -> AgentPlan: ...


class AgentPlanner:
    """Keep model-facing planning separate from deterministic graph controls."""

    def __init__(
        self,
        *,
        intent_identifier: IntentIdentifier | None = None,
        plan_generator: PlanGenerator | None = None,
    ) -> None:
        self.intent_identifier = intent_identifier or IntentIdentifier()
        self.plan_generator = plan_generator or PlanGenerator()

    def interpret_goal(self, goal: str) -> IntentResult:
        return self.intent_identifier.identify(goal)

    def create_plan(self, goal: str, intent: IntentResult) -> AgentPlan:
        return self.plan_generator.generate(goal, intent)

    def validate_plan(self, plan: AgentPlan) -> AgentPlan:
        return validate_agent_plan(plan)
