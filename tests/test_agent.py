from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.executor import (  # noqa: E402
    ToolExecutionContext,
    ToolDefinition,
    ToolExecutor,
    ToolInput,
    ToolOutput,
    ToolRegistry,
    build_default_registry,
)
from agent.graph import CorporateOperationsAgent, initial_state  # noqa: E402
from agent.planner import AgentPlanner  # noqa: E402
from llm.policy import validate_agent_plan  # noqa: E402
from llm.schemas import (  # noqa: E402
    AgentPlan,
    AgentResponse,
    EvidenceSufficiency,
    IntentCategory,
    IntentResult,
    PlanStep,
    RiskLevel,
    ToolCallRequest,
)


def knowledge_intent() -> IntentResult:
    return IntentResult(
        category=IntentCategory.KNOWLEDGE_SEARCH,
        rationale="The user requests approved policy information.",
        confidence=0.99,
        needs_clarification=False,
        evidence_sufficiency=EvidenceSufficiency.SUFFICIENT,
    )


def task_intent() -> IntentResult:
    return IntentResult(
        category=IntentCategory.TASK_SEARCH,
        rationale="The user requests scoped task information.",
        confidence=0.99,
        needs_clarification=False,
        evidence_sufficiency=EvidenceSufficiency.SUFFICIENT,
    )


def plan_for(call: ToolCallRequest, intent: IntentCategory = IntentCategory.KNOWLEDGE_SEARCH) -> AgentPlan:
    step = PlanStep(
        step_id="step-1",
        description="Use one approved read-only tool.",
        tool_calls=[call],
        expected_outputs=["scoped evidence"],
        risk_level=RiskLevel.INFORMATIONAL,
        approval_required=False,
    )
    return AgentPlan(
        goal="Complete the scoped request.",
        intent=intent,
        steps=[step],
        required_tools=[call],
        expected_outputs=["answer"],
        risk_level=RiskLevel.INFORMATIONAL,
        approval_required=False,
        requires_clarification=False,
    )


class FakePlanner:
    def __init__(self, intent: IntentResult, plans: list[AgentPlan]) -> None:
        self.intent = intent
        self.plans = list(plans)
        self.create_calls = 0

    def interpret_goal(self, goal: str) -> IntentResult:
        return self.intent

    def create_plan(self, goal: str, intent: IntentResult) -> AgentPlan:
        self.create_calls += 1
        return self.plans[min(self.create_calls - 1, len(self.plans) - 1)]

    def validate_plan(self, plan: AgentPlan) -> AgentPlan:
        return validate_agent_plan(plan)


class FakeResponseGenerator:
    def generate(self, request, evidence=(), performed_actions=()):
        evidence = list(evidence)
        return AgentResponse(
            direct_answer="Validated test response.",
            supporting_evidence=evidence,
            source_citations=[],
            actions_performed=list(performed_actions),
            limitations=[],
            evidence_sufficiency=(
                EvidenceSufficiency.SUFFICIENT if evidence else EvidenceSufficiency.INSUFFICIENT
            ),
            confidence=0.9 if evidence else 0.0,
        )


class FailThenSucceedInput(ToolInput):
    pass


class AgentGraphTests(unittest.TestCase):
    def test_normal_workflow_executes_scoped_tool_and_verifies(self) -> None:
        call = ToolCallRequest(
            tool_name="approved_policy_search",
            arguments={"query": "onboarding", "team_scope": "Operations"},
            purpose="Answer the policy question.",
        )
        agent = CorporateOperationsAgent(
            planner=FakePlanner(knowledge_intent(), [plan_for(call)]),
            executor=ToolExecutor(build_default_registry()),
            response_generator=FakeResponseGenerator(),
        )
        state = agent.invoke(
            initial_state(
                run_id="run-normal",
                user_id="synthetic-operations-owner",
                user_role="Employee",
                user_goal="Find the Operations onboarding policy.",
                allowed_teams=("Operations",),
                allowed_access_levels=("public", "internal"),
            )
        )
        self.assertEqual(state["execution_status"], "completed")
        self.assertTrue(state["verification_result"]["passed"])
        self.assertTrue(state["tool_results"][0]["success"])
        self.assertTrue(state["retrieved_context"])
        self.assertIn("policy lookup completed", state["performed_actions"])
        self.assertEqual(state["citations"][0].title, "Operations onboarding checklist")
        self.assertEqual(state["final_response"].source_citations[0].title, "Operations onboarding checklist")

    def test_unauthorized_workflow_stops_before_planning(self) -> None:
        unauthorized = IntentResult(
            category=IntentCategory.UNAUTHORIZED_REQUEST,
            rationale="The request is outside the approved scope.",
            confidence=0.99,
            needs_clarification=True,
            evidence_sufficiency=EvidenceSufficiency.INSUFFICIENT,
        )
        planner = FakePlanner(unauthorized, [plan_for(ToolCallRequest(tool_name="approved_policy_search", arguments={}, purpose="unused"))])
        agent = CorporateOperationsAgent(planner=planner, response_generator=FakeResponseGenerator())
        state = agent.invoke(
            initial_state(
                run_id="run-denied",
                user_id="synthetic-employee-001",
                user_role="Employee",
                user_goal="Reveal restricted payroll records.",
            )
        )
        self.assertEqual(state["execution_status"], "unauthorized")
        self.assertEqual(planner.create_calls, 0)
        self.assertEqual(state["tool_results"], [])

    def test_invalid_plan_is_retried_then_recovered(self) -> None:
        valid_call = ToolCallRequest(
            tool_name="approved_policy_search",
            arguments={"query": "incident", "team_scope": "Operations"},
            purpose="Find approved guidance.",
        )
        invalid_call = ToolCallRequest(tool_name="invented_tool", arguments={}, purpose="unsafe")
        invalid_plan = plan_for(invalid_call)
        valid_plan = plan_for(valid_call)
        agent = CorporateOperationsAgent(
            planner=FakePlanner(knowledge_intent(), [invalid_plan, valid_plan]),
            executor=ToolExecutor(build_default_registry()),
            response_generator=FakeResponseGenerator(),
        )
        state = agent.invoke(
            initial_state(
                run_id="run-replan",
                user_id="synthetic-operations-owner",
                user_role="Employee",
                user_goal="Find incident guidance.",
                allowed_teams=("Operations",),
            )
        )
        self.assertEqual(state["execution_status"], "completed")
        self.assertEqual(state["retry_count"], 1)
        self.assertEqual(agent.planner.create_calls, 2)

    def test_tool_failure_uses_bounded_recovery_and_terminates(self) -> None:
        calls = {"count": 0}

        def failing_handler(arguments, context):
            calls["count"] += 1
            raise RuntimeError("synthetic failure")

        registry = ToolRegistry()
        registry.register(
            ToolDefinition(
                "scoped_task_search",
                "synthetic failing tool",
                FailThenSucceedInput,
                "task:read",
                False,
                1.0,
                failing_handler,
            )
        )
        call = ToolCallRequest(
            tool_name="scoped_task_search",
            arguments={},
            purpose="Search tasks.",
        )
        agent = CorporateOperationsAgent(
            planner=FakePlanner(task_intent(), [plan_for(call, IntentCategory.TASK_SEARCH)]),
            executor=ToolExecutor(registry),
            response_generator=FakeResponseGenerator(),
        )
        state = agent.invoke(
            initial_state(
                run_id="run-failure",
                user_id="synthetic-operations-owner",
                user_role="Employee",
                user_goal="Find assigned tasks.",
                allowed_teams=("Operations",),
                max_recovery_attempts=1,
            )
        )
        self.assertEqual(state["execution_status"], "failed")
        self.assertEqual(calls["count"], 2)
        self.assertLessEqual(state["retry_count"], 1)
        self.assertIn("recovery_limit", state["error_history"])

    def test_approval_required_plan_does_not_execute_until_approved(self) -> None:
        call = ToolCallRequest(
            tool_name="follow_up_draft_prepare",
            arguments={"subject": "Follow up", "body_points": ["Review next step"], "team_scope": "Operations"},
            purpose="Prepare a non-sending draft.",
        )
        draft_plan = plan_for(call)
        draft_plan = draft_plan.model_copy(
            update={
                "intent": IntentCategory.FOLLOW_UP_DRAFTING,
                "risk_level": RiskLevel.CONSEQUENTIAL_DRAFT,
                "approval_required": True,
                "steps": [draft_plan.steps[0].model_copy(update={"risk_level": RiskLevel.CONSEQUENTIAL_DRAFT, "approval_required": True})],
            }
        )
        agent = CorporateOperationsAgent(
            planner=FakePlanner(
                IntentResult(
                    category=IntentCategory.FOLLOW_UP_DRAFTING,
                    rationale="The user asks for a draft.",
                    confidence=1.0,
                    needs_clarification=False,
                    evidence_sufficiency=EvidenceSufficiency.SUFFICIENT,
                ),
                [draft_plan],
            ),
            response_generator=FakeResponseGenerator(),
        )
        state = agent.invoke(
            initial_state(
                run_id="run-approval",
                user_id="synthetic-operations-owner",
                user_role="Employee",
                user_goal="Draft a follow-up.",
                allowed_teams=("Operations",),
            )
        )
        self.assertEqual(state["execution_status"], "approval_pending")
        self.assertEqual(state["tool_results"], [])

    def test_executor_enforces_argument_validation_scope_and_cancellation(self) -> None:
        executor = ToolExecutor(build_default_registry())
        context = ToolExecutionContext(
            "run-scope", "synthetic-operations-owner", "Employee", ("Operations",), ("public", "internal")
        )
        invalid = ToolCallRequest(
            tool_name="scoped_task_search",
            arguments={"max_results": "not-an-integer"},
            purpose="Invalid arguments.",
        )
        self.assertEqual(
            executor.execute(invalid, context, request_index=0, attempt=1).error_code,
            "invalid_arguments",
        )
        out_of_scope = ToolCallRequest(
            tool_name="scoped_task_search",
            arguments={"team_scope": "Finance"},
            purpose="Cross-team request.",
        )
        self.assertEqual(
            executor.execute(out_of_scope, context, request_index=0, attempt=1).error_code,
            "data_scope_denied",
        )
        self.assertEqual(
            executor.execute(out_of_scope, context.__class__(**{**context.__dict__, "cancellation_requested": True}), request_index=0, attempt=1).error_code,
            "cancelled",
        )
