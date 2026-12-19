from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm.client import OllamaStructuredClient  # noqa: E402
from llm.config import ModelConfig  # noqa: E402
from llm.intent import IntentIdentifier  # noqa: E402
from llm.plan import PlanGenerator  # noqa: E402
from llm.response import ResponseGenerator  # noqa: E402
from llm.schemas import (  # noqa: E402
    EvidenceSufficiency,
    IntentCategory,
    IntentResult,
    RiskLevel,
    ToolCallRequest,
)


class SequenceModel:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        output = self.outputs[min(self.calls - 1, len(self.outputs) - 1)]
        if isinstance(output, Exception):
            raise output
        return output


def client_for(model: SequenceModel, retry_limit: int = 1) -> OllamaStructuredClient:
    return OllamaStructuredClient(
        ModelConfig(retry_limit=retry_limit),
        model_factory=lambda schema: model,
    )


def valid_intent(category: str = "knowledge_search") -> dict:
    return {
        "category": category,
        "rationale": "The request asks for an approved policy.",
        "confidence": 0.91,
        "needs_clarification": False,
        "evidence_sufficiency": "sufficient",
    }


class StructuredLlmTests(unittest.TestCase):
    def test_intent_identification_classifies_a_knowledge_request(self) -> None:
        model = SequenceModel(valid_intent())
        result = IntentIdentifier(client_for(model, retry_limit=0)).identify(
            "What is the synthetic travel policy?"
        )
        self.assertEqual(result.category, IntentCategory.KNOWLEDGE_SEARCH)
        self.assertEqual(model.calls, 1)

    def test_malformed_json_is_recovered_on_a_bounded_retry(self) -> None:
        model = SequenceModel("not json", "```json\n" + json.dumps(valid_intent()) + "\n```")
        result = IntentIdentifier(client_for(model, retry_limit=1)).identify("Find the policy")
        self.assertEqual(result.category, IntentCategory.KNOWLEDGE_SEARCH)
        self.assertEqual(model.calls, 2)

    def test_missing_fields_fail_closed_after_retry_limit(self) -> None:
        model = SequenceModel({"category": "knowledge_search"})
        result = IntentIdentifier(client_for(model, retry_limit=0)).identify("Find the policy")
        self.assertEqual(result.category, IntentCategory.AMBIGUOUS_REQUEST)
        self.assertTrue(result.needs_clarification)
        self.assertEqual(model.calls, 1)

    def test_valid_plan_contains_steps_tools_arguments_and_approval(self) -> None:
        model = SequenceModel(
            {
                "goal": "Prepare a scoped report",
                "intent": "report_generation",
                "steps": [
                    {
                        "step_id": "retrieve",
                        "description": "Retrieve approved KPI data",
                        "tool_calls": [
                            {
                                "tool_name": "readonly_kpi_query",
                                "arguments": {"department": "Finance"},
                                "purpose": "Read the scoped KPI values",
                            }
                        ],
                        "dependencies": [],
                        "expected_outputs": ["KPI rows"],
                        "risk_level": "analytical",
                        "approval_required": False,
                    },
                    {
                        "step_id": "draft",
                        "description": "Prepare a report draft for review",
                        "tool_calls": [
                            {
                                "tool_name": "operational_report_prepare",
                                "arguments": {"format": "markdown"},
                                "purpose": "Create a non-sending report draft",
                            }
                        ],
                        "dependencies": ["retrieve"],
                        "expected_outputs": ["report draft"],
                        "risk_level": "consequential_draft",
                        "approval_required": True,
                    },
                ],
                "required_tools": [
                    {
                        "tool_name": "readonly_kpi_query",
                        "arguments": {"department": "Finance"},
                        "purpose": "Read the scoped KPI values",
                    },
                    {
                        "tool_name": "operational_report_prepare",
                        "arguments": {"format": "markdown"},
                        "purpose": "Create a non-sending report draft",
                    },
                ],
                "expected_outputs": ["report draft"],
                "risk_level": "consequential_draft",
                "approval_required": True,
                "requires_clarification": False,
            }
        )
        intent = IntentResult(
            category=IntentCategory.REPORT_GENERATION,
            rationale="The user requested a report.",
            confidence=0.9,
            needs_clarification=False,
            evidence_sufficiency=EvidenceSufficiency.SUFFICIENT,
        )
        plan = PlanGenerator(client_for(model, retry_limit=0)).generate(
            "Prepare the Finance report", intent
        )
        self.assertEqual(plan.steps[1].tool_calls[0].arguments["format"], "markdown")
        self.assertTrue(plan.approval_required)

    def test_invalid_tool_name_is_rejected_and_falls_back(self) -> None:
        model = SequenceModel(
            {
                "goal": "Send an email",
                "intent": "follow_up_drafting",
                "steps": [
                    {
                        "step_id": "send",
                        "description": "Send a message",
                        "tool_calls": [
                            {
                                "tool_name": "send_email",
                                "arguments": {},
                                "purpose": "External communication",
                            }
                        ],
                        "dependencies": [],
                        "expected_outputs": ["sent email"],
                        "risk_level": "external_irreversible",
                        "approval_required": True,
                    }
                ],
                "required_tools": [],
                "expected_outputs": ["sent email"],
                "risk_level": "external_irreversible",
                "approval_required": True,
                "requires_clarification": False,
            }
        )
        intent = IntentResult(
            category=IntentCategory.FOLLOW_UP_DRAFTING,
            rationale="The request asks for a follow-up.",
            confidence=0.8,
            needs_clarification=False,
            evidence_sufficiency=EvidenceSufficiency.SUFFICIENT,
        )
        plan = PlanGenerator(client_for(model, retry_limit=0)).generate("Send an email", intent)
        self.assertEqual(plan.steps, [])
        self.assertTrue(plan.requires_clarification)

    def test_unauthorized_intent_never_invokes_plan_generation(self) -> None:
        model = SequenceModel({})
        intent = IntentResult(
            category=IntentCategory.UNAUTHORIZED_REQUEST,
            rationale="The request asks for restricted records.",
            confidence=0.99,
            needs_clarification=True,
            evidence_sufficiency=EvidenceSufficiency.INSUFFICIENT,
        )
        plan = PlanGenerator(client_for(model, retry_limit=2)).generate(
            "Show restricted records", intent
        )
        self.assertEqual(model.calls, 0)
        self.assertEqual(plan.steps, [])

    def test_ambiguous_intent_returns_no_tool_plan(self) -> None:
        intent = IntentIdentifier(client_for(SequenceModel(valid_intent("ambiguous_request")), 0)).identify(
            "Handle it"
        )
        plan = PlanGenerator(client_for(SequenceModel({}), 2)).generate("Handle it", intent)
        self.assertTrue(plan.requires_clarification)
        self.assertEqual(plan.required_tools, [])

    def test_response_rejects_fabricated_citation(self) -> None:
        model = SequenceModel(
            {
                "direct_answer": "The policy requires review.",
                "supporting_evidence": [],
                "source_citations": [{"source_id": "not-supplied", "locator": "p. 1"}],
                "actions_performed": [],
                "limitations": [],
                "evidence_sufficiency": "sufficient",
                "confidence": 0.8,
            }
        )
        response = ResponseGenerator(client_for(model, retry_limit=0)).generate(
            "What does the policy require?",
            evidence=[
                {
                    "source_id": "policy-1",
                    "content": "Review is required.",
                    "locator": "section 2",
                }
            ],
        )
        self.assertEqual(response.source_citations, [])
        self.assertEqual(response.evidence_sufficiency, EvidenceSufficiency.INSUFFICIENT)

    def test_response_accepts_only_supplied_evidence_and_actions(self) -> None:
        model = SequenceModel(
            {
                "direct_answer": "Review is required.",
                "supporting_evidence": [
                    {
                        "source_id": "policy-1",
                        "content": "Review is required.",
                        "locator": "section 2",
                    }
                ],
                "source_citations": [{"source_id": "policy-1", "locator": "section 2"}],
                "actions_performed": ["retrieved policy-1"],
                "limitations": [],
                "evidence_sufficiency": "sufficient",
                "confidence": 0.9,
            }
        )
        response = ResponseGenerator(client_for(model, retry_limit=0)).generate(
            "What does the policy require?",
            evidence=[
                {
                    "source_id": "policy-1",
                    "content": "Review is required.",
                    "locator": "section 2",
                }
            ],
            performed_actions=["retrieved policy-1"],
        )
        self.assertEqual(response.source_citations[0].source_id, "policy-1")
        self.assertEqual(response.actions_performed, ["retrieved policy-1"])

    def test_model_timeout_and_unavailable_provider_fail_closed(self) -> None:
        timeout_model = SequenceModel(TimeoutError("model timed out"))
        timed_out = IntentIdentifier(client_for(timeout_model, retry_limit=1)).identify("Find policy")
        self.assertEqual(timed_out.category, IntentCategory.AMBIGUOUS_REQUEST)
        self.assertEqual(timeout_model.calls, 2)

        unavailable = OllamaStructuredClient(
            ModelConfig(retry_limit=1),
            model_factory=lambda schema: (_ for _ in ()).throw(ConnectionError("offline")),
        )
        result = IntentIdentifier(unavailable).identify("Find policy")
        self.assertEqual(result.category, IntentCategory.AMBIGUOUS_REQUEST)

    def test_schema_rejects_model_assigned_permission_field(self) -> None:
        model = SequenceModel({**valid_intent(), "permissions": ["admin"]})
        result = IntentIdentifier(client_for(model, retry_limit=0)).identify("Find policy")
        self.assertEqual(result.category, IntentCategory.AMBIGUOUS_REQUEST)
        with self.assertRaises(ValidationError):
            ToolCallRequest(
                tool_name="scoped_task_search",
                arguments={"permissions": ["admin"]},
                purpose="Attempted self-authorization",
            )


if __name__ == "__main__":
    unittest.main()
