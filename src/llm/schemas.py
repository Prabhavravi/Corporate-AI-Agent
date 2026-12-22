"""Pydantic contracts for model output.

These contracts are intentionally strict.  Model output is advisory and must
be validated before a future workflow can consider it for any tool call.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class IntentCategory(str, Enum):
    KNOWLEDGE_SEARCH = "knowledge_search"
    TASK_SEARCH = "task_search"
    KPI_ANALYTICS = "kpi_analytics"
    KPI_ANOMALY = "kpi_anomaly"
    TASK_PRIORITIZATION = "task_prioritization"
    REPORT_GENERATION = "report_generation"
    FOLLOW_UP_DRAFTING = "follow_up_drafting"
    APPROVAL_REQUEST = "approval_request"
    UNAUTHORIZED_REQUEST = "unauthorized_request"
    AMBIGUOUS_REQUEST = "ambiguous_request"


class EvidenceSufficiency(str, Enum):
    SUFFICIENT = "sufficient"
    PARTIAL = "partial"
    INSUFFICIENT = "insufficient"


class RiskLevel(str, Enum):
    INFORMATIONAL = "informational"
    ANALYTICAL = "analytical"
    CONSEQUENTIAL_DRAFT = "consequential_draft"
    EXTERNAL_IRREVERSIBLE = "external_irreversible"


class IntentResult(StrictModel):
    category: IntentCategory
    rationale: str = Field(min_length=1, max_length=1000)
    confidence: float = Field(ge=0, le=1)
    needs_clarification: bool
    evidence_sufficiency: EvidenceSufficiency


class ToolCallRequest(StrictModel):
    """A proposed call shape, never a permission grant."""

    tool_name: str = Field(min_length=1, max_length=100)
    arguments: dict[str, Any] = Field(default_factory=dict)
    purpose: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def reject_permission_fields(self) -> "ToolCallRequest":
        forbidden = {
            "access",
            "access_level",
            "allow",
            "authorize",
            "authorization",
            "grant",
            "permission",
            "permissions",
            "role",
        }

        def contains_forbidden(value: Any) -> bool:
            if isinstance(value, dict):
                return any(
                    str(key).strip().lower() in forbidden
                    or contains_forbidden(nested)
                    for key, nested in value.items()
                )
            if isinstance(value, list):
                return any(contains_forbidden(item) for item in value)
            return False

        if contains_forbidden(self.arguments):
            raise ValueError("tool arguments cannot assign permissions or access")
        return self
class PlanStep(StrictModel):
    step_id: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=1000)
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    expected_outputs: list[str] = Field(min_length=1, max_length=20)
    risk_level: RiskLevel
    approval_required: bool

    @field_validator("dependencies", "expected_outputs")
    @classmethod
    def no_blank_items(cls, values: list[str]) -> list[str]:
        if any(not item.strip() for item in values):
            raise ValueError("list items must not be blank")
        return values


class AgentPlan(StrictModel):
    goal: str = Field(min_length=1, max_length=1000)
    intent: IntentCategory
    steps: list[PlanStep] = Field(max_length=20)
    required_tools: list[ToolCallRequest] = Field(default_factory=list)
    expected_outputs: list[str] = Field(min_length=1, max_length=20)
    risk_level: RiskLevel
    approval_required: bool
    requires_clarification: bool

    @field_validator("expected_outputs")
    @classmethod
    def no_blank_outputs(cls, values: list[str]) -> list[str]:
        if any(not item.strip() for item in values):
            raise ValueError("expected outputs must not be blank")
        return values

    @model_validator(mode="after")
    def validate_dependencies(self) -> "AgentPlan":
        step_ids = [step.step_id for step in self.steps]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("step_id values must be unique")
        known = set(step_ids)
        unknown_dependencies = {
            dependency
            for step in self.steps
            for dependency in step.dependencies
            if dependency not in known
        }
        if unknown_dependencies:
            raise ValueError("dependencies must reference a step in this plan")
        step_tool_signatures = {
            call.model_dump_json()
            for step in self.steps
            for call in step.tool_calls
        }
        required_tool_signatures = {call.model_dump_json() for call in self.required_tools}
        if not step_tool_signatures.issubset(required_tool_signatures):
            raise ValueError("required_tools must include every step tool call")
        return self


class EvidenceContext(StrictModel):
    """Caller-supplied, already scope-filtered evidence for response drafting."""

    source_id: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=10000)
    locator: str = Field(default="", max_length=500)


class SourceCitation(StrictModel):
    source_id: str = Field(min_length=1, max_length=200)
    # Knowledge citations retain the human-readable title alongside the stable
    # document ID. Non-document evidence may leave this empty.
    title: str = Field(default="", max_length=500)
    locator: str = Field(default="", max_length=500)


class AgentResponse(StrictModel):
    direct_answer: str = Field(min_length=1, max_length=5000)
    supporting_evidence: list[EvidenceContext] = Field(default_factory=list)
    source_citations: list[SourceCitation] = Field(default_factory=list)
    actions_performed: list[str] = Field(default_factory=list, max_length=20)
    limitations: list[str] = Field(default_factory=list, max_length=20)
    evidence_sufficiency: EvidenceSufficiency
    confidence: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_response_lists(self) -> "AgentResponse":
        if any(not item.strip() for item in self.actions_performed + self.limitations):
            raise ValueError("response list items must not be blank")
        citation_ids = [citation.source_id for citation in self.source_citations]
        if len(citation_ids) != len(set(citation_ids)):
            raise ValueError("source citations must be unique by source_id")
        return self
