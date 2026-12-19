"""Validated, local-first structured LLM components.

This package contains model-facing helpers only.  It does not authenticate a
request, authorize a user, execute tools, or mutate corporate records.
"""

from .config import ModelConfig, ModelConfigError
from .intent import IntentIdentifier
from .plan import PlanGenerator
from .policy import PlanValidationError
from .response import ResponseGenerator
from .schemas import (
    AgentPlan,
    AgentResponse,
    EvidenceContext,
    IntentCategory,
    IntentResult,
    PlanStep,
    RiskLevel,
    SourceCitation,
    ToolCallRequest,
)

__all__ = [
    "AgentPlan",
    "AgentResponse",
    "EvidenceContext",
    "IntentCategory",
    "IntentIdentifier",
    "IntentResult",
    "ModelConfig",
    "ModelConfigError",
    "PlanGenerator",
    "PlanStep",
    "PlanValidationError",
    "ResponseGenerator",
    "RiskLevel",
    "SourceCitation",
    "ToolCallRequest",
]
