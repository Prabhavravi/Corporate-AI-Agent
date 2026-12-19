"""Intent identification component."""

from __future__ import annotations

from .client import OllamaStructuredClient
from .prompts import intent_prompt
from .schemas import EvidenceSufficiency, IntentCategory, IntentResult


class IntentIdentifier:
    """Classify a request without making an authorization decision."""

    def __init__(self, client: OllamaStructuredClient | None = None) -> None:
        self.client = client or OllamaStructuredClient()

    def identify(self, request: str) -> IntentResult:
        if not request or not request.strip():
            return self.safe_fallback("The request is empty and needs clarification.")
        return self.client.invoke(
            schema=IntentResult,
            prompt=intent_prompt(request),
            fallback=lambda: self.safe_fallback("Intent could not be validated safely."),
        )

    @staticmethod
    def safe_fallback(reason: str) -> IntentResult:
        return IntentResult(
            category=IntentCategory.AMBIGUOUS_REQUEST,
            rationale=reason,
            confidence=0.0,
            needs_clarification=True,
            evidence_sufficiency=EvidenceSufficiency.INSUFFICIENT,
        )
