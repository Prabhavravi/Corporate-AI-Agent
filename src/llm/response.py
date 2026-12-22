"""Evidence-grounded response generation component."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from .client import OllamaStructuredClient
from .prompts import response_prompt
from .schemas import AgentResponse, EvidenceContext, EvidenceSufficiency


class ResponseGenerator:
    """Draft a response from caller-supplied evidence without fabricating sources."""

    def __init__(self, client: OllamaStructuredClient | None = None) -> None:
        self.client = client or OllamaStructuredClient()

    def generate(
        self,
        request: str,
        evidence: Sequence[EvidenceContext | Mapping[str, str]] = (),
        performed_actions: Iterable[str] = (),
    ) -> AgentResponse:
        if not request or not request.strip():
            return self.safe_fallback("The request is empty; no answer was generated.")
        contexts = [
            item if isinstance(item, EvidenceContext) else EvidenceContext.model_validate(item)
            for item in evidence
        ]
        if not contexts:
            return self.safe_fallback("No supporting information was found in approved knowledge or analytics sources.")
        actions = tuple(action.strip() for action in performed_actions if action.strip())
        source_ids = {item.source_id for item in contexts}
        allowed_citations = {(item.source_id, item.locator) for item in contexts}
        allowed_citations.update((source_id, "") for source_id in source_ids)
        return self.client.invoke(
            schema=AgentResponse,
            prompt=response_prompt(
                request,
                (item.model_dump() for item in contexts),
                actions,
            ),
            fallback=lambda: self.safe_fallback("No response passed deterministic validation."),
            post_validate=lambda response: self._validate_grounding(
                response, source_ids, allowed_citations, set(actions)
            ),
        )

    @staticmethod
    def _validate_grounding(
        response: AgentResponse,
        source_ids: set[str],
        allowed_citations: set[tuple[str, str]],
        performed_actions: set[str],
    ) -> AgentResponse:
        evidence_ids = {item.source_id for item in response.supporting_evidence}
        cited_ids = {item.source_id for item in response.source_citations}
        if not evidence_ids.issubset(source_ids):
            raise ValueError("response contains evidence outside the supplied scope")
        if not cited_ids.issubset(source_ids):
            raise ValueError("response contains a fabricated citation")
        if any(
            (citation.source_id, citation.locator) not in allowed_citations
            for citation in response.source_citations
        ):
            raise ValueError("response contains a fabricated citation locator")
        if not set(response.actions_performed).issubset(performed_actions):
            raise ValueError("response claims an action not supplied by the caller")
        return response

    @staticmethod
    def safe_fallback(reason: str) -> AgentResponse:
        return AgentResponse(
            direct_answer=(
                "I could not ground an answer in approved knowledge or analytics evidence. "
                "Please clarify the request or review it manually."
            ),
            supporting_evidence=[],
            source_citations=[],
            actions_performed=[],
            limitations=[reason],
            evidence_sufficiency=EvidenceSufficiency.INSUFFICIENT,
            confidence=0.0,
        )
