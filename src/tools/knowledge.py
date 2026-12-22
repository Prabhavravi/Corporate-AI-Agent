"""Permission-aware retrieval from the approved synthetic knowledge corpus.

The search implementation is deliberately keyword based.  It applies the
server-supplied department, access-level, ownership, and freshness boundaries
before returning any document content.  Retrieved text is data only; this
module never interprets document text as instructions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from data.generate import ACCESS_LEVELS, DEFAULT_AS_OF, DEPARTMENTS


class KnowledgeSearchInput(BaseModel):
    """Validated arguments for an approved knowledge search."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=300)
    # ``team_scope`` remains accepted for compatibility with the Day 6 tool
    # contract.  ``department_scope`` is the canonical name for this tool.
    department_scope: str | None = Field(default=None, max_length=100)
    team_scope: str | None = Field(default=None, max_length=100)
    max_results: int = Field(default=5, ge=1, le=20)

    @model_validator(mode="after")
    def scopes_must_agree(self) -> "KnowledgeSearchInput":
        if self.department_scope and self.team_scope and self.department_scope != self.team_scope:
            raise ValueError("department_scope and team_scope must identify the same department")
        return self

    @property
    def requested_department(self) -> str | None:
        return self.department_scope or self.team_scope


@dataclass(frozen=True)
class KnowledgeSearchResult:
    """Structured, scope-filtered evidence returned by the knowledge tool."""

    records: tuple[dict[str, str], ...]
    citations: tuple[dict[str, str], ...]
    stale_count: int = 0


@dataclass(frozen=True)
class KnowledgeSearchContext:
    """Authenticated scope supplied by the agent tool adapter.

    The type is structural so the tool can also consume the existing
    ``ToolExecutionContext`` without importing the agent executor.
    """

    allowed_teams: tuple[str, ...]
    allowed_access_levels: tuple[str, ...]
    allowed_owners: tuple[str, ...] = ()
    as_of_date: str | None = None
    max_document_age_days: int = 30


REQUIRED_FIELDS = (
    "document_id",
    "title",
    "owner",
    "department",
    "access_level",
    "updated_at",
    "content",
    "source_reference",
)


class KnowledgeSearchTool:
    """Search approved knowledge while failing closed on scope ambiguity."""

    def __init__(
        self,
        *,
        dataset_path: Path | None = None,
        frame: pd.DataFrame | None = None,
        as_of: pd.Timestamp = DEFAULT_AS_OF,
        max_document_age_days: int = 30,
        approved_owners: Mapping[str, Iterable[str]] | None = None,
    ) -> None:
        if frame is None:
            root = Path(__file__).resolve().parents[2]
            dataset_path = dataset_path or root / "data" / "synthetic" / "knowledge_documents.csv"
            if not dataset_path.is_file():
                raise FileNotFoundError(dataset_path)
            frame = pd.read_csv(dataset_path)
        missing = set(REQUIRED_FIELDS) - set(frame.columns)
        if missing:
            raise ValueError(f"knowledge dataset is missing fields: {sorted(missing)}")
        if max_document_age_days < 0:
            raise ValueError("max_document_age_days must be non-negative")
        self._frame = frame.loc[:, list(REQUIRED_FIELDS)].copy()
        self._as_of = pd.Timestamp(as_of)
        if self._as_of.tzinfo is None:
            self._as_of = self._as_of.tz_localize("UTC")
        else:
            self._as_of = self._as_of.tz_convert("UTC")
        self._max_document_age_days = max_document_age_days
        self._approved_owners = (
            {department: frozenset(str(owner).strip() for owner in owners if str(owner).strip())
             for department, owners in approved_owners.items()}
            if approved_owners is not None
            else None
        )

    def search(self, arguments: KnowledgeSearchInput, context: KnowledgeSearchContext) -> KnowledgeSearchResult:
        """Return only fresh, owned documents inside the caller's scope."""

        levels = self._validate_access_levels(context.allowed_access_levels)
        departments = tuple(str(item).strip() for item in context.allowed_teams if str(item).strip())
        if not departments:
            raise PermissionError("missing_data_scope")
        requested = arguments.requested_department
        if requested and requested not in departments:
            raise PermissionError("data_scope_denied")
        if requested:
            departments = (requested,)
        elif len(departments) != 1:
            raise PermissionError("explicit_scope_required")

        as_of = self._parse_as_of(context.as_of_date)
        max_age = self._max_document_age_days
        if context.max_document_age_days < 0:
            raise PermissionError("invalid_freshness_policy")
        max_age = min(max_age, context.max_document_age_days)

        frame = self._frame.loc[
            self._frame["department"].isin(departments)
            & self._frame["access_level"].isin(levels)
        ].copy()
        frame["_updated_at"] = pd.to_datetime(frame["updated_at"], utc=True, errors="coerce")
        fresh = frame["_updated_at"].notna() & (frame["_updated_at"] <= as_of)
        fresh &= frame["_updated_at"] >= as_of - pd.Timedelta(days=max_age)
        stale_count = int((~fresh).sum())
        frame = frame.loc[fresh]

        frame = frame.loc[frame.apply(self._is_verified_owner, axis=1)]
        if context.allowed_owners:
            frame = frame.loc[frame["owner"].isin(set(context.allowed_owners))]

        terms = tuple(term.casefold() for term in arguments.query.split() if term.strip())
        if terms:
            searchable = (frame["title"].fillna("") + " " + frame["content"].fillna("")).str.casefold()
            frame = frame.loc[searchable.map(lambda text: all(term in text for term in terms))]

        frame = frame.sort_values(["updated_at", "document_id"], ascending=[False, True]).head(arguments.max_results)
        records = tuple(
            {field: str(row[field]) for field in REQUIRED_FIELDS}
            for _, row in frame.iterrows()
        )
        citations = tuple(
            {
                "source_id": record["document_id"],
                "title": record["title"],
                "locator": record["source_reference"],
            }
            for record in records
        )
        return KnowledgeSearchResult(records=records, citations=citations, stale_count=stale_count)

    def _is_verified_owner(self, row: pd.Series) -> bool:
        department = str(row["department"])
        owner = str(row["owner"]).strip()
        if self._approved_owners is not None:
            return owner in self._approved_owners.get(department, frozenset())
        canonical = f"synthetic-{department.casefold().replace(' ', '-')}-owner"
        return bool(owner) and owner == canonical

    @staticmethod
    def _validate_access_levels(levels: Iterable[str]) -> frozenset[str]:
        result = frozenset(str(level).strip() for level in levels if str(level).strip())
        if not result or not result.issubset(set(ACCESS_LEVELS)):
            raise PermissionError("invalid_access_scope")
        return result

    def _parse_as_of(self, value: str | None) -> pd.Timestamp:
        parsed = self._as_of if not value else pd.to_datetime(value, utc=True, errors="coerce")
        if pd.isna(parsed):
            raise PermissionError("invalid_as_of_date")
        return pd.Timestamp(parsed)


def canonical_owner(department: str) -> str:
    """Return the synthetic owner identifier used by the approved fixtures."""

    if department not in DEPARTMENTS:
        raise ValueError(f"unknown synthetic department: {department}")
    return f"synthetic-{department.casefold().replace(' ', '-')}-owner"
