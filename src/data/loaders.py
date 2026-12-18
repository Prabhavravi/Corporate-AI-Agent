"""CSV loaders, bundle preparation, and least-privilege data scoping helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .cleaning import (
    PreparedDataset,
    ValidationIssue,
    prepare_dataset,
    validate_referential_integrity,
)
from .generate import ACCESS_LEVELS, DATASET_FILES, DEFAULT_AS_OF


class DataScopeError(ValueError):
    """Raised when a requested data scope is malformed."""


def load_dataset(path: Path, *, dataset_name: str | None = None) -> pd.DataFrame:
    """Load one synthetic CSV without dropping rows or applying authorization."""

    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    if dataset_name is not None:
        frame.attrs["dataset_name"] = dataset_name
    return frame


def load_dataset_bundle(input_dir: Path) -> dict[str, pd.DataFrame]:
    """Load all seven schema-aligned synthetic datasets from a directory."""

    return {
        dataset_name: load_dataset(input_dir / filename, dataset_name=dataset_name)
        for dataset_name, filename in DATASET_FILES.items()
    }


def _append_issues(prepared: PreparedDataset, issues: Iterable[ValidationIssue]) -> None:
    prepared.report.issues.extend(issues)
    row_errors: dict[object, list[str]] = {}
    for issue in prepared.report.issues:
        if issue.row_index is not None and issue.severity == "error":
            row_errors.setdefault(issue.row_index, []).append(issue.code)
    prepared.frame["_validation_status"] = [
        "invalid" if index in row_errors else "valid" for index in prepared.frame.index
    ]
    prepared.frame["_validation_errors"] = [
        ";".join(sorted(set(row_errors.get(index, [])))) for index in prepared.frame.index
    ]


def prepare_dataset_bundle(
    bundle: dict[str, pd.DataFrame],
    *,
    as_of: pd.Timestamp = DEFAULT_AS_OF,
    max_age_days: int = 90,
) -> dict[str, PreparedDataset]:
    """Prepare each dataset and perform the two known foreign-key checks."""

    prepared = {
        dataset_name: prepare_dataset(
            frame,
            dataset_name=dataset_name,
            as_of=as_of,
            max_age_days=max_age_days,
        )
        for dataset_name, frame in bundle.items()
    }
    if "user_feedback" in prepared and "agent_execution_runs" in prepared:
        _append_issues(
            prepared["user_feedback"],
            validate_referential_integrity(
                prepared["user_feedback"].frame,
                child_key="run_id",
                parent_frame=prepared["agent_execution_runs"].frame,
                parent_key="run_id",
                child_dataset="user_feedback",
                parent_dataset="agent_execution_runs",
            ),
        )
    if "human_approvals" in prepared and "agent_execution_runs" in prepared:
        _append_issues(
            prepared["human_approvals"],
            validate_referential_integrity(
                prepared["human_approvals"].frame,
                child_key="run_id",
                parent_frame=prepared["agent_execution_runs"].frame,
                parent_key="run_id",
                child_dataset="human_approvals",
                parent_dataset="agent_execution_runs",
            ),
        )
    return prepared


def filter_authorized_records(
    frame: pd.DataFrame,
    *,
    allowed_access_levels: Iterable[str],
    scope_column: str | None = None,
    allowed_scope_values: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Apply a narrow, explicit metadata/scope filter for read preparation.

    This helper is not an identity or RBAC system.  Callers must authenticate
    the user and authorize the requested purpose before supplying these scopes.
    It returns only authorized rows and never mutates the source frame.
    """

    access = set(allowed_access_levels)
    invalid_access = access - set(ACCESS_LEVELS)
    if invalid_access:
        raise DataScopeError(f"Unknown access levels: {sorted(invalid_access)}")
    if "access_level" not in frame.columns:
        raise DataScopeError("Data scope requires an access_level column")
    result = frame.loc[frame["access_level"].isin(access)].copy()
    if scope_column is not None:
        if scope_column not in frame.columns:
            raise DataScopeError(f"Scope column not found: {scope_column}")
        if allowed_scope_values is None:
            raise DataScopeError("allowed_scope_values is required when scope_column is set")
        result = result.loc[result[scope_column].isin(set(allowed_scope_values))].copy()
    return result


def write_validation_report(
    prepared: dict[str, PreparedDataset],
    output_path: Path,
) -> pd.DataFrame:
    """Write all issue records to one reviewable CSV and return the frame."""

    reports = [dataset.report.to_frame() for dataset in prepared.values()]
    columns = ["dataset", "row_index", "column", "code", "severity", "message", "value", "action"]
    combined = pd.concat(reports, ignore_index=True) if reports else pd.DataFrame(columns=columns)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)
    return combined
