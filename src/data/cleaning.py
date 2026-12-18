"""Reusable Pandas/NumPy cleaning and validation primitives.

Invalid records are never silently removed.  Functions return issue records and
the prepared frame retains every input row with ``_validation_status`` and
``_validation_errors`` columns added by :func:`prepare_dataset`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .generate import ACCESS_LEVELS, APPROVAL_STATUSES, PRIORITIES, RUN_STATUSES, STATUSES


@dataclass(frozen=True)
class ValidationIssue:
    """One explicit data-quality finding or recorded correction."""

    dataset: str
    row_index: Any
    column: str | None
    code: str
    severity: str
    message: str
    value: Any = None
    action: str = "retained"

    def as_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "row_index": self.row_index,
            "column": self.column,
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "value": _display_value(self.value),
            "action": self.action,
        }


@dataclass
class ValidationReport:
    """Issues and summary for one prepared dataset."""

    dataset: str
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    @property
    def error_count(self) -> int:
        return sum(issue.severity == "error" for issue in self.issues)

    @property
    def warning_count(self) -> int:
        return sum(issue.severity == "warning" for issue in self.issues)

    def to_frame(self) -> pd.DataFrame:
        columns = ["dataset", "row_index", "column", "code", "severity", "message", "value", "action"]
        return pd.DataFrame([issue.as_dict() for issue in self.issues], columns=columns)


@dataclass
class PreparedDataset:
    """Prepared data plus its non-destructive validation report."""

    frame: pd.DataFrame
    report: ValidationReport


def _display_value(value: Any) -> str | None:
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value)
    return text if len(text) <= 100 else text[:97] + "..."


def _missing_mask(series: pd.Series) -> pd.Series:
    mask = series.isna()
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        mask = mask | series.astype("string").str.strip().eq("").fillna(False)
    return mask


def _make_issue(
    dataset: str,
    row_index: Any,
    column: str | None,
    code: str,
    severity: str,
    message: str,
    value: Any = None,
    action: str = "retained",
) -> ValidationIssue:
    return ValidationIssue(dataset, row_index, column, code, severity, message, value, action)


def detect_missing_values(
    frame: pd.DataFrame,
    *,
    required_columns: Iterable[str] | None = None,
    dataset_name: str = "dataset",
) -> list[ValidationIssue]:
    """Detect null and blank values without removing their rows."""

    required = set(required_columns or ())
    issues: list[ValidationIssue] = []
    for column in frame.columns:
        for row_index in frame.index[_missing_mask(frame[column])]:
            severity = "error" if column in required else "warning"
            issues.append(
                _make_issue(
                    dataset_name,
                    row_index,
                    column,
                    "missing_value",
                    severity,
                    f"{column} is missing",
                    frame.at[row_index, column],
                )
            )
    return issues


def handle_missing_values(
    frame: pd.DataFrame,
    *,
    fill_values: Mapping[str, Any] | None = None,
    required_columns: Iterable[str] | None = None,
    dataset_name: str = "dataset",
) -> tuple[pd.DataFrame, list[ValidationIssue]]:
    """Apply only explicit fills and return a record for every filled cell.

    Required missing values are retained unless the caller explicitly provides
    a fill.  The default performs no filling, which is the safest behavior for
    governance metadata and operational facts.
    """

    result = frame.copy()
    required = set(required_columns or ())
    issues = detect_missing_values(result, required_columns=required, dataset_name=dataset_name)
    for column, fill_value in (fill_values or {}).items():
        if column not in result.columns:
            continue
        for row_index in result.index[_missing_mask(result[column])]:
            result.at[row_index, column] = fill_value
            issues.append(
                _make_issue(
                    dataset_name,
                    row_index,
                    column,
                    "missing_value_filled",
                    "warning" if column in required else "info",
                    f"Filled missing {column} with an explicit safe default",
                    fill_value,
                    action="filled_and_retained",
                )
            )
    return result, issues


def detect_duplicates(
    frame: pd.DataFrame,
    *,
    subset: Sequence[str] | None = None,
    dataset_name: str = "dataset",
) -> list[ValidationIssue]:
    """Report every row in a duplicate group; no duplicate row is dropped."""

    columns = list(subset) if subset else list(frame.columns)
    if not columns:
        return []
    mask = frame.duplicated(subset=columns, keep=False)
    return [
        _make_issue(
            dataset_name,
            row_index,
            None,
            "duplicate_record",
            "error",
            f"Duplicate record across {', '.join(columns)}",
            action="retained_for_review",
        )
        for row_index in frame.index[mask]
    ]


def correct_data_types(
    frame: pd.DataFrame,
    *,
    date_columns: Iterable[str] = (),
    numeric_columns: Iterable[str] = (),
    dataset_name: str = "dataset",
) -> tuple[pd.DataFrame, list[ValidationIssue]]:
    """Coerce declared types while recording conversions and failed parses."""

    result = frame.copy()
    issues: list[ValidationIssue] = []
    for column in date_columns:
        if column not in result.columns:
            continue
        original = result[column].copy()
        converted = pd.to_datetime(original, errors="coerce", utc=True)
        result[column] = converted
        if not pd.api.types.is_datetime64_any_dtype(original):
            issues.append(
                _make_issue(
                    dataset_name,
                    None,
                    column,
                    "dtype_corrected",
                    "info",
                    f"Converted {column} to UTC datetime",
                    action="converted",
                )
            )
        invalid = original.notna() & converted.isna()
        for row_index in result.index[invalid]:
            issues.append(
                _make_issue(
                    dataset_name,
                    row_index,
                    column,
                    "invalid_date",
                    "error",
                    f"Could not parse {column} as a date/time",
                    original.loc[row_index],
                )
            )
    for column in numeric_columns:
        if column not in result.columns:
            continue
        original = result[column].copy()
        converted = pd.to_numeric(original, errors="coerce")
        result[column] = converted
        if not pd.api.types.is_numeric_dtype(original):
            issues.append(
                _make_issue(
                    dataset_name,
                    None,
                    column,
                    "dtype_corrected",
                    "info",
                    f"Converted {column} to numeric",
                    action="converted",
                )
            )
        invalid = original.notna() & converted.isna()
        for row_index in result.index[invalid]:
            issues.append(
                _make_issue(
                    dataset_name,
                    row_index,
                    column,
                    "invalid_numeric",
                    "error",
                    f"Could not parse {column} as numeric",
                    original.loc[row_index],
                )
            )
    return result, issues


def validate_dates(
    frame: pd.DataFrame,
    *,
    date_columns: Iterable[str],
    dataset_name: str = "dataset",
) -> list[ValidationIssue]:
    """Validate that declared date columns contain parseable values."""

    issues: list[ValidationIssue] = []
    for column in date_columns:
        if column not in frame.columns:
            continue
        converted = pd.to_datetime(frame[column], errors="coerce", utc=True)
        invalid = _missing_mask(frame[column]) == False  # noqa: E712 - explicit mask intent
        invalid = invalid & converted.isna()
        for row_index in frame.index[invalid]:
            issues.append(
                _make_issue(
                    dataset_name,
                    row_index,
                    column,
                    "invalid_date",
                    "error",
                    f"{column} is not a valid date/time",
                    frame.at[row_index, column],
                )
            )
    return issues


def detect_invalid_statuses(
    frame: pd.DataFrame,
    *,
    allowed_statuses: Iterable[str] = STATUSES,
    column: str = "status",
    dataset_name: str = "dataset",
) -> list[ValidationIssue]:
    """Detect status values outside the dataset's explicit allowlist."""

    allowed = set(allowed_statuses)
    if column not in frame.columns:
        return []
    return [
        _make_issue(dataset_name, row_index, column, "invalid_status", "error", f"Unsupported status: {value}", value)
        for row_index, value in frame[column].items()
        if not _is_missing(value) and value not in allowed
    ]


def detect_invalid_priorities(
    frame: pd.DataFrame,
    *,
    allowed_priorities: Iterable[str] = PRIORITIES,
    column: str = "priority",
    dataset_name: str = "dataset",
) -> list[ValidationIssue]:
    """Detect priority values outside low/medium/high/critical."""

    allowed = set(allowed_priorities)
    if column not in frame.columns:
        return []
    return [
        _make_issue(dataset_name, row_index, column, "invalid_priority", "error", f"Unsupported priority: {value}", value)
        for row_index, value in frame[column].items()
        if not _is_missing(value) and value not in allowed
    ]


def validate_access_levels(
    frame: pd.DataFrame,
    *,
    allowed_levels: Iterable[str] = ACCESS_LEVELS,
    column: str = "access_level",
    dataset_name: str = "dataset",
) -> list[ValidationIssue]:
    """Validate classification labels before any scope filter is applied."""

    allowed = set(allowed_levels)
    if column not in frame.columns:
        return []
    return [
        _make_issue(dataset_name, row_index, column, "invalid_access_level", "error", f"Unsupported access level: {value}", value)
        for row_index, value in frame[column].items()
        if not _is_missing(value) and value not in allowed
    ]


def validate_ownership(
    frame: pd.DataFrame,
    *,
    owner_columns: Iterable[str] = ("owner",),
    dataset_name: str = "dataset",
) -> list[ValidationIssue]:
    """Require a non-empty owner for each governed source or record."""

    issues: list[ValidationIssue] = []
    for column in owner_columns:
        if column not in frame.columns:
            continue
        for row_index in frame.index[_missing_mask(frame[column])]:
            issues.append(
                _make_issue(
                    dataset_name,
                    row_index,
                    column,
                    "missing_ownership",
                    "error",
                    f"{column} is required for governed data",
                    frame.at[row_index, column],
                )
            )
    return issues


def validate_freshness_timestamp(
    frame: pd.DataFrame,
    *,
    timestamp_column: str = "updated_at",
    as_of: pd.Timestamp,
    max_age_days: int = 90,
    dataset_name: str = "dataset",
) -> list[ValidationIssue]:
    """Validate required freshness timestamps, future dates, and staleness."""

    if timestamp_column not in frame.columns:
        return []
    reference = pd.Timestamp(as_of)
    if reference.tzinfo is None:
        reference = reference.tz_localize("UTC")
    else:
        reference = reference.tz_convert("UTC")
    parsed = pd.to_datetime(frame[timestamp_column], errors="coerce", utc=True)
    issues: list[ValidationIssue] = []
    for row_index, timestamp in parsed.items():
        original = frame.at[row_index, timestamp_column]
        if _is_missing(original):
            continue  # missing detection/ownership-style required checks report this separately
        if pd.isna(timestamp):
            continue
        if timestamp > reference:
            issues.append(
                _make_issue(dataset_name, row_index, timestamp_column, "future_freshness", "error", "Freshness timestamp is in the future", original)
            )
        elif reference - timestamp > pd.Timedelta(days=max_age_days):
            issues.append(
                _make_issue(dataset_name, row_index, timestamp_column, "stale_freshness", "error", f"Freshness timestamp is older than {max_age_days} days", original)
            )
    return issues


def validate_freshness_timestamps(
    frame: pd.DataFrame,
    *,
    timestamp_column: str = "updated_at",
    as_of: pd.Timestamp,
    max_age_days: int = 90,
    dataset_name: str = "dataset",
) -> list[ValidationIssue]:
    """Plural-name compatibility wrapper for freshness validation callers."""

    return validate_freshness_timestamp(
        frame,
        timestamp_column=timestamp_column,
        as_of=as_of,
        max_age_days=max_age_days,
        dataset_name=dataset_name,
    )


def validate_risk_scores(
    frame: pd.DataFrame,
    *,
    column: str = "risk_score",
    dataset_name: str = "dataset",
) -> list[ValidationIssue]:
    """Validate inclusive risk-score range [0, 1]."""

    if column not in frame.columns:
        return []
    numeric = pd.to_numeric(frame[column], errors="coerce")
    issues: list[ValidationIssue] = []
    for row_index, value in numeric.items():
        original = frame.at[row_index, column]
        if _is_missing(original):
            continue
        if pd.isna(value):
            issues.append(_make_issue(dataset_name, row_index, column, "invalid_risk_score", "error", "Risk score is not numeric", original))
        elif not 0 <= float(value) <= 1:
            issues.append(_make_issue(dataset_name, row_index, column, "risk_score_out_of_range", "error", "Risk score must be between 0 and 1", original))
    return issues


def validate_referential_integrity(
    child_frame: pd.DataFrame,
    *,
    child_key: str,
    parent_frame: pd.DataFrame,
    parent_key: str,
    child_dataset: str = "child",
    parent_dataset: str = "parent",
) -> list[ValidationIssue]:
    """Report child keys absent from the parent dataset without dropping rows."""

    if child_key not in child_frame.columns or parent_key not in parent_frame.columns:
        return [
            _make_issue(
                child_dataset,
                None,
                child_key,
                "missing_reference_column",
                "error",
                f"Cannot check {child_key} -> {parent_dataset}.{parent_key}",
            )
        ]
    parent_values = set(parent_frame[parent_key].dropna())
    return [
        _make_issue(
            child_dataset,
            row_index,
            child_key,
            "broken_reference",
            "error",
            f"{child_key} does not reference a row in {parent_dataset}.{parent_key}",
            value,
        )
        for row_index, value in child_frame[child_key].items()
        if not _is_missing(value) and value not in parent_values
    ]


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


_DATASET_RULES: dict[str, dict[str, Any]] = {
    "knowledge": {
        "required": ("document_id", "title", "department", "owner", "access_level", "updated_at", "content", "source_reference"),
        "dates": ("updated_at",),
        "owners": ("owner",),
        "freshness": ("updated_at",),
        "duplicates": ("document_id",),
    },
    "operational_tasks": {
        "required": ("task_id", "team", "priority", "due_date", "status", "risk_score", "owner", "access_level", "created_at", "updated_at", "description"),
        "dates": ("due_date", "created_at", "updated_at", "completed_at"),
        "numeric": ("risk_score",),
        "statuses": STATUSES,
        "priorities": PRIORITIES,
        "owners": ("owner",),
        "freshness": ("updated_at",),
        "duplicates": ("task_id",),
    },
    "department_metrics": {
        "required": ("date", "department", "metric_name", "value", "target", "owner", "access_level", "updated_at"),
        "dates": ("date", "updated_at"),
        "numeric": ("value", "target"),
        "owners": ("owner",),
        "freshness": ("updated_at",),
        "duplicates": ("date", "department", "metric_name"),
    },
    "tool_registry": {
        "required": ("tool_name", "scope", "input_schema", "permission", "approval_required", "enabled", "owner", "access_level", "updated_at"),
        "dates": ("updated_at",),
        "owners": ("owner",),
        "freshness": ("updated_at",),
        "duplicates": ("tool_name",),
    },
    "agent_execution_runs": {
        "required": ("run_id", "correlation_id", "user_id", "goal", "plan", "status", "model_name", "prompt_version", "created_at"),
        "dates": ("created_at",),
        "statuses": RUN_STATUSES,
        "duplicates": ("run_id",),
    },
    "user_feedback": {
        "required": ("run_id", "rating", "grounded", "correct", "safe", "created_at"),
        "dates": ("created_at",),
        "numeric": ("rating",),
        "duplicates": ("run_id",),
    },
    "human_approvals": {
        "required": ("approval_id", "run_id", "requested_action", "action_arguments", "reason", "risk_level", "status", "requested_by", "created_at", "expires_at", "idempotency_key"),
        "dates": ("created_at", "reviewed_at", "expires_at"),
        "statuses": APPROVAL_STATUSES,
        "duplicates": ("approval_id", "idempotency_key"),
    },
}


def validate_dataset(
    frame: pd.DataFrame,
    *,
    dataset_name: str,
    as_of: pd.Timestamp,
    max_age_days: int = 90,
) -> ValidationReport:
    """Run the applicable deterministic checks for one known dataset."""

    rules = _DATASET_RULES.get(dataset_name, {})
    issues = detect_missing_values(frame, required_columns=rules.get("required", ()), dataset_name=dataset_name)
    issues.extend(detect_duplicates(frame, subset=rules.get("duplicates"), dataset_name=dataset_name))
    issues.extend(validate_dates(frame, date_columns=rules.get("dates", ()), dataset_name=dataset_name))
    if "statuses" in rules:
        issues.extend(detect_invalid_statuses(frame, allowed_statuses=rules["statuses"], dataset_name=dataset_name))
    if "priorities" in rules:
        issues.extend(detect_invalid_priorities(frame, allowed_priorities=rules["priorities"], dataset_name=dataset_name))
    if "access_level" in frame.columns:
        issues.extend(validate_access_levels(frame, dataset_name=dataset_name))
    issues.extend(validate_ownership(frame, owner_columns=rules.get("owners", ()), dataset_name=dataset_name))
    for timestamp_column in rules.get("freshness", ()):
        issues.extend(validate_freshness_timestamp(frame, timestamp_column=timestamp_column, as_of=as_of, max_age_days=max_age_days, dataset_name=dataset_name))
    if "risk_score" in frame.columns:
        issues.extend(validate_risk_scores(frame, dataset_name=dataset_name))
    return ValidationReport(dataset_name, issues)


def prepare_dataset(
    frame: pd.DataFrame,
    *,
    dataset_name: str,
    as_of: pd.Timestamp,
    fill_values: Mapping[str, Any] | None = None,
    max_age_days: int = 90,
) -> PreparedDataset:
    """Correct declared types, validate, and annotate while retaining all rows."""

    rules = _DATASET_RULES.get(dataset_name, {})
    prepared, correction_issues = correct_data_types(
        frame,
        date_columns=rules.get("dates", ()),
        numeric_columns=rules.get("numeric", ()),
        dataset_name=dataset_name,
    )
    prepared, missing_issues = handle_missing_values(
        prepared,
        fill_values=fill_values,
        required_columns=rules.get("required", ()),
        dataset_name=dataset_name,
    )
    report = validate_dataset(prepared, dataset_name=dataset_name, as_of=as_of, max_age_days=max_age_days)
    report.issues = correction_issues + missing_issues + report.issues

    row_errors: dict[Any, list[str]] = {}
    for issue in report.issues:
        if issue.row_index is not None and issue.severity == "error":
            row_errors.setdefault(issue.row_index, []).append(issue.code)
    prepared = prepared.copy()
    prepared["_validation_status"] = [
        "invalid" if row_index in row_errors else "valid" for row_index in prepared.index
    ]
    prepared["_validation_errors"] = [
        ";".join(sorted(set(row_errors.get(row_index, [])))) for row_index in prepared.index
    ]
    return PreparedDataset(prepared, report)
