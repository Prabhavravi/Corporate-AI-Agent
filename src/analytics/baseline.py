"""Deterministic operational analytics over prepared Pandas frames.

The functions in this module only calculate from caller-supplied frames. They
do not load data, perform authorization, write records, or make model calls.
Callers should prepare and authorize the source frames before invoking them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd


OPEN_TASK_STATUSES = frozenset({"pending", "in_progress", "blocked", "deferred"})
EXCLUDED_FROM_OPEN_TASKS = frozenset({"completed", "cancelled"})
TASK_PRIORITY_ORDER = ("low", "medium", "high", "critical")
TASK_STATUS_ORDER = ("pending", "in_progress", "blocked", "deferred", "completed", "cancelled")
HIGHER_IS_BETTER_METRICS = frozenset({"throughput", "completion_rate", "quality_score"})
LOWER_IS_BETTER_METRICS = frozenset({"response_hours", "backlog_count", "escalation_rate"})
METRIC_DIRECTIONS = {
    **{metric: "higher_is_better" for metric in HIGHER_IS_BETTER_METRICS},
    **{metric: "lower_is_better" for metric in LOWER_IS_BETTER_METRICS},
}


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _utc_series(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_datetime(frame[column], errors="coerce", utc=True)


def _as_of_timestamp(as_of: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(as_of)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _task_frame(tasks: pd.DataFrame) -> pd.DataFrame:
    _require_columns(
        tasks,
        ("task_id", "team", "priority", "due_date", "status", "risk_score", "created_at", "completed_at"),
        "tasks",
    )
    result = tasks.copy()
    result["risk_score"] = pd.to_numeric(result["risk_score"], errors="coerce")
    result["_due_at"] = _utc_series(result, "due_date")
    result["_created_at"] = _utc_series(result, "created_at")
    result["_completed_at"] = _utc_series(result, "completed_at")
    return result


def summarize_task_statuses(tasks: pd.DataFrame) -> pd.DataFrame:
    """Return task counts by lifecycle status in the documented order."""

    _require_columns(tasks, ("status",), "tasks")
    counts = tasks["status"].value_counts(dropna=False).rename_axis("status").reset_index(name="task_count")
    order = {status: index for index, status in enumerate(TASK_STATUS_ORDER)}
    counts["_order"] = counts["status"].map(order).fillna(len(order))
    return counts.sort_values(["_order", "status"], kind="stable").drop(columns="_order").reset_index(drop=True)


def summarize_task_priorities(tasks: pd.DataFrame) -> pd.DataFrame:
    """Return task volume and completion rate by priority."""

    _require_columns(tasks, ("priority", "status"), "tasks")
    result = (
        tasks.assign(_completed=tasks["status"].eq("completed"))
        .groupby("priority", dropna=False)
        .agg(task_count=("status", "size"), completed_tasks=("_completed", "sum"))
        .reset_index()
    )
    result["completion_rate"] = np.divide(
        result["completed_tasks"], result["task_count"], out=np.zeros(len(result), dtype=float), where=result["task_count"].ne(0)
    )
    order = {priority: index for index, priority in enumerate(TASK_PRIORITY_ORDER)}
    result["_order"] = result["priority"].map(order).fillna(len(order))
    return result.sort_values(["_order", "priority"], kind="stable").drop(columns="_order").reset_index(drop=True)


def identify_overdue_tasks(
    tasks: pd.DataFrame,
    *,
    as_of: Any,
    include_completed: bool = False,
) -> pd.DataFrame:
    """Return tasks due before ``as_of`` that are not terminally complete."""

    prepared = _task_frame(tasks)
    reference = _as_of_timestamp(as_of)
    eligible = prepared[prepared["_due_at"].lt(reference)]
    if not include_completed:
        eligible = eligible[~eligible["status"].isin(EXCLUDED_FROM_OPEN_TASKS)]
    return (
        eligible.sort_values(["_due_at", "risk_score", "task_id"], ascending=[True, False, True], kind="stable")
        .drop(columns=["_due_at", "_created_at", "_completed_at"])
        .reset_index(drop=True)
    )


def calculate_task_completion_rate(tasks: pd.DataFrame) -> float:
    """Return completed tasks divided by all non-cancelled tasks, as 0–1."""

    _require_columns(tasks, ("status",), "tasks")
    eligible = tasks["status"].ne("cancelled")
    denominator = int(eligible.sum())
    if denominator == 0:
        return 0.0
    return float(tasks.loc[eligible, "status"].eq("completed").mean())


def calculate_average_turnaround_hours(tasks: pd.DataFrame) -> float:
    """Return mean completion duration in hours for completed tasks."""

    prepared = _task_frame(tasks)
    completed = prepared[prepared["status"].eq("completed") & prepared["_completed_at"].notna()]
    if completed.empty:
        return float("nan")
    turnaround = (completed["_completed_at"] - completed["_created_at"]).dt.total_seconds() / 3600
    return float(turnaround.mean())


def identify_high_risk_tasks(tasks: pd.DataFrame, *, threshold: float = 0.75) -> pd.DataFrame:
    """Return tasks whose deterministic source risk score meets ``threshold``."""

    prepared = _task_frame(tasks)
    return (
        prepared[prepared["risk_score"].ge(threshold)]
        .sort_values(["risk_score", "due_date", "task_id"], ascending=[False, True, True], kind="stable")
        .drop(columns=["_due_at", "_created_at", "_completed_at"])
        .reset_index(drop=True)
    )


def get_task_volume_summary(
    tasks: pd.DataFrame,
    *,
    as_of: Any,
    high_risk_threshold: float = 0.75,
) -> pd.DataFrame:
    """Return department-level task volume, completion, overdue, and risk KPIs."""

    prepared = _task_frame(tasks)
    reference = _as_of_timestamp(as_of)
    prepared["_completed"] = prepared["status"].eq("completed")
    prepared["_open"] = prepared["status"].isin(OPEN_TASK_STATUSES)
    prepared["_overdue"] = prepared["_open"] & prepared["_due_at"].lt(reference)
    prepared["_high_risk"] = prepared["risk_score"].ge(high_risk_threshold)
    result = (
        prepared.groupby("team", dropna=False)
        .agg(
            total_tasks=("task_id", "size"),
            completed_tasks=("_completed", "sum"),
            open_tasks=("_open", "sum"),
            overdue_tasks=("_overdue", "sum"),
            high_risk_tasks=("_high_risk", "sum"),
        )
        .rename_axis("department")
        .reset_index()
    )
    result["completion_rate"] = np.divide(
        result["completed_tasks"], result["total_tasks"], out=np.zeros(len(result), dtype=float), where=result["total_tasks"].ne(0)
    )
    return result.sort_values("department", kind="stable").reset_index(drop=True)


def summarize_turnaround_by_department(tasks: pd.DataFrame) -> pd.DataFrame:
    """Return completed task count and average turnaround by department."""

    prepared = _task_frame(tasks)
    completed = prepared[prepared["status"].eq("completed") & prepared["_completed_at"].notna()].copy()
    completed["turnaround_hours"] = (completed["_completed_at"] - completed["_created_at"]).dt.total_seconds() / 3600
    result = (
        completed.groupby("team", dropna=False)
        .agg(
            completed_task_count=("task_id", "size"),
            average_turnaround_hours=("turnaround_hours", "mean"),
        )
        .rename_axis("department")
        .reset_index()
    )
    return result.sort_values("department", kind="stable").reset_index(drop=True)


def compare_metrics_to_targets(metrics: pd.DataFrame) -> pd.DataFrame:
    """Add direction-aware target comparison columns to KPI observations."""

    _require_columns(metrics, ("date", "department", "metric_name", "value", "target"), "metrics")
    result = metrics.copy()
    result["value"] = pd.to_numeric(result["value"], errors="coerce")
    result["target"] = pd.to_numeric(result["target"], errors="coerce")
    unknown = sorted(set(result["metric_name"].dropna()) - set(METRIC_DIRECTIONS))
    if unknown:
        raise ValueError(f"No direction is defined for KPI metrics: {unknown}")
    result["direction"] = result["metric_name"].map(METRIC_DIRECTIONS)
    result["variance"] = result["value"] - result["target"]
    result["target_met"] = np.where(
        result["direction"].eq("higher_is_better"),
        result["value"].ge(result["target"]),
        result["value"].le(result["target"]),
    )
    result["underperforming"] = ~result["target_met"]
    result["performance_index"] = np.where(
        result["direction"].eq("higher_is_better"),
        result["value"] / result["target"].replace(0, np.nan),
        result["target"] / result["value"].replace(0, np.nan),
    )
    result["attainment_percent"] = result["performance_index"] * 100
    return result.sort_values(["date", "department", "metric_name"], kind="stable").reset_index(drop=True)


def _latest_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    result = metrics.copy()
    result["_date"] = pd.to_datetime(result["date"], errors="coerce", utc=True)
    latest = result["_date"].max()
    return result[result["_date"].eq(latest)].drop(columns="_date")


def identify_underperforming_metrics(metrics: pd.DataFrame, *, latest_only: bool = True) -> pd.DataFrame:
    """Return KPI observations that miss their direction-aware target."""

    compared = compare_metrics_to_targets(metrics)
    if latest_only:
        compared = _latest_metrics(compared)
    return compared[compared["underperforming"]].reset_index(drop=True)


def get_department_performance(metrics: pd.DataFrame, *, latest_only: bool = True) -> pd.DataFrame:
    """Aggregate direction-aware KPI performance by department."""

    compared = compare_metrics_to_targets(metrics)
    if latest_only:
        compared = _latest_metrics(compared)
    result = (
        compared.groupby("department", dropna=False)
        .agg(
            metric_observations=("metric_name", "size"),
            target_met_count=("target_met", "sum"),
            underperforming_metric_count=("underperforming", "sum"),
            average_performance_index=("performance_index", "mean"),
        )
        .reset_index()
    )
    result["target_met_rate"] = np.divide(
        result["target_met_count"],
        result["metric_observations"],
        out=np.zeros(len(result), dtype=float),
        where=result["metric_observations"].ne(0),
    )
    return result.sort_values("department", kind="stable").reset_index(drop=True)


def identify_operational_bottlenecks(
    tasks: pd.DataFrame,
    *,
    as_of: Any,
    high_risk_threshold: float = 0.75,
    blocked_rate_threshold: float = 0.15,
    overdue_rate_threshold: float = 0.30,
) -> pd.DataFrame:
    """Flag departments with transparent blocked, overdue, or high-risk signals."""

    summary = get_task_volume_summary(tasks, as_of=as_of, high_risk_threshold=high_risk_threshold)
    summary["blocked_tasks"] = (
        tasks.groupby("team")["status"].apply(lambda statuses: statuses.eq("blocked").sum()).reindex(summary["department"]).to_numpy()
    )
    summary["blocked_rate"] = np.divide(
        summary["blocked_tasks"], summary["total_tasks"], out=np.zeros(len(summary), dtype=float), where=summary["total_tasks"].ne(0)
    )
    summary["overdue_rate"] = np.divide(
        summary["overdue_tasks"], summary["open_tasks"], out=np.zeros(len(summary), dtype=float), where=summary["open_tasks"].ne(0)
    )
    reasons: list[str] = []
    for row in summary.itertuples(index=False):
        row_reasons = []
        if row.blocked_rate >= blocked_rate_threshold:
            row_reasons.append("blocked_rate")
        if row.overdue_rate >= overdue_rate_threshold:
            row_reasons.append("overdue_rate")
        if row.high_risk_tasks > 0:
            row_reasons.append("high_risk_tasks")
        reasons.append(";".join(row_reasons))
    summary["bottleneck_reasons"] = reasons
    summary["bottleneck_flag"] = summary["bottleneck_reasons"].ne("")
    return summary.sort_values(["bottleneck_flag", "overdue_tasks", "blocked_tasks"], ascending=[False, False, False], kind="stable").reset_index(drop=True)


def identify_task_status_inconsistencies(tasks: pd.DataFrame) -> pd.DataFrame:
    """Check lifecycle timestamp invariants that are not covered by row schemas."""

    prepared = _task_frame(tasks)
    checks: Mapping[str, pd.Series] = {
        "completed_missing_completed_at": prepared["status"].eq("completed") & prepared["_completed_at"].isna(),
        "non_completed_with_completed_at": prepared["status"].ne("completed") & prepared["_completed_at"].notna(),
        "completed_before_created": prepared["_completed_at"].notna() & prepared["_completed_at"].lt(prepared["_created_at"]),
    }
    rows = []
    for issue_type, mask in checks.items():
        task_ids = prepared.loc[mask, "task_id"].astype(str).tolist()
        rows.append({"issue_type": issue_type, "task_count": len(task_ids), "task_ids": ";".join(task_ids)})
    return pd.DataFrame(rows, columns=["issue_type", "task_count", "task_ids"])


def summarize_data_quality(
    validation_errors: pd.DataFrame,
    prepared_datasets: Mapping[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Summarize validation findings, invalid rows, and missing metadata."""

    required = {"dataset", "code", "severity", "action"}
    if not required.issubset(validation_errors.columns):
        raise ValueError(f"validation_errors is missing required columns: {sorted(required - set(validation_errors.columns))}")
    issue_summary = (
        validation_errors.groupby(["dataset", "severity", "code"], dropna=False)
        .size()
        .reset_index(name="issue_count")
        .sort_values(["severity", "dataset", "code"], kind="stable")
        .reset_index(drop=True)
    )
    missing_metadata = validation_errors[
        validation_errors["code"].isin({"missing_value", "missing_ownership"})
    ].groupby(["dataset", "code"], dropna=False).size().reset_index(name="issue_count")
    if prepared_datasets:
        invalid_rows = []
        for dataset_name, prepared in prepared_datasets.items():
            frame = getattr(prepared, "frame", prepared)
            invalid_count = int(frame.get("_validation_status", pd.Series(dtype="string")).eq("invalid").sum())
            invalid_rows.append({"dataset": dataset_name, "invalid_record_count": invalid_count})
        invalid_records = pd.DataFrame(invalid_rows)
    else:
        error_rows = validation_errors[validation_errors["severity"].eq("error")]
        invalid_records = (
            error_rows.groupby("dataset", dropna=False)["row_index"].nunique().reset_index(name="invalid_record_count")
        )
    return {
        "issue_summary": issue_summary,
        "missing_metadata": missing_metadata.reset_index(drop=True),
        "invalid_records": invalid_records.sort_values("dataset", kind="stable").reset_index(drop=True),
    }
