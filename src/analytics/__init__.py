"""Reusable, read-only operational analytics for the synthetic baseline."""

from .baseline import (
    calculate_average_turnaround_hours,
    calculate_task_completion_rate,
    compare_metrics_to_targets,
    get_department_performance,
    get_task_volume_summary,
    identify_high_risk_tasks,
    identify_operational_bottlenecks,
    identify_overdue_tasks,
    identify_task_status_inconsistencies,
    identify_underperforming_metrics,
    summarize_data_quality,
    summarize_task_priorities,
    summarize_task_statuses,
    summarize_turnaround_by_department,
)

__all__ = [
    "calculate_average_turnaround_hours",
    "calculate_task_completion_rate",
    "compare_metrics_to_targets",
    "get_department_performance",
    "get_task_volume_summary",
    "identify_high_risk_tasks",
    "identify_operational_bottlenecks",
    "identify_overdue_tasks",
    "identify_task_status_inconsistencies",
    "identify_underperforming_metrics",
    "summarize_data_quality",
    "summarize_task_priorities",
    "summarize_task_statuses",
    "summarize_turnaround_by_department",
]
