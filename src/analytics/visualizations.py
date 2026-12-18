"""Matplotlib and Seaborn figures for the operational analytics baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .baseline import (
    compare_metrics_to_targets,
    get_department_performance,
    get_task_volume_summary,
    identify_operational_bottlenecks,
    identify_underperforming_metrics,
    summarize_task_priorities,
    summarize_task_statuses,
    summarize_turnaround_by_department,
)


def _save(fig: plt.Figure, output_dir: Path, name: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def create_baseline_figures(
    tasks: pd.DataFrame,
    metrics: pd.DataFrame,
    validation_errors: pd.DataFrame,
    *,
    as_of: Any,
    output_dir: Path,
) -> list[Path]:
    """Create and save the complete Day 4 figure set."""

    sns.set_theme(style="whitegrid", context="notebook")
    paths: list[Path] = []

    status = summarize_task_statuses(tasks)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=status, x="status", y="task_count", color="#4C78A8", ax=ax)
    ax.set(title="Task distribution by lifecycle status", xlabel="Status", ylabel="Tasks")
    ax.tick_params(axis="x", rotation=25)
    paths.append(_save(fig, output_dir, "task_distribution_by_status"))

    volume = get_task_volume_summary(tasks, as_of=as_of)
    department_status = tasks.groupby(["team", "status"], as_index=False).size().rename(columns={"team": "department", "size": "task_count"})
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=department_status, x="department", y="task_count", hue="status", ax=ax)
    ax.set(title="Department task distribution", xlabel="Department", ylabel="Tasks")
    ax.tick_params(axis="x", rotation=25)
    paths.append(_save(fig, output_dir, "task_distribution_by_department"))

    priority = summarize_task_priorities(tasks)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=priority, x="priority", y="task_count", color="#F58518", ax=ax)
    ax.set(title="Task volume by priority", xlabel="Priority", ylabel="Tasks")
    paths.append(_save(fig, output_dir, "task_distribution_by_priority"))

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=volume, x="department", y="completion_rate", color="#54A24B", ax=ax)
    ax.axhline(tasks["status"].eq("completed").mean(), color="#333333", linestyle="--", label="Overall rate")
    ax.set(title="Completion rate by department", xlabel="Department", ylabel="Completion rate")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=25)
    ax.legend()
    paths.append(_save(fig, output_dir, "completion_rate_by_department"))

    turnaround = summarize_turnaround_by_department(tasks)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=turnaround, x="department", y="average_turnaround_hours", color="#B279A2", ax=ax)
    ax.set(title="Average turnaround time for completed tasks", xlabel="Department", ylabel="Hours")
    ax.tick_params(axis="x", rotation=25)
    paths.append(_save(fig, output_dir, "turnaround_time_by_department"))

    compared = compare_metrics_to_targets(metrics)
    latest_date = pd.to_datetime(compared["date"], utc=True).max()
    latest = compared[pd.to_datetime(compared["date"], utc=True).eq(latest_date)].copy()
    actual_target = latest.melt(
        id_vars=["department", "metric_name"], value_vars=["value", "target"], var_name="measure", value_name="amount"
    )
    g = sns.catplot(
        data=actual_target,
        x="department",
        y="amount",
        hue="measure",
        col="metric_name",
        col_wrap=3,
        kind="bar",
        height=3.2,
        aspect=1.15,
        sharey=False,
    )
    g.set_titles("{col_name}")
    for ax in g.axes.flat:
        ax.tick_params(axis="x", labelrotation=60)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
    g.figure.suptitle(f"KPI actual versus target — {latest_date.date()}", y=1.03)
    paths.append(_save(g.figure, output_dir, "kpi_actual_vs_target"))

    trend = compared.copy()
    trend["date"] = pd.to_datetime(trend["date"], utc=True).dt.date
    g = sns.relplot(
        data=trend,
        x="date",
        y="value",
        hue="department",
        col="metric_name",
        col_wrap=3,
        kind="line",
        marker="o",
        height=3.2,
        aspect=1.15,
        facet_kws={"sharey": False},
    )
    g.set_titles("{col_name}")
    g.figure.suptitle("KPI trends over reporting periods", y=1.03)
    paths.append(_save(g.figure, output_dir, "kpi_trends"))

    bottlenecks = identify_operational_bottlenecks(tasks, as_of=as_of)
    fig, ax = plt.subplots(figsize=(10, 5))
    bottleneck_plot = bottlenecks.sort_values("department")
    melted = bottleneck_plot.melt(
        id_vars="department", value_vars=["overdue_tasks", "blocked_tasks", "high_risk_tasks"], var_name="signal", value_name="task_count"
    )
    sns.barplot(data=melted, x="department", y="task_count", hue="signal", ax=ax)
    ax.set(title="Operational bottleneck signals", xlabel="Department", ylabel="Tasks")
    ax.tick_params(axis="x", rotation=25)
    paths.append(_save(fig, output_dir, "operational_bottleneck_signals"))

    issue_summary = validation_errors.groupby(["dataset", "severity"], as_index=False).size().rename(columns={"size": "issue_count"})
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=issue_summary, x="dataset", y="issue_count", hue="severity", ax=ax)
    ax.set(title="Operational data-quality findings", xlabel="Dataset", ylabel="Findings")
    ax.tick_params(axis="x", rotation=35)
    paths.append(_save(fig, output_dir, "operational_error_analysis"))

    # Keep these calls visible in the plotting module so a future caller can
    # inspect the exact analytical tables used for the figures.
    _ = get_department_performance(metrics)
    _ = identify_underperforming_metrics(metrics)
    return paths
