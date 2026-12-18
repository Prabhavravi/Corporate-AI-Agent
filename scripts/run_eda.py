"""Run the Day 4 analytics baseline without regenerating source datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from analytics.baseline import (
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
from analytics.visualizations import create_baseline_figures
from data.generate import DEFAULT_AS_OF
from data.loaders import load_dataset_bundle, prepare_dataset_bundle, write_validation_report


def _records(frame: pd.DataFrame) -> list[dict[str, object]]:
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def run(input_dir: Path, output_dir: Path, *, as_of: pd.Timestamp = DEFAULT_AS_OF) -> dict[str, object]:
    bundle = load_dataset_bundle(input_dir)
    prepared = prepare_dataset_bundle(bundle, as_of=as_of)
    validation_path = output_dir / "validation_errors.csv"
    validation_errors = write_validation_report(prepared, validation_path)
    tasks = prepared["operational_tasks"].frame
    metrics = prepared["department_metrics"].frame
    figures = create_baseline_figures(
        tasks,
        metrics,
        validation_errors,
        as_of=as_of,
        output_dir=output_dir / "figures",
    )
    quality = summarize_data_quality(validation_errors, prepared)
    latest_metrics = compare_metrics_to_targets(metrics)
    summary = {
        "as_of": as_of.isoformat(),
        "source_rows": {name: int(len(dataset.frame)) for name, dataset in prepared.items()},
        "task_total": int(len(tasks)),
        "task_completed": int(tasks["status"].eq("completed").sum()),
        "task_open": int(tasks["status"].isin({"pending", "in_progress", "blocked", "deferred"}).sum()),
        "task_overdue": int(len(identify_overdue_tasks(tasks, as_of=as_of))),
        "task_completion_rate": calculate_task_completion_rate(tasks),
        "average_turnaround_hours": calculate_average_turnaround_hours(tasks),
        "high_risk_task_count": int(len(identify_high_risk_tasks(tasks))),
        "task_status_counts": _records(summarize_task_statuses(tasks)),
        "task_priority_summary": _records(summarize_task_priorities(tasks)),
        "department_task_summary": _records(get_task_volume_summary(tasks, as_of=as_of)),
        "turnaround_by_department": _records(summarize_turnaround_by_department(tasks)),
        "department_kpi_performance": _records(get_department_performance(metrics)),
        "underperforming_latest_kpis": _records(identify_underperforming_metrics(metrics)),
        "kpi_latest_comparisons": _records(latest_metrics[latest_metrics["date"].eq(latest_metrics["date"].max())]),
        "operational_bottlenecks": _records(identify_operational_bottlenecks(tasks, as_of=as_of)),
        "task_status_inconsistencies": _records(identify_task_status_inconsistencies(tasks)),
        "data_quality": {name: _records(frame) for name, frame in quality.items()},
        "figure_paths": [str(path) for path in figures],
    }
    summary_path = output_dir / "analytics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    summary = run(args.input_dir, args.output_dir)
    print(json.dumps({"task_total": summary["task_total"], "figure_count": len(summary["figure_paths"])}, indent=2))


if __name__ == "__main__":
    main()
