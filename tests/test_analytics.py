from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analytics.baseline import (  # noqa: E402
    calculate_average_turnaround_hours,
    calculate_task_completion_rate,
    compare_metrics_to_targets,
    get_department_performance,
    get_task_volume_summary,
    identify_operational_bottlenecks,
    identify_overdue_tasks,
    identify_task_status_inconsistencies,
    identify_underperforming_metrics,
    summarize_data_quality,
)
from data.generate import DEFAULT_AS_OF, generate_all_datasets  # noqa: E402
from data.loaders import prepare_dataset_bundle  # noqa: E402


class AnalyticsBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.prepared = prepare_dataset_bundle(generate_all_datasets())
        cls.tasks = cls.prepared["operational_tasks"].frame
        cls.metrics = cls.prepared["department_metrics"].frame

    def test_task_summary_matches_source_rows(self) -> None:
        summary = get_task_volume_summary(self.tasks, as_of=DEFAULT_AS_OF)
        self.assertEqual(int(summary["total_tasks"].sum()), len(self.tasks))
        self.assertEqual(int(summary["completed_tasks"].sum()), int(self.tasks["status"].eq("completed").sum()))
        self.assertEqual(len(identify_overdue_tasks(self.tasks, as_of=DEFAULT_AS_OF)), 29)
        self.assertEqual(calculate_task_completion_rate(self.tasks), 45 / 116)
        self.assertAlmostEqual(calculate_average_turnaround_hours(self.tasks), 133.8222222222, places=8)

    def test_department_kpi_comparison_respects_metric_direction(self) -> None:
        compared = compare_metrics_to_targets(self.metrics)
        response = compared[compared["metric_name"].eq("response_hours")].iloc[0]
        self.assertEqual(response["direction"], "lower_is_better")
        self.assertEqual(bool(response["underperforming"]), bool(response["value"] > response["target"]))
        latest_underperforming = identify_underperforming_metrics(self.metrics)
        self.assertGreater(len(latest_underperforming), 0)
        self.assertEqual(set(get_department_performance(self.metrics)["department"]), set(self.metrics["department"]))

    def test_bottleneck_and_status_checks_are_explicit(self) -> None:
        bottlenecks = identify_operational_bottlenecks(self.tasks, as_of=DEFAULT_AS_OF)
        self.assertTrue(bottlenecks["bottleneck_flag"].any())
        self.assertIn("Sales", set(bottlenecks.loc[bottlenecks["bottleneck_flag"], "department"]))
        inconsistencies = identify_task_status_inconsistencies(self.tasks)
        self.assertEqual(inconsistencies["task_count"].sum(), 0)

    def test_data_quality_summary_reports_zero_invalid_records(self) -> None:
        validation = pd.concat(
            [dataset.report.to_frame() for dataset in self.prepared.values()], ignore_index=True
        )
        quality = summarize_data_quality(validation, self.prepared)
        self.assertEqual(int(quality["invalid_records"]["invalid_record_count"].sum()), 0)
        self.assertEqual(int(validation["severity"].eq("warning").sum()), 166)
        self.assertEqual(int(validation["severity"].eq("info").sum()), 13)


if __name__ == "__main__":
    unittest.main()
