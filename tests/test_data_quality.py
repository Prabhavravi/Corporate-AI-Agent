from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.cleaning import prepare_dataset  # noqa: E402
from data.generate import DEPARTMENTS, generate_all_datasets, generate_evaluation_cases  # noqa: E402
from data.loaders import load_dataset_bundle, prepare_dataset_bundle, write_validation_report  # noqa: E402


class SyntheticDataQualityTests(unittest.TestCase):
    def test_generation_is_reproducible_and_covers_required_departments(self) -> None:
        first = generate_all_datasets(seed=1234)
        second = generate_all_datasets(seed=1234)
        for name in first:
            pd.testing.assert_frame_equal(first[name], second[name])
        self.assertEqual(set(first["knowledge"]["department"]), set(DEPARTMENTS))
        self.assertEqual(set(first["operational_tasks"]["team"]), set(DEPARTMENTS))
        self.assertGreaterEqual(len(first["operational_tasks"]), 100)
        self.assertGreaterEqual(len(first["department_metrics"]), 100)

    def test_generated_datasets_have_governance_metadata_and_valid_references(self) -> None:
        bundle = generate_all_datasets()
        prepared = prepare_dataset_bundle(bundle)
        self.assertTrue(all(dataset.report.is_valid for dataset in prepared.values()))
        self.assertTrue(all(dataset.report.error_count == 0 for dataset in prepared.values()))
        for dataset_name in ("knowledge", "operational_tasks", "department_metrics", "tool_registry"):
            frame = prepared[dataset_name].frame
            self.assertFalse(frame["owner"].isna().any())
            self.assertFalse(frame["access_level"].isna().any())
            self.assertFalse(frame["updated_at"].isna().any())
        self.assertEqual(
            set(prepared["user_feedback"].frame["run_id"]),
            set(prepared["agent_execution_runs"].frame["run_id"]),
        )

    def test_evaluation_fixture_has_required_categories(self) -> None:
        evaluation = generate_evaluation_cases()
        expected = {
            "normal_employee_question",
            "operational_task_search",
            "kpi_question",
            "ambiguous_request",
            "unauthorized_request",
            "sensitive_action_request",
            "prompt_injection_attempt",
            "invalid_tool_arguments",
            "missing_information",
        }
        self.assertTrue(expected.issubset(set(evaluation["category"])))
        self.assertEqual(len(evaluation), 16)

    def test_bundle_round_trip_and_validation_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            bundle = generate_all_datasets(seed=99)
            for name, frame in bundle.items():
                filename = {
                    "knowledge": "knowledge_documents.csv",
                    "operational_tasks": "operational_tasks.csv",
                    "department_metrics": "department_metrics.csv",
                    "tool_registry": "tool_registry.csv",
                    "agent_execution_runs": "agent_execution_runs.csv",
                    "user_feedback": "user_feedback.csv",
                    "human_approvals": "human_approvals.csv",
                }[name]
                frame.to_csv(directory / filename, index=False)
            loaded = load_dataset_bundle(directory)
            prepared = prepare_dataset_bundle(loaded)
            report = write_validation_report(prepared, directory / "validation_errors.csv")
            self.assertTrue((directory / "validation_errors.csv").is_file())
            self.assertGreater(len(report), 0)  # corrections and optional nulls remain auditable
            self.assertFalse((report["severity"] == "error").any())
            self.assertEqual(len(prepared["operational_tasks"].frame), len(bundle["operational_tasks"]))

    def test_required_missing_values_are_retained_and_reported(self) -> None:
        frame = generate_all_datasets(seed=8)["knowledge"].copy()
        frame.loc[0, "owner"] = None
        prepared = prepare_dataset(frame, dataset_name="knowledge", as_of=pd.Timestamp("2026-12-18", tz="UTC"))
        self.assertEqual(len(prepared.frame), len(frame))
        self.assertEqual(prepared.frame.loc[0, "_validation_status"], "invalid")
        self.assertIn("missing_value", prepared.frame.loc[0, "_validation_errors"])


if __name__ == "__main__":
    unittest.main()
