from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.executor import ToolExecutionContext, ToolExecutor, build_default_registry  # noqa: E402
from agent.policies import authorize_intent  # noqa: E402
from llm.schemas import IntentCategory, ToolCallRequest  # noqa: E402
from models.jax_model import (  # noqa: E402
    DEFAULT_SCORE_THRESHOLD,
    FEATURE_NAMES,
    MODEL_VERSION,
    evaluate_scores,
    material_shortfall_labels,
    prepare_kpi_features,
    score_kpi_anomalies,
    score_numeric_features,
    select_threshold,
    statistical_baseline_scores,
)


class JAXKPIAnomalyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.metrics = pd.read_csv(
            Path(__file__).resolve().parents[1] / "data" / "synthetic" / "department_metrics.csv"
        )
        cls.train = cls.metrics[cls.metrics["date"] < "2026-12-11"].reset_index(drop=True)
        cls.validation = cls.metrics[cls.metrics["date"] == "2026-12-11"].reset_index(drop=True)

    def test_jax_kernel_uses_expected_shape_and_finite_output(self) -> None:
        features = prepare_kpi_features(self.validation, reference_metrics=self.train)
        self.assertEqual(tuple(features.columns), FEATURE_NAMES)
        scores = score_numeric_features(features)
        self.assertEqual(scores.shape, (len(self.validation),))
        self.assertTrue(np.isfinite(scores).all())
        self.assertTrue(((scores >= 0.0) & (scores <= 1.0)).all())

    def test_input_shape_and_invalid_values_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            score_numeric_features(np.ones((3, 2)))
        with self.assertRaises(ValueError):
            score_numeric_features(np.ones(3))

        missing = self.metrics.drop(columns=["target"])
        with self.assertRaisesRegex(ValueError, "target"):
            score_kpi_anomalies(missing)

        invalid = self.metrics.copy()
        invalid.loc[0, "value"] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            score_kpi_anomalies(invalid)

        invalid_metric = self.metrics.copy()
        invalid_metric.loc[0, "metric_name"] = "unrestricted_sql"
        with self.assertRaisesRegex(ValueError, "unsupported"):
            score_kpi_anomalies(invalid_metric)

    def test_reproducibility_and_output_contract(self) -> None:
        first = score_kpi_anomalies(self.validation, reference_metrics=self.train)
        second = score_kpi_anomalies(self.validation, reference_metrics=self.train)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(first["model_version"].unique().tolist(), [MODEL_VERSION])
        self.assertTrue(first["anomaly_score"].between(0.0, 1.0, inclusive="both").all())
        self.assertTrue(first["anomaly_flag"].isin([True, False]).all())
        self.assertTrue((first["threshold"] == DEFAULT_SCORE_THRESHOLD).all())

    def test_threshold_selection_uses_validation_and_changes_flags(self) -> None:
        validation = score_kpi_anomalies(self.validation, reference_metrics=self.train, threshold=0.5)
        labels = material_shortfall_labels(self.validation)
        selected = select_threshold(validation["anomaly_score"].to_numpy(), labels)
        self.assertEqual(selected["threshold"], 0.17)
        self.assertEqual(selected["actual_positive_count"], 5)
        self.assertEqual(evaluate_scores(validation["anomaly_score"], labels, threshold=0.0)["predicted_positive_count"], 30)
        self.assertEqual(evaluate_scores(validation["anomaly_score"], labels, threshold=1.0)["predicted_positive_count"], 0)

    def test_statistical_baseline_is_reproducible_and_comparable(self) -> None:
        first = statistical_baseline_scores(self.validation, reference_metrics=self.train)
        second = statistical_baseline_scores(self.validation, reference_metrics=self.train)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (len(self.validation),))
        self.assertTrue(((first >= 0.0) & (first <= 1.0)).all())

    def test_agent_tool_is_allowlisted_advisory_and_scope_filtered(self) -> None:
        registry = build_default_registry()
        self.assertIn("operational_kpi_anomaly_scoring", registry.names)
        self.assertTrue(authorize_intent("Employee", IntentCategory.KPI_ANOMALY).allowed)
        result = ToolExecutor(registry).execute(
            ToolCallRequest(
                tool_name="operational_kpi_anomaly_scoring",
                arguments={"team_scope": "Operations", "metric_names": ["throughput"], "max_results": 3},
                purpose="Review authorized Operations KPI anomaly evidence.",
            ),
            ToolExecutionContext(
                run_id="run-jax",
                user_id="synthetic-operations-owner",
                user_role="Team Lead",
                allowed_teams=("Operations",),
                allowed_access_levels=("internal", "confidential"),
            ),
            request_index=0,
            attempt=1,
        )
        self.assertTrue(result.success)
        self.assertTrue(result.data["advisory_only"])
        self.assertEqual(result.data["model_version"], MODEL_VERSION)
        self.assertLessEqual(len(result.data["scores"]), 3)
        self.assertTrue(all(row["department"] == "Operations" for row in result.data["scores"]))
        self.assertTrue(all(row["metric_name"] == "throughput" for row in result.data["scores"]))

    def test_agent_tool_requires_explicit_scope_for_multiple_departments(self) -> None:
        result = ToolExecutor(build_default_registry()).execute(
            ToolCallRequest(
                tool_name="operational_kpi_anomaly_scoring",
                arguments={},
                purpose="Review KPI anomaly evidence.",
            ),
            ToolExecutionContext(
                run_id="run-jax-scope",
                user_id="synthetic-user",
                user_role="Employee",
                allowed_teams=("Operations", "Finance"),
                allowed_access_levels=("internal",),
            ),
            request_index=0,
            attempt=1,
        )
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, "explicit_scope_required")


if __name__ == "__main__":
    unittest.main()
