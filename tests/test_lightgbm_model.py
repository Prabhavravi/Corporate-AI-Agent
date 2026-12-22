from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.executor import ToolExecutionContext, ToolExecutor, build_default_registry  # noqa: E402
from llm.schemas import ToolCallRequest  # noqa: E402
from models.lightgbm_model import (  # noqa: E402
    DEFAULT_AS_OF,
    ModelArtifactError,
    LightGBMTaskPriorityScorer,
    build_task_features,
)
from scripts.train_lightgbm import train_pipeline  # noqa: E402


class LightGBMTaskPriorityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "synthetic" / "operational_tasks.csv")
        cls.temp_dir = tempfile.TemporaryDirectory()
        root = Path(cls.temp_dir.name)
        result = train_pipeline(
            cls.tasks,
            as_of=DEFAULT_AS_OF,
            artifact_path=root / "model.txt",
            model_config_path=root / "model_config.json",
            evaluation_path=root / "evaluation.json",
            importance_path=root / "importance.csv",
            feature_definitions_path=root / "features.json",
            config_report_path=root / "config_report.json",
        )
        cls.training_result = result
        cls.scorer = LightGBMTaskPriorityScorer(
            model_path=root / "model.txt",
            config_path=root / "model_config.json",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp_dir.cleanup()

    def test_model_loads_and_exposes_feature_importance(self) -> None:
        self.assertEqual(self.scorer.model_version, "task-priority-lightgbm-v1")
        importance = self.scorer.feature_importance()
        self.assertGreater(len(importance), 0)
        self.assertIn("feature", importance[0])
        self.assertIn("gain", importance[0])

    def test_feature_engineering_excludes_the_priority_target(self) -> None:
        features = build_task_features(self.tasks, as_of=DEFAULT_AS_OF)
        self.assertNotIn("priority", features.columns)
        self.assertIn("days_until_due", features.columns)
        self.assertIn("team_workload", features.columns)
        self.assertIn("team_completion_rate", features.columns)

    def test_missing_features_and_invalid_values_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "risk_score"):
            self.scorer.score(self.tasks.drop(columns=["risk_score"]))

        invalid_status = self.tasks.copy()
        invalid_status.loc[0, "status"] = "delete_records"
        with self.assertRaisesRegex(ValueError, "status"):
            self.scorer.score(invalid_status)

        invalid_risk = self.tasks.copy()
        invalid_risk.loc[0, "risk_score"] = 1.5
        with self.assertRaisesRegex(ValueError, "risk_score"):
            self.scorer.score(invalid_risk)

        invalid_date = self.tasks.copy()
        invalid_date.loc[0, "due_date"] = "not-a-date"
        with self.assertRaisesRegex(ValueError, "due_date"):
            self.scorer.score(invalid_date)

    def test_scores_are_reproducible_and_in_documented_range(self) -> None:
        first = self.scorer.score(self.tasks, as_of=DEFAULT_AS_OF)
        second = self.scorer.score(self.tasks, as_of=DEFAULT_AS_OF)
        pd.testing.assert_frame_equal(first, second)
        self.assertTrue(first["priority_score"].between(0.0, 1.0, inclusive="both").all())
        self.assertTrue(first["confidence"].between(0.0, 1.0, inclusive="both").all())
        self.assertEqual(len(first), len(self.tasks))

        # Inference does not require the current priority label to be present.
        unlabeled = self.scorer.score(self.tasks.drop(columns=["priority"]))
        self.assertEqual(len(unlabeled), len(self.tasks))
        self.assertNotIn("existing_priority", unlabeled.columns)

    def test_training_report_contains_real_model_and_baseline_metrics(self) -> None:
        evaluation = self.training_result["evaluation"]
        self.assertEqual(evaluation["target"], "priority")
        self.assertIn("test", evaluation["model"])
        self.assertIn("majority_baseline_test", evaluation)
        self.assertIn("accuracy", evaluation["model"]["test"])

    def test_agent_tool_uses_model_and_remains_advisory(self) -> None:
        registry = build_default_registry(priority_scorer=self.scorer)
        executor = ToolExecutor(registry)
        result = executor.execute(
            ToolCallRequest(
                tool_name="task_priority_scoring",
                arguments={"team_scope": "Operations", "task_ids": ["task-03-001"]},
                purpose="Recommend an advisory ordering for scoped operational work.",
            ),
            ToolExecutionContext(
                run_id="run-lightgbm",
                user_id="synthetic-operations-owner",
                user_role="Team Lead",
                allowed_teams=("Operations",),
                allowed_access_levels=("internal", "confidential"),
                as_of_date=DEFAULT_AS_OF.isoformat(),
            ),
            request_index=0,
            attempt=1,
        )
        self.assertTrue(result.success)
        self.assertTrue(result.data["advisory_only"])
        self.assertEqual(result.data["target"], "priority")
        self.assertEqual(len(result.data["scores"]), 1)
        self.assertTrue(result.data["feature_importance"])

    def test_missing_artifact_is_not_replaced_or_silently_fabricated(self) -> None:
        scorer = LightGBMTaskPriorityScorer(
            model_path=Path(self.temp_dir.name) / "missing.txt",
            config_path=Path(self.temp_dir.name) / "missing.json",
        )
        with self.assertRaises(ModelArtifactError):
            scorer.score(self.tasks.head(1))


if __name__ == "__main__":
    unittest.main()
