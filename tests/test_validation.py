from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.cleaning import (  # noqa: E402
    detect_duplicates,
    detect_invalid_priorities,
    detect_invalid_statuses,
    prepare_dataset,
    validate_access_levels,
    validate_freshness_timestamp,
    validate_referential_integrity,
    validate_risk_scores,
)
from data.generate import generate_all_datasets  # noqa: E402
from data.loaders import DataScopeError, filter_authorized_records  # noqa: E402
from data.validation import validate_dates  # noqa: E402


class ValidationTests(unittest.TestCase):
    def test_invalid_status_priority_access_and_risk_are_detected(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "task_id": "task-1",
                    "status": "unknown",
                    "priority": "urgent",
                    "access_level": "top_secret",
                    "risk_score": 1.5,
                }
            ]
        )
        codes = {
            issue.code
            for issue in detect_invalid_statuses(frame)
            + detect_invalid_priorities(frame)
            + validate_access_levels(frame)
            + validate_risk_scores(frame)
        }
        self.assertEqual(
            codes,
            {"invalid_status", "invalid_priority", "invalid_access_level", "risk_score_out_of_range"},
        )

    def test_duplicate_and_broken_reference_are_detected_without_dropping_rows(self) -> None:
        parent = pd.DataFrame({"run_id": ["run-1"]})
        child = pd.DataFrame({"run_id": ["run-1", "missing-run"]})
        self.assertEqual(
            validate_referential_integrity(
                child,
                child_key="run_id",
                parent_frame=parent,
                parent_key="run_id",
            )[0].code,
            "broken_reference",
        )
        duplicates = detect_duplicates(pd.DataFrame({"id": ["a", "a", "b"]}), subset=["id"])
        self.assertEqual(len(duplicates), 2)

    def test_freshness_detects_stale_and_future_values(self) -> None:
        frame = pd.DataFrame(
            {
                "updated_at": ["2026-01-01T00:00:00Z", "2026-12-19T00:00:00Z"],
            }
        )
        issues = validate_freshness_timestamp(
            frame,
            as_of=pd.Timestamp("2026-12-18", tz="UTC"),
            max_age_days=90,
        )
        self.assertEqual({issue.code for issue in issues}, {"stale_freshness", "future_freshness"})

    def test_invalid_date_is_detected(self) -> None:
        issues = validate_dates(pd.DataFrame({"created_at": ["not-a-date"]}), date_columns=("created_at",))
        self.assertEqual(issues[0].code, "invalid_date")

    def test_authorized_scope_allows_internal_but_excludes_restricted(self) -> None:
        knowledge = generate_all_datasets(seed=77)["knowledge"]
        authorized = filter_authorized_records(knowledge, allowed_access_levels={"public", "internal"})
        self.assertGreater(len(authorized), 0)
        self.assertNotIn("restricted", set(authorized["access_level"]))
        restricted = filter_authorized_records(knowledge, allowed_access_levels={"restricted"})
        self.assertGreater(len(restricted), 0)
        with self.assertRaises(DataScopeError):
            filter_authorized_records(knowledge, allowed_access_levels={"invalid"})

    def test_missing_owner_and_invalid_access_make_dataset_invalid(self) -> None:
        knowledge = generate_all_datasets(seed=3)["knowledge"].copy()
        knowledge.loc[0, "owner"] = ""
        knowledge.loc[1, "access_level"] = "invalid"
        prepared = prepare_dataset(
            knowledge,
            dataset_name="knowledge",
            as_of=pd.Timestamp("2026-12-18", tz="UTC"),
        )
        self.assertFalse(prepared.report.is_valid)
        codes = {issue.code for issue in prepared.report.issues}
        self.assertIn("missing_value", codes)
        self.assertIn("missing_ownership", codes)
        self.assertIn("invalid_access_level", codes)


if __name__ == "__main__":
    unittest.main()
