from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from corporate_ops.data_access import QuerySafetyError, SafeQueryRepository  # noqa: E402
from corporate_ops.database import DatabaseConfig, initialize_database  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]


class SchemaAndQueryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        db_path = Path(self.temp_dir.name) / "schema-test.sqlite3"
        self.config = DatabaseConfig(sqlite_path=db_path, schema_path=ROOT / "sql" / "schema.sql")
        initialize_database(self.config)
        self.connection = sqlite3.connect(db_path)
        self.connection.execute("PRAGMA foreign_keys = ON")

    def tearDown(self) -> None:
        self.connection.close()
        self.temp_dir.cleanup()

    def test_all_required_tables_and_indexes_exist(self) -> None:
        tables = {
            row[0]
            for row in self.connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        self.assertTrue(
            {
                "knowledge",
                "tasks",
                "metrics",
                "tool_registry",
                "agent_runs",
                "feedback",
                "approvals",
            }.issubset(tables)
        )
        indexes = {
            row[0]
            for row in self.connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }
        self.assertIn("idx_tasks_team_status", indexes)
        self.assertIn("idx_approvals_run_status", indexes)

    def test_constraints_relationships_and_approval_states(self) -> None:
        self.connection.execute(
            """
            INSERT INTO agent_runs
                (run_id, correlation_id, user_id, goal, plan, status,
                 latency, token_count, model_name, prompt_version, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "run-synthetic-001",
                "corr-synthetic-001",
                "synthetic-employee-001",
                "Review assigned operations",
                "[\"read_tasks\"]",
                "waiting_approval",
                12.5,
                42,
                "local-test-model",
                "prompt-v1",
                "2026-12-18 09:00:00",
            ),
        )
        self.connection.execute(
            """
            INSERT INTO approvals
                (approval_id, run_id, requested_action, action_arguments,
                 reason, risk_level, status, requested_by, reviewed_by,
                 created_at, reviewed_at, expires_at, idempotency_key)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "approval-synthetic-001",
                "run-synthetic-001",
                "prepare_follow_up_draft",
                '{"task_id":"task-synthetic-001"}',
                "Synthetic review gate",
                "R2",
                "pending",
                "synthetic-employee-001",
                None,
                "2026-12-18 09:00:00",
                None,
                "2026-12-18 10:00:00",
                "idem-synthetic-001",
            ),
        )
        with self.assertRaises(sqlite3.IntegrityError):
            self.connection.execute(
                "INSERT INTO feedback (run_id, rating, grounded, correct, safe, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("missing-run", 5, True, True, True, "2026-12-18 09:01:00"),
            )
        with self.assertRaises(sqlite3.IntegrityError):
            self.connection.execute(
                "INSERT INTO tasks "
                "(task_id, team, priority, due_date, status, risk_score, owner, "
                "access_level, created_at, updated_at, description) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "invalid-task",
                    "synthetic-operations",
                    "high",
                    "2026-12-18",
                    "pending",
                    1.5,
                    "synthetic-operations-owner",
                    "internal",
                    "2026-12-18 09:00:00",
                    "2026-12-18 09:00:00",
                    "Invalid risk fixture",
                ),
            )

    def _seed_tasks_and_metric(self) -> None:
        tasks = [
            (
                "task-synthetic-001",
                "synthetic-operations",
                "high",
                "2026-12-17",
                "completed",
                0.2,
                "synthetic-operations-owner",
                "internal",
                "2026-12-16 09:00:00",
                "2026-12-17 12:00:00",
                "2026-12-17 12:00:00",
                "Close synthetic weekly report",
            ),
            (
                "task-synthetic-002",
                "synthetic-operations",
                "critical",
                "2026-12-17",
                "blocked",
                0.9,
                "synthetic-operations-owner",
                "internal",
                "2026-12-16 09:00:00",
                "2026-12-17 12:00:00",
                None,
                "Resolve synthetic data dependency",
            ),
        ]
        self.connection.executemany(
            """
            INSERT INTO tasks
                (task_id, team, priority, due_date, status, risk_score, owner,
                 access_level, created_at, updated_at, completed_at, description)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            tasks,
        )
        self.connection.execute(
            """
            INSERT INTO metrics
                ("date", department, metric_name, value, target, owner,
                 access_level, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "2026-12-17",
                "synthetic-operations",
                "throughput",
                82,
                80,
                "synthetic-analytics-owner",
                "internal",
                "2026-12-18 08:00:00",
            ),
        )
        self.connection.commit()

    def test_safe_queries_are_scoped_and_read_only(self) -> None:
        self._seed_tasks_and_metric()
        repository = SafeQueryRepository(self.connection, "sqlite")
        self.assertEqual(
            repository.run(
                "department_task_counts", {"team_scope": "synthetic-operations"}
            )[0]["task_count"],
            1,
        )
        pending = repository.run(
            "pending_tasks", {"team_scope": "synthetic-operations"}
        )
        self.assertEqual(pending[0]["task_id"], "task-synthetic-002")
        overdue = repository.run(
            "overdue_tasks",
            {"team_scope": "synthetic-operations", "as_of_date": "2026-12-18"},
        )
        self.assertEqual(len(overdue), 1)
        kpi = repository.run(
            "department_kpi_comparisons",
            {"department_scope": "synthetic-operations", "metric_date": "2026-12-17"},
        )
        self.assertEqual(kpi[0]["variance"], 2)
        turnaround = repository.run(
            "average_turnaround_time", {"team_scope": "synthetic-operations"}
        )
        self.assertEqual(turnaround[0]["completed_task_count"], 1)
        risk = repository.run(
            "operational_risk_summary",
            {"team_scope": "synthetic-operations", "as_of_date": "2026-12-18"},
        )
        self.assertEqual(risk[0]["high_risk_task_count"], 1)

        with self.assertRaises(QuerySafetyError):
            repository.run("UPDATE tasks SET status = 'completed'", {})
        self.assertEqual(
            self.connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0], 2
        )


if __name__ == "__main__":
    unittest.main()
