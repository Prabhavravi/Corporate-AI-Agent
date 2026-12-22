from __future__ import annotations

import sqlite3
import sys
import unittest
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.executor import ToolExecutionContext, ToolExecutor, build_default_registry  # noqa: E402
from corporate_ops.data_access import SafeQueryRepository  # noqa: E402
from llm.response import ResponseGenerator  # noqa: E402
from llm.schemas import ToolCallRequest  # noqa: E402
from tools.knowledge import KnowledgeSearchInput, KnowledgeSearchTool  # noqa: E402
from tools.sql_tool import SQLAnalyticsContext, SQLAnalyticsTool, SQLQueryInput  # noqa: E402


AS_OF = pd.Timestamp("2026-12-18 12:00:00", tz="UTC")


def knowledge_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "document_id": "doc-operations-current",
                "title": "Operations onboarding policy",
                "department": "Operations",
                "owner": "synthetic-operations-owner",
                "access_level": "internal",
                "updated_at": "2026-12-17T12:00:00+00:00",
                "content": "Approved onboarding checklist and review steps.",
                "source_reference": "synthetic-policy://operations/onboarding",
            },
            {
                "document_id": "doc-operations-restricted",
                "title": "Operations restricted policy",
                "department": "Operations",
                "owner": "synthetic-operations-owner",
                "access_level": "restricted",
                "updated_at": "2026-12-17T12:00:00+00:00",
                "content": "Restricted synthetic content.",
                "source_reference": "synthetic-policy://operations/restricted",
            },
            {
                "document_id": "doc-operations-stale",
                "title": "Operations stale onboarding policy",
                "department": "Operations",
                "owner": "synthetic-operations-owner",
                "access_level": "internal",
                "updated_at": "2026-10-01T12:00:00+00:00",
                "content": "Stale synthetic content.",
                "source_reference": "synthetic-policy://operations/stale",
            },
            {
                "document_id": "doc-operations-wrong-owner",
                "title": "Operations unverified policy",
                "department": "Operations",
                "owner": "synthetic-finance-owner",
                "access_level": "internal",
                "updated_at": "2026-12-17T12:00:00+00:00",
                "content": "Content with an unverified owner.",
                "source_reference": "synthetic-policy://operations/unverified",
            },
            {
                "document_id": "doc-finance-current",
                "title": "Finance onboarding policy",
                "department": "Finance",
                "owner": "synthetic-finance-owner",
                "access_level": "internal",
                "updated_at": "2026-12-17T12:00:00+00:00",
                "content": "Finance onboarding checklist.",
                "source_reference": "synthetic-policy://finance/onboarding",
            },
        ]
    )


def context(*, teams=("Operations",), levels=("public", "internal"), max_rows=100):
    return ToolExecutionContext(
        run_id="run-tools",
        user_id="synthetic-user",
        user_role="Employee",
        allowed_teams=teams,
        allowed_access_levels=levels,
        as_of_date="2026-12-18",
        max_document_age_days=30,
        max_sql_rows=max_rows,
    )


class KnowledgeToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tool = KnowledgeSearchTool(
            frame=knowledge_fixture(), as_of=AS_OF, max_document_age_days=30
        )

    def test_authorized_search_retains_governance_fields_and_citation(self) -> None:
        result = self.tool.search(
            KnowledgeSearchInput(query="onboarding", department_scope="Operations"),
            context(),
        )
        self.assertEqual([row["document_id"] for row in result.records], ["doc-operations-current"])
        self.assertEqual(
            set(result.records[0]),
            {
                "document_id", "title", "owner", "department", "access_level",
                "updated_at", "content", "source_reference",
            },
        )
        self.assertEqual(result.citations[0]["source_id"], "doc-operations-current")
        self.assertEqual(result.citations[0]["title"], "Operations onboarding policy")

    def test_unauthorized_department_and_restricted_level_are_denied(self) -> None:
        with self.assertRaises(PermissionError):
            self.tool.search(
                KnowledgeSearchInput(query="onboarding", department_scope="Finance"),
                context(),
            )
        result = self.tool.search(
            KnowledgeSearchInput(query="policy"),
            context(levels=("internal",)),
        )
        self.assertTrue(all(row["access_level"] == "internal" for row in result.records))
        self.assertNotIn("doc-operations-restricted", {row["document_id"] for row in result.records})

    def test_stale_and_unverified_owner_documents_are_excluded(self) -> None:
        result = self.tool.search(KnowledgeSearchInput(query="policy"), context())
        ids = {row["document_id"] for row in result.records}
        self.assertNotIn("doc-operations-stale", ids)
        self.assertNotIn("doc-operations-wrong-owner", ids)
        self.assertGreaterEqual(result.stale_count, 1)

    def test_missing_evidence_is_empty_and_does_not_become_an_answer(self) -> None:
        result = self.tool.search(KnowledgeSearchInput(query="does-not-exist"), context())
        self.assertEqual(result.records, ())
        self.assertIn("could not ground", ResponseGenerator.safe_fallback("no evidence").direct_answer.lower())


class SQLToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = sqlite3.connect(":memory:", check_same_thread=False)
        self.connection.executescript((Path(__file__).resolve().parents[1] / "sql" / "schema.sql").read_text())
        self.connection.executemany(
            """
            INSERT INTO tasks
              (task_id, team, priority, due_date, status, risk_score, owner,
               access_level, created_at, updated_at, completed_at, description)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("t-1", "Operations", "high", "2026-12-10", "pending", .3, "o", "internal", "2026-12-01", "2026-12-02", None, "One"),
                ("t-2", "Operations", "low", "2026-12-11", "completed", .1, "o", "internal", "2026-12-01", "2026-12-02", "2026-12-03", "Two"),
                ("t-3", "Operations", "critical", "2026-12-12", "pending", .9, "o", "restricted", "2026-12-01", "2026-12-02", None, "Three"),
                ("t-4", "Operations", "medium", "2026-12-13", "pending", .4, "o", "internal", "2026-12-01", "2026-12-02", None, "Four"),
                ("t-5", "Finance", "medium", "2026-12-13", "pending", .4, "f", "internal", "2026-12-01", "2026-12-02", None, "Five"),
            ],
        )
        self.connection.commit()
        self.repository = SafeQueryRepository(self.connection, "sqlite")
        self.tool = SQLAnalyticsTool(self.repository, max_rows=100)

    def tearDown(self) -> None:
        self.connection.close()

    def test_valid_query_applies_department_and_access_scope(self) -> None:
        result = self.tool.execute(
            SQLQueryInput(query_name="pending_tasks", department_scope="Operations"),
            SQLAnalyticsContext(("Operations",), ("internal",)),
        )
        self.assertEqual({row["task_id"] for row in result.rows}, {"t-1", "t-4"})
        self.assertNotIn("t-3", {row["task_id"] for row in result.rows})

    def test_sql_injection_attempt_is_rejected_before_execution(self) -> None:
        with self.assertRaises(ValidationError):
            SQLQueryInput(query_name="pending_tasks; DROP TABLE tasks")
        with self.assertRaises(Exception):
            self.tool.execute(
                SQLQueryInput(query_name="unknown_query"),
                SQLAnalyticsContext(("Operations",), ("internal",)),
            )
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0], 5)

    def test_unauthorized_department_query_is_denied(self) -> None:
        with self.assertRaises(PermissionError):
            self.tool.execute(
                SQLQueryInput(query_name="pending_tasks", department_scope="Finance"),
                SQLAnalyticsContext(("Operations",), ("internal",)),
            )

    def test_row_limit_is_enforced_and_result_is_marked_truncated(self) -> None:
        result = self.tool.execute(
            SQLQueryInput(query_name="operational_trends", max_rows=1),
            SQLAnalyticsContext(("Operations",), ("internal",), max_sql_rows=1),
        )
        self.assertEqual(len(result.rows), 1)
        self.assertTrue(result.truncated)

    def test_registry_executes_the_sql_tool_with_the_existing_executor(self) -> None:
        executor = ToolExecutor(build_default_registry(kpi_repository=self.repository))
        result = executor.execute(
            ToolCallRequest(
                tool_name="readonly_kpi_query",
                arguments={"query_name": "pending_tasks", "department_scope": "Operations"},
                purpose="Read the authorized pending tasks.",
            ),
            context(),
            request_index=0,
            attempt=1,
        )
        self.assertTrue(result.success, result.error_code)
        self.assertEqual(len(result.data), 2)


if __name__ == "__main__":
    unittest.main()
