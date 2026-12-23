"""SQLite-backed approval queue and single-use execution gate."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal


ApprovalDecision = Literal["approved", "rejected"]
TERMINAL_APPROVALS = frozenset({"approved", "rejected", "cancelled", "expired"})


class ApprovalError(RuntimeError):
    """Base class for fail-closed approval errors."""


class ApprovalNotFound(ApprovalError):
    pass


class ApprovalAuthorizationError(ApprovalError):
    pass


class ApprovalStateError(ApprovalError):
    pass


@dataclass(frozen=True)
class ApprovalRecord:
    approval_id: str
    run_id: str
    requested_action: str
    action_arguments: dict[str, Any]
    reason: str
    risk_level: str
    status: str
    requested_by: str
    reviewed_by: str | None
    review_reason: str | None
    created_at: str
    reviewed_at: str | None
    expires_at: str
    idempotency_key: str
    execution_claimed_at: str | None = None
    execution_completed_at: str | None = None


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def iso_timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)).astimezone(
        timezone.utc
    )


def make_idempotency_key(run_id: str, action_arguments: dict[str, Any], risk_level: str) -> str:
    payload = json.dumps(
        {"run_id": run_id, "action_arguments": action_arguments, "risk_level": risk_level},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _scope_values(arguments: Any) -> set[str]:
    values: set[str] = set()
    if isinstance(arguments, dict):
        for key, value in arguments.items():
            if key in {"team_scope", "department_scope"} and isinstance(value, str):
                values.add(value.strip())
            else:
                values.update(_scope_values(value))
    elif isinstance(arguments, list):
        for value in arguments:
            values.update(_scope_values(value))
    return {value for value in values if value}


def reviewer_is_eligible(
    *,
    reviewer_id: str,
    reviewer_role: str,
    requested_by: str,
    risk_level: str,
    action_arguments: dict[str, Any],
    allowed_teams: tuple[str, ...],
) -> bool:
    """Apply deterministic role, separation-of-duties and scope checks."""

    if not reviewer_id.strip() or reviewer_id == requested_by:
        return False
    if reviewer_role not in {"Team Lead", "Manager"}:
        return False
    if reviewer_role == "Team Lead" and risk_level not in {"R0", "R1"}:
        return False
    if reviewer_role == "Manager" and risk_level == "R3":
        return False
    requested_scopes = _scope_values(action_arguments)
    return not requested_scopes or requested_scopes.issubset(set(allowed_teams))


class SQLiteApprovalStore:
    """Approval repository using the Day 2 ``approvals`` table.

    The connection is expected to be initialized with ``sql/schema.sql`` and is
    kept application-owned.  All terminal transitions are conditional updates,
    so concurrent reviewers and duplicate resumes fail closed.
    """

    def __init__(self, connection: sqlite3.Connection, *, clock=utc_now) -> None:
        self.connection = connection
        self.clock = clock
        self._lock = threading.RLock()

    def _row(self, approval_id: str | None = None, *, idempotency_key: str | None = None) -> ApprovalRecord | None:
        if approval_id is not None:
            row = self.connection.execute(
                "SELECT approval_id, run_id, requested_action, action_arguments, reason, "
                "risk_level, status, requested_by, reviewed_by, review_reason, created_at, "
                "reviewed_at, expires_at, idempotency_key, execution_claimed_at, "
                "execution_completed_at FROM approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
        else:
            row = self.connection.execute(
                "SELECT approval_id, run_id, requested_action, action_arguments, reason, "
                "risk_level, status, requested_by, reviewed_by, review_reason, created_at, "
                "reviewed_at, expires_at, idempotency_key, execution_claimed_at, "
                "execution_completed_at FROM approvals WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
        if row is None:
            return None
        return ApprovalRecord(
            approval_id=row[0],
            run_id=row[1],
            requested_action=row[2],
            action_arguments=json.loads(row[3]),
            reason=row[4],
            risk_level=row[5],
            status=row[6],
            requested_by=row[7],
            reviewed_by=row[8],
            review_reason=row[9],
            created_at=row[10],
            reviewed_at=row[11],
            expires_at=row[12],
            idempotency_key=row[13],
            execution_claimed_at=row[14],
            execution_completed_at=row[15],
        )

    def get(self, approval_id: str) -> ApprovalRecord:
        with self._lock:
            record = self._row(approval_id)
            if record is None:
                raise ApprovalNotFound("approval_not_found")
            return record

    def get_by_idempotency(self, idempotency_key: str) -> ApprovalRecord | None:
        with self._lock:
            return self._row(idempotency_key=idempotency_key)

    def ensure_run(
        self,
        *,
        run_id: str,
        correlation_id: str,
        user_id: str,
        goal: str,
        plan_json: str = "{}",
        status: str = "running",
    ) -> None:
        """Create the parent audit run before an approval FK can be inserted."""

        with self._lock:
            self.connection.execute(
                "INSERT OR IGNORE INTO agent_runs "
                "(run_id, correlation_id, user_id, goal, plan, status, model_name, "
                "prompt_version, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    correlation_id,
                    user_id,
                    goal,
                    plan_json,
                    status,
                    "local-advisory",
                    "workflow-day10-v1",
                    iso_timestamp(self.clock()),
                ),
            )
            self.connection.commit()

    def create_request(
        self,
        *,
        approval_id: str,
        run_id: str,
        requested_action: str,
        action_arguments: dict[str, Any],
        reason: str,
        risk_level: str,
        requested_by: str,
        expires_in: timedelta,
        idempotency_key: str,
    ) -> ApprovalRecord:
        if risk_level not in {"R0", "R1", "R2", "R3"}:
            raise ApprovalStateError("invalid_risk_level")
        if expires_in.total_seconds() <= 0:
            raise ApprovalStateError("approval_expiry_must_be_positive")
        with self._lock:
            existing = self._row(idempotency_key=idempotency_key)
            if existing is not None:
                return existing
            created = self.clock()
            expires = created + expires_in
            try:
                self.connection.execute(
                    "INSERT INTO approvals "
                    "(approval_id, run_id, requested_action, action_arguments, reason, "
                    "risk_level, status, requested_by, created_at, expires_at, idempotency_key) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
                    (
                        approval_id,
                        run_id,
                        requested_action,
                        json.dumps(action_arguments, sort_keys=True, default=str),
                        reason,
                        risk_level,
                        requested_by,
                        iso_timestamp(created),
                        iso_timestamp(expires),
                        idempotency_key,
                    ),
                )
                self.connection.commit()
            except sqlite3.IntegrityError:
                self.connection.rollback()
                existing = self._row(idempotency_key=idempotency_key)
                if existing is not None:
                    return existing
                raise ApprovalStateError("approval_request_not_created")
            return self.get(approval_id)

    def expire_pending(self) -> int:
        now = self.clock()
        with self._lock:
            cursor = self.connection.execute(
                "UPDATE approvals SET status = 'expired', reviewed_by = ?, "
                "review_reason = ?, reviewed_at = ? WHERE status = 'pending' AND expires_at <= ?",
                ("system:expiry", "approval expired", iso_timestamp(now), iso_timestamp(now)),
            )
            self.connection.commit()
            return cursor.rowcount

    def queue(self) -> list[ApprovalRecord]:
        with self._lock:
            self.expire_pending()
            rows = self.connection.execute(
                "SELECT approval_id FROM approvals WHERE status = 'pending' "
                "ORDER BY created_at, approval_id"
            ).fetchall()
            return [self.get(row[0]) for row in rows]

    def decide(
        self,
        approval_id: str,
        *,
        decision: ApprovalDecision,
        reviewer_id: str,
        reviewer_role: str,
        reason: str,
        allowed_teams: tuple[str, ...],
    ) -> ApprovalRecord:
        if not reason.strip():
            raise ApprovalAuthorizationError("review_reason_required")
        with self._lock:
            self.expire_pending()
            current = self.get(approval_id)
            if current.status != "pending":
                raise ApprovalStateError(f"approval_not_pending:{current.status}")
            if not reviewer_is_eligible(
                reviewer_id=reviewer_id,
                reviewer_role=reviewer_role,
                requested_by=current.requested_by,
                risk_level=current.risk_level,
                action_arguments=current.action_arguments,
                allowed_teams=allowed_teams,
            ):
                raise ApprovalAuthorizationError("reviewer_not_eligible")
            now = iso_timestamp(self.clock())
            cursor = self.connection.execute(
                "UPDATE approvals SET status = ?, reviewed_by = ?, review_reason = ?, "
                "reviewed_at = ? WHERE approval_id = ? AND status = 'pending'",
                (decision, reviewer_id, reason.strip(), now, approval_id),
            )
            self.connection.commit()
            if cursor.rowcount != 1:
                raise ApprovalStateError("approval_transition_lost")
            return self.get(approval_id)

    def cancel(
        self,
        approval_id: str,
        *,
        actor_id: str,
        reason: str,
        actor_role: str = "Employee",
        allowed_teams: tuple[str, ...] = (),
    ) -> ApprovalRecord:
        if not reason.strip():
            raise ApprovalStateError("cancellation_reason_required")
        with self._lock:
            self.expire_pending()
            current = self.get(approval_id)
            if current.status != "pending":
                return current
            if actor_id != current.requested_by and not reviewer_is_eligible(
                reviewer_id=actor_id,
                reviewer_role=actor_role,
                requested_by=current.requested_by,
                risk_level=current.risk_level,
                action_arguments=current.action_arguments,
                allowed_teams=allowed_teams,
            ):
                raise ApprovalAuthorizationError("canceller_not_eligible")
            now = iso_timestamp(self.clock())
            self.connection.execute(
                "UPDATE approvals SET status = 'cancelled', reviewed_by = ?, "
                "review_reason = ?, reviewed_at = ? WHERE approval_id = ? AND status = 'pending'",
                (actor_id, reason.strip(), now, approval_id),
            )
            self.connection.commit()
            return self.get(approval_id)

    def claim_for_execution(self, approval_id: str) -> ApprovalRecord:
        """Atomically consume an approved gate exactly once."""

        with self._lock:
            now = self.clock()
            current = self.get(approval_id)
            if current.status != "approved":
                raise ApprovalStateError(f"approval_not_approved:{current.status}")
            if parse_timestamp(current.expires_at) <= now:
                self.connection.execute(
                    "UPDATE approvals SET status = 'expired', reviewed_by = ?, "
                    "review_reason = ?, reviewed_at = ? WHERE approval_id = ? AND status = 'approved'",
                    (
                        "system:expiry",
                        "approval expired before execution",
                        iso_timestamp(now),
                        approval_id,
                    ),
                )
                self.connection.commit()
                raise ApprovalStateError("approval_expired")
            if current.execution_claimed_at is not None:
                raise ApprovalStateError("duplicate_execution")
            cursor = self.connection.execute(
                "UPDATE approvals SET execution_claimed_at = ? WHERE approval_id = ? "
                "AND status = 'approved' AND execution_claimed_at IS NULL",
                (iso_timestamp(now), approval_id),
            )
            self.connection.commit()
            if cursor.rowcount != 1:
                raise ApprovalStateError("duplicate_execution")
            return self.get(approval_id)

    def mark_execution_completed(self, approval_id: str) -> ApprovalRecord:
        with self._lock:
            current = self.get(approval_id)
            if current.execution_claimed_at is None:
                raise ApprovalStateError("execution_not_claimed")
            self.connection.execute(
                "UPDATE approvals SET execution_completed_at = ? WHERE approval_id = ?",
                (iso_timestamp(self.clock()), approval_id),
            )
            self.connection.commit()
            return self.get(approval_id)

    def update_run_status(self, run_id: str, status: str) -> None:
        if status not in {"queued", "running", "waiting_approval", "completed", "failed", "cancelled", "expired"}:
            raise ApprovalStateError("invalid_run_status")
        with self._lock:
            self.connection.execute("UPDATE agent_runs SET status = ? WHERE run_id = ?", (status, run_id))
            self.connection.commit()
