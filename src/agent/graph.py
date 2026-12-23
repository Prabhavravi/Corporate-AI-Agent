"""Planner-executor-verifier LangGraph workflow with bounded recovery."""

from __future__ import annotations

from collections.abc import Callable, Iterable
#Used for specifying type hints while defining something. Iterable represents any object who's memebers can be returned one at a time in a loop and callable represents any object which can be called like a function or something
#We need type hints in such agentic AI applications so that the function takes the right kinds of data types as input and output so that no error arises

from typing import Any, Literal
#Any tells the type checker to let any kind of data type to pass though
#Literal tells the type checker to let only one or more exact,hardcoded values to pass through rather than broader terms like str or int. Eg: data: Literal["read","Write"] instead of data: str

from uuid import uuid4
#returns a UUID object which is converted to a string or hex value which is used for databases, filenames, or session ID's. Its a 128-bit value

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
#Stategraph is used to build the step-by-step agentic ai workflow using nodes,edges etc

from llm.response import ResponseGenerator
#imports the class called ResponseGenerator in a file called response in llm folder in project directory

from llm.schemas import EvidenceContext, EvidenceSufficiency, SourceCitation
#same as the previous import, just importing classes from various files

from .executor import ToolExecutionContext, ToolExecutor, build_default_registry
from .approvals import (
    ApprovalStateError,
    SQLiteApprovalStore,
    make_idempotency_key,
)
from .checkpoint import SQLiteCheckpointSaver
from .planner import AgentPlanner, PlannerProtocol
from .policies import authorize_intent
from .review import review_plan
from .state import AgentState, AuditEvent, initial_state as make_initial_state
#same as the previous import, just importing classes from various files


Callback = Callable[[AuditEvent], None]
#I DON'T UNDERSTAND THIS YET


def _bounded(state: AgentState) -> bool:
    return state.get("workflow_iterations", 0) >= state.get("max_workflow_iterations", 40)
#This checks whether the workflow has reached its maximum allowed number of iterations. This is to avoid infinite agent loops

def _event(state: AgentState, event_type: str, *, outcome: str = "", **extra: str) -> AuditEvent:
    event: AuditEvent = {
        "event_type": event_type,
        "run_id": state["run_id"],
        "correlation_id": state.get("correlation_id", state["run_id"]),
        "policy_version": "day10-v1",
        "user_id": state["user_id"],
        "user_role": state["user_role"],
        "execution_status": state.get("execution_status", "received"),
    }
    if outcome:
        event["outcome"] = outcome
    event.update(extra)
    return event


class CorporateOperationsAgent:
    """Compiled graph plus injectable planner, executor, and response model."""

    def __init__(
        self,
        *,
        planner: PlannerProtocol | None = None,
        executor: ToolExecutor | None = None,
        response_generator: ResponseGenerator | None = None,
        callbacks: Iterable[Callback] = (),
        approval_store: SQLiteApprovalStore | None = None,
        checkpointer: Any | None = None,
        approval_ttl_seconds: int = 900,
    ) -> None:
        self.planner = planner or AgentPlanner()
        self.executor = executor or ToolExecutor(build_default_registry())
        self.response_generator = response_generator or ResponseGenerator()
        self.callbacks = tuple(callbacks)
        self.approval_store = approval_store
        self.checkpointer = checkpointer or (
            SQLiteCheckpointSaver(approval_store.connection) if approval_store else None
        )
        self.approval_ttl_seconds = approval_ttl_seconds
        self.graph = build_agent_graph(
            planner=self.planner,
            executor=self.executor,
            response_generator=self.response_generator,
            callbacks=self.callbacks,
            approval_store=self.approval_store,
            checkpointer=self.checkpointer,
            approval_ttl_seconds=self.approval_ttl_seconds,
        )

    def invoke(self, state: AgentState, *, recursion_limit: int | None = None) -> AgentState:
        limit = recursion_limit or state.get("max_workflow_iterations", 40) * 2
        if self.approval_store is not None:
            self.approval_store.ensure_run(
                run_id=state["run_id"],
                correlation_id=state.get("correlation_id", state["run_id"]),
                user_id=state["user_id"],
                goal=state["user_goal"],
            )
            config = {
                "recursion_limit": limit,
                "configurable": {"thread_id": state["run_id"]},
            }
        else:
            config = {"recursion_limit": limit}
        return self.graph.invoke(state, config=config)

    def resume(self, run_id: str, *, value: Any = "resume") -> AgentState:
        """Resume only the checkpoint for ``run_id`` after an external decision."""

        if self.checkpointer is None:
            raise RuntimeError("checkpointing_not_configured")
        return self.graph.invoke(
            Command(resume=value),
            config={"configurable": {"thread_id": run_id}},
        )

    def approve_and_resume(
        self,
        approval_id: str,
        *,
        reviewer_id: str,
        reviewer_role: str,
        reason: str,
        allowed_teams: tuple[str, ...],
        value: Any = "approved",
    ) -> AgentState:
        if self.approval_store is None:
            raise RuntimeError("approval_store_not_configured")
        record = self.approval_store.get(approval_id)
        self.approval_store.decide(
            approval_id,
            decision="approved",
            reviewer_id=reviewer_id,
            reviewer_role=reviewer_role,
            reason=reason,
            allowed_teams=allowed_teams,
        )
        return self.resume(record.run_id, value=value)

    def reject_and_resume(
        self,
        approval_id: str,
        *,
        reviewer_id: str,
        reviewer_role: str,
        reason: str,
        allowed_teams: tuple[str, ...],
        value: Any = "rejected",
    ) -> AgentState:
        if self.approval_store is None:
            raise RuntimeError("approval_store_not_configured")
        record = self.approval_store.get(approval_id)
        self.approval_store.decide(
            approval_id,
            decision="rejected",
            reviewer_id=reviewer_id,
            reviewer_role=reviewer_role,
            reason=reason,
            allowed_teams=allowed_teams,
        )
        return self.resume(record.run_id, value=value)

    def cancel_and_resume(self, approval_id: str, *, actor_id: str, reason: str) -> AgentState:
        if self.approval_store is None:
            raise RuntimeError("approval_store_not_configured")
        record = self.approval_store.cancel(approval_id, actor_id=actor_id, reason=reason)
        return self.resume(record.run_id, value="cancelled")


def _record(state: AgentState, event: AuditEvent, callbacks: tuple[Callback, ...]) -> dict[str, Any]:
    for callback in callbacks:
        callback(event)
    return {"audit_events": [*state.get("audit_events", []), event]}


def build_agent_graph(
    *,
    planner: PlannerProtocol | None = None,
    executor: ToolExecutor | None = None,
    response_generator: ResponseGenerator | None = None,
    callbacks: Iterable[Callback] = (),
    approval_store: SQLiteApprovalStore | None = None,
    checkpointer: Any | None = None,
    approval_ttl_seconds: int = 900,
):
    """Compile the explicit workflow graph used by the service layer."""

    planner = planner or AgentPlanner()
    executor = executor or ToolExecutor(build_default_registry())
    response_generator = response_generator or ResponseGenerator()
    callback_tuple = tuple(callbacks)

    def bump(state: AgentState) -> int:
        return state.get("workflow_iterations", 0) + 1

    def interpret_goal(state: AgentState) -> dict[str, Any]:
        if _bounded(state):
            return {"execution_status": "failed", "error_history": [*state.get("error_history", []), "workflow_iteration_limit"]}
        if state.get("cancellation_requested"):
            return {"execution_status": "cancelled", "workflow_iterations": bump(state)}
        intent = planner.interpret_goal(state["user_goal"])
        event = _event(state, "goal_interpreted", outcome=intent.category.value)
        return {
            "intent": intent,
            "execution_status": "interpreted",
            "workflow_iterations": bump(state),
            **_record(state, event, callback_tuple),
        }

    def check_permissions(state: AgentState) -> dict[str, Any]:
        decision = authorize_intent(state["user_role"], state.get("intent").category if state.get("intent") else None)
        status = "authorized" if decision.allowed else "unauthorized"
        event = _event(state, "authorization_checked", outcome=decision.reason_code)
        return {
            "authorization_decision": "allowed" if decision.allowed else "denied",
            "execution_status": status,
            "workflow_iterations": bump(state),
            **_record(state, event, callback_tuple),
        }

    def create_plan(state: AgentState) -> dict[str, Any]:
        if _bounded(state):
            return {"execution_status": "failed", "error_history": [*state.get("error_history", []), "workflow_iteration_limit"]}
        intent = state.get("intent")
        if intent is None:
            return {"execution_status": "failed", "error_history": [*state.get("error_history", []), "missing_intent"]}
        plan = planner.create_plan(state["user_goal"], intent)
        event = _event(state, "plan_created", outcome="proposed")
        return {
            "execution_plan": plan,
            "execution_status": "planning",
            "workflow_iterations": bump(state),
            **_record(state, event, callback_tuple),
        }

    def validate_plan(state: AgentState) -> dict[str, Any]:
        plan = state.get("execution_plan")
        if plan is None:
            return {
                "plan_valid": False,
                "execution_status": "plan_invalid",
                "recovery_target": "replan",
                "error_history": [*state.get("error_history", []), "missing_plan"],
                "workflow_iterations": bump(state),
            }
        try:
            planner.validate_plan(plan)
            review = review_plan(
                user_role=state["user_role"],
                plan=plan,
                registry=executor.registry,
                allowed_teams=state.get("allowed_teams", ()),
                allowed_access_levels=state.get("allowed_access_levels", ()),
                expected_intent=(state.get("intent").category.value if state.get("intent") else None),
            )
            if not review.allowed:
                raise ValueError(review.reason_code)
        except Exception as exc:
            event = _event(state, "plan_validated", outcome="rejected")
            return {
                "plan_valid": False,
                "execution_status": "plan_invalid",
                "recovery_target": "replan",
                "error_history": [
                    *state.get("error_history", []),
                    f"plan_validation_failed:{str(exc) or 'policy'}",
                ],
                "workflow_iterations": bump(state),
                **_record(state, event, callback_tuple),
            }
        event = _event(state, "plan_validated", outcome="accepted")
        return {
            "plan_valid": True,
            "tool_requests": list(plan.required_tools),
            "risk_level": review.risk.effective_risk_level,
            "risk_class": review.risk.risk_class,
            "approval_required": review.risk.approval_required,
            "execution_status": "authorized",
            "workflow_iterations": bump(state),
            **_record(state, event, callback_tuple),
        }

    def select_tool(state: AgentState) -> dict[str, Any]:
        if state.get("cancellation_requested"):
            return {"execution_status": "cancelled", "workflow_iterations": bump(state)}
        requests = state.get("tool_requests", [])
        index = state.get("next_tool_index", 0)
        if index >= len(requests):
            return {"execution_status": "tool_succeeded", "workflow_iterations": bump(state)}
        if len(state.get("tool_results", [])) >= state.get("max_tool_calls", 8):
            return {
                "execution_status": "failed",
                "error_history": [*state.get("error_history", []), "tool_call_limit"],
                "recovery_target": "none",
                "workflow_iterations": bump(state),
            }
        event = _event(state, "tool_selected", outcome=requests[index].tool_name, tool_name=requests[index].tool_name)
        return {
            "current_step": index,
            "execution_status": "tool_selected",
            "workflow_iterations": bump(state),
            **_record(state, event, callback_tuple),
        }

    def execute_tool(state: AgentState) -> dict[str, Any]:
        index = state.get("current_step", -1)
        requests = state.get("tool_requests", [])
        if index < 0 or index >= len(requests):
            return {"execution_status": "failed", "error_history": [*state.get("error_history", []), "missing_tool_request"], "workflow_iterations": bump(state)}
        context = ToolExecutionContext(
            run_id=state["run_id"],
            user_id=state["user_id"],
            user_role=state["user_role"],
            allowed_teams=state.get("allowed_teams", ()),
            allowed_access_levels=state.get("allowed_access_levels", ()),
            cancellation_requested=state.get("cancellation_requested", False),
        )
        prior_attempts = [r for r in state.get("tool_results", []) if r.get("request_index") == index]
        result = executor.execute(requests[index], context, request_index=index, attempt=len(prior_attempts) + 1)
        event = _event(state, "tool_executed", outcome="success" if result.success else (result.error_code or "failed"), tool_name=requests[index].tool_name)
        return {
            "execution_status": "tool_succeeded" if result.success else "failed",
            "tool_results": [*state.get("tool_results", []), result.as_state(request_index=index, attempt=len(prior_attempts) + 1)],
            "workflow_iterations": bump(state),
            **_record(state, event, callback_tuple),
        }

    def observe_result(state: AgentState) -> dict[str, Any]:
        results = state.get("tool_results", [])
        latest = results[-1] if results else {}
        if not latest.get("success"):
            return {
                "execution_status": "failed",
                "recovery_target": "tool",
                "error_history": [*state.get("error_history", []), latest.get("error_code", "tool_failed")],
                "workflow_iterations": bump(state),
            }
        context = list(state.get("retrieved_context", []))
        citations = list(state.get("citations", []))
        performed_actions = list(state.get("performed_actions", []))
        data = latest.get("data")
        citation_by_source = {
            str(item.get("source_id")): {
                "locator": str(item.get("locator", "")),
                "title": str(item.get("title", "")),
            }
            for item in latest.get("citations", [])
            if isinstance(item, dict) and item.get("source_id")
        }
        if isinstance(data, list):
            for row_number, row in enumerate(data):
                if isinstance(row, dict):
                    source_id = str(row.get("document_id") or row.get("task_id") or f"{latest.get('tool_name')}-{row_number}")
                    citation = citation_by_source.get(source_id, {})
                    context.append(EvidenceContext(source_id=source_id, content=str(row), locator=citation.get("locator", "")))
        for citation in latest.get("citations", []):
            if isinstance(citation, dict) and citation.get("source_id"):
                citations.append(
                    SourceCitation(
                        source_id=str(citation["source_id"]),
                        title=str(citation.get("title", "")),
                        locator=str(citation.get("locator", "")),
                    )
                )
        if latest.get("performed_action"):
            performed_actions.append(str(latest["performed_action"]))
        return {
            "retrieved_context": context,
            "citations": citations,
            "performed_actions": performed_actions,
            "next_tool_index": state.get("next_tool_index", 0) + 1,
            "execution_status": "tool_succeeded",
            "workflow_iterations": bump(state),
        }

    def verify_result(state: AgentState) -> dict[str, Any]:
        requests = state.get("tool_requests", [])
        results = state.get("tool_results", [])
        latest_by_index: dict[int, dict[str, Any]] = {}
        for result in results:
            latest_by_index[int(result.get("request_index", -1))] = result
        issues = [
            "missing_tool_result" if index not in latest_by_index else "tool_result_failed"
            for index in range(len(requests))
            if index not in latest_by_index or not latest_by_index[index].get("success")
        ]
        passed = not issues
        return {
            "verification_result": {"passed": passed, "issues": issues, "checked_result_count": len(latest_by_index)},
            "execution_status": "verified" if passed else "failed",
            "recovery_target": "none" if passed else "verification",
            "workflow_iterations": bump(state),
        }

    def reflect_and_recover(state: AgentState) -> dict[str, Any]:
        retries = state.get("retry_count", 0)
        target = state.get("recovery_target", "none")
        if approval_store is not None and state.get("approval_id") and state.get("approval_status") == "approved":
            # The approval was atomically consumed before the first action. A
            # retry could duplicate a side effect, so require a fresh request.
            return {
                "execution_status": "failed",
                "recovery_target": "none",
                "error_history": [
                    *state.get("error_history", []),
                    "approved_action_retry_blocked",
                ],
                "workflow_iterations": bump(state),
            }
        if retries >= state.get("max_recovery_attempts", 2):
            return {
                "execution_status": "failed",
                "recovery_target": "none",
                "error_history": [*state.get("error_history", []), "recovery_limit"],
                "workflow_iterations": bump(state),
            }
        event = _event(state, "recovery_attempted", outcome=target)
        return {
            "retry_count": retries + 1,
            "execution_status": "recovering",
            "recovery_target": target,
            "workflow_iterations": bump(state),
            **_record(state, event, callback_tuple),
        }

    def generate_response(state: AgentState) -> dict[str, Any]:
        status = state.get("execution_status", "failed")
        if status in {
            "unauthorized",
            "approval_pending",
            "failed",
            "cancelled",
            "rejected",
            "expired",
            "plan_invalid",
        }:
            evidence = []
        else:
            evidence = state.get("retrieved_context", [])
        actions = state.get("performed_actions", [])
        response = response_generator.generate(state["user_goal"], evidence, actions)
        # The tool layer is the source of truth for citations.  A model may
        # summarize evidence, but it cannot omit or invent the deterministic
        # source references assembled by the workflow.
        if response.evidence_sufficiency != EvidenceSufficiency.INSUFFICIENT and state.get("citations"):
            unique_citations: list[SourceCitation] = []
            seen: set[str] = set()
            for citation in state["citations"]:
                if citation.source_id not in seen:
                    unique_citations.append(citation)
                    seen.add(citation.source_id)
            response = response.model_copy(update={"source_citations": unique_citations})
        if state.get("execution_status") == "verified":
            final_status = "completed"
        else:
            final_status = state.get("execution_status", "failed")
        event = _event(state, "response_generated", outcome=final_status)
        if approval_store is not None:
            if final_status == "completed" and state.get("approval_id"):
                approval_store.mark_execution_completed(state["approval_id"])
            run_status = "completed" if final_status == "completed" else (
                "cancelled" if final_status == "cancelled" else (
                    "expired" if final_status == "expired" else "failed"
                )
            )
            approval_store.update_run_status(state["run_id"], run_status)
        return {
            "final_response": response,
            "execution_status": final_status,
            "workflow_iterations": bump(state),
            **_record(state, event, callback_tuple),
        }

    def after_interpret(state: AgentState) -> Literal["check_permissions", "generate_response"]:
        return "generate_response" if state.get("execution_status") in {"cancelled", "failed"} else "check_permissions"

    def after_permissions(state: AgentState) -> Literal["create_plan", "generate_response"]:
        return "create_plan" if state.get("authorization_decision") == "allowed" else "generate_response"

    def after_plan_validation(state: AgentState) -> Literal["approval_gate", "reflect_and_recover"]:
        return "approval_gate" if state.get("plan_valid") else "reflect_and_recover"

    def approval_gate(state: AgentState) -> dict[str, Any]:
        plan = state.get("execution_plan")
        if plan is None or not state.get("approval_required", plan.approval_required if plan else False):
            return {"approval_status": "not_required", "workflow_iterations": bump(state)}
        if approval_store is not None:
            if state.get("cancellation_requested"):
                if state.get("approval_id"):
                    approval_store.cancel(
                        state["approval_id"],
                        actor_id=state["user_id"],
                        reason="workflow cancellation requested",
                    )
                return {
                    "approval_status": "cancelled",
                    "execution_status": "cancelled",
                    "workflow_iterations": bump(state),
                }
            calls = [call.model_dump(mode="json") for call in state.get("tool_requests", [])]
            action_arguments = {
                "tool_calls": calls,
                "risk_class": state.get("risk_class", "high"),
                "scope": list(state.get("allowed_teams", ())),
                "source_references": [citation.source_id for citation in state.get("citations", [])],
                "preview": {
                    "tool_calls": calls,
                    "non_sending": True,
                },
                "expected_side_effects": [
                    "prepare an in-memory preview only",
                    "do not send messages or modify records",
                ],
                "tool_versions": {call["tool_name"]: "registry-v1" for call in calls},
                "model_version": "local-advisory",
                "policy_version": "day10-v1",
            }
            risk_level = {
                "low": "R0",
                "medium": "R1",
                "high": "R2",
            }.get(state.get("risk_class", "high"), "R2")
            idempotency_key = make_idempotency_key(
                state["run_id"], action_arguments, risk_level
            )
            existing = approval_store.get_by_idempotency(idempotency_key)
            record = existing or approval_store.create_request(
                approval_id=f"approval-{state['run_id']}-{idempotency_key[:16]}",
                run_id=state["run_id"],
                requested_action="approve_workflow_plan",
                action_arguments=action_arguments,
                reason="Sensitive workflow requires explicit human approval.",
                risk_level=risk_level,
                requested_by=state["user_id"],
                expires_in=__import__("datetime", fromlist=["timedelta"]).timedelta(
                    seconds=approval_ttl_seconds
                ),
                idempotency_key=idempotency_key,
            )
            updates: dict[str, Any] = {
                "approval_id": record.approval_id,
                "approval_idempotency_key": record.idempotency_key,
                "approval_expires_at": record.expires_at,
                "approval_status": record.status,
                "workflow_iterations": bump(state),
            }
            if record.status == "pending":
                updates["execution_status"] = "approval_pending"
                approval_store.update_run_status(state["run_id"], "waiting_approval")
            elif record.status == "approved":
                try:
                    approval_store.claim_for_execution(record.approval_id)
                except ApprovalStateError as exc:
                    failed_status = "expired" if str(exc) == "approval_expired" else "failed"
                    updates.update(
                        execution_status=failed_status,
                        approval_status=failed_status,
                        error_history=[*state.get("error_history", []), str(exc)],
                    )
                else:
                    updates["execution_status"] = "authorized"
            else:
                updates["execution_status"] = record.status
            updates.update(
                _record(
                    state,
                    _event(
                        state,
                        "approval_state_changed",
                        outcome=record.status,
                        approval_id=record.approval_id,
                        reviewer_id=record.reviewed_by or "",
                    ),
                    callback_tuple,
                )
            )
            return updates
        approval = state.get("approval_status", "not_requested")
        if approval == "approved":
            return {"workflow_iterations": bump(state)}
        status = "approval_pending" if approval in {"not_requested", "pending"} else approval
        return {"approval_status": approval if approval not in {"not_requested", "pending"} else "pending", "execution_status": status, "workflow_iterations": bump(state)}

    def approval_interrupt(state: AgentState) -> dict[str, Any]:
        if approval_store is None or not state.get("approval_id"):
            return {"execution_status": "failed", "error_history": [*state.get("error_history", []), "missing_approval_request"]}
        record = approval_store.get(state["approval_id"])
        if record.status == "pending":
            interrupt(
                {
                    "type": "human_approval_required",
                    "approval_id": record.approval_id,
                    "run_id": record.run_id,
                    "risk_level": record.risk_level,
                    "requested_action": record.requested_action,
                    "action_arguments": record.action_arguments,
                    "reason": record.reason,
                    "expires_at": record.expires_at,
                }
            )
            record = approval_store.get(state["approval_id"])
        if record.status != "approved":
            execution_status = (
                "approval_pending" if record.status == "pending" else record.status
            )
            result = {
                "approval_status": record.status,
                "execution_status": execution_status,
                "workflow_iterations": bump(state),
            }
            result.update(
                _record(
                    state,
                    _event(
                        state,
                        "approval_decision_checked",
                        outcome=record.status,
                        approval_id=record.approval_id,
                        reviewer_id=record.reviewed_by or "",
                    ),
                    callback_tuple,
                )
            )
            return result
        try:
            approval_store.claim_for_execution(record.approval_id)
        except ApprovalStateError as exc:
            failed_status = "expired" if str(exc) == "approval_expired" else "failed"
            return {
                "approval_status": failed_status,
                "execution_status": failed_status,
                "error_history": [*state.get("error_history", []), str(exc)],
                "workflow_iterations": bump(state),
            }
        result = {
            "approval_status": "approved",
            "execution_status": "authorized",
            "workflow_iterations": bump(state),
        }
        result.update(
            _record(
                state,
                _event(
                    state,
                    "approval_decision_checked",
                    outcome="approved",
                    approval_id=record.approval_id,
                    reviewer_id=record.reviewed_by or "",
                ),
                callback_tuple,
            )
        )
        return result

    def after_approval(state: AgentState) -> Literal["approval_interrupt", "select_tool", "generate_response"]:
        if approval_store is not None and state.get("execution_status") == "approval_pending":
            return "approval_interrupt"
        return "select_tool" if state.get("execution_status") not in {"approval_pending", "rejected", "expired", "cancelled"} else "generate_response"

    def after_approval_interrupt(state: AgentState) -> Literal["select_tool", "approval_interrupt", "generate_response"]:
        if state.get("execution_status") == "authorized":
            return "select_tool"
        if state.get("execution_status") == "approval_pending":
            return "approval_interrupt"
        return "generate_response"

    def after_select(state: AgentState) -> Literal["execute_tool", "verify_result", "generate_response"]:
        if state.get("execution_status") in {"cancelled", "failed"}:
            return "generate_response"
        return "verify_result" if state.get("next_tool_index", 0) >= len(state.get("tool_requests", [])) else "execute_tool"

    def after_execute(state: AgentState) -> Literal["observe_result", "generate_response"]:
        return "observe_result" if state.get("execution_status") in {"tool_succeeded", "failed"} else "generate_response"

    def after_observe(state: AgentState) -> Literal["select_tool", "reflect_and_recover"]:
        return "select_tool" if state.get("execution_status") == "tool_succeeded" else "reflect_and_recover"

    def after_verify(state: AgentState) -> Literal["generate_response", "reflect_and_recover"]:
        return "generate_response" if state.get("verification_result", {}).get("passed") else "reflect_and_recover"

    def after_recovery(state: AgentState) -> Literal["create_plan", "select_tool", "generate_response"]:
        if state.get("execution_status") == "failed":
            return "generate_response"
        if state.get("recovery_target") == "replan":
            return "create_plan"
        if state.get("recovery_target") in {"tool", "verification"}:
            return "select_tool"
        return "generate_response"

    workflow = StateGraph(AgentState)
    workflow.add_node("interpret_goal", interpret_goal)
    workflow.add_node("check_permissions", check_permissions)
    workflow.add_node("create_plan", create_plan)
    workflow.add_node("validate_plan", validate_plan)
    workflow.add_node("approval_gate", approval_gate)
    workflow.add_node("approval_interrupt", approval_interrupt)
    workflow.add_node("select_tool", select_tool)
    workflow.add_node("execute_tool", execute_tool)
    workflow.add_node("observe_result", observe_result)
    workflow.add_node("verify_result", verify_result)
    workflow.add_node("reflect_and_recover", reflect_and_recover)
    workflow.add_node("generate_response", generate_response)
    workflow.add_edge(START, "interpret_goal")
    workflow.add_conditional_edges("interpret_goal", after_interpret)
    workflow.add_conditional_edges("check_permissions", after_permissions)
    workflow.add_edge("create_plan", "validate_plan")
    workflow.add_conditional_edges("validate_plan", after_plan_validation)
    workflow.add_conditional_edges("approval_gate", after_approval)
    workflow.add_conditional_edges("approval_interrupt", after_approval_interrupt)
    workflow.add_conditional_edges("select_tool", after_select)
    workflow.add_conditional_edges("execute_tool", after_execute)
    workflow.add_conditional_edges("observe_result", after_observe)
    workflow.add_conditional_edges("verify_result", after_verify)
    workflow.add_conditional_edges("reflect_and_recover", after_recovery)
    workflow.add_edge("generate_response", END)
    return workflow.compile(checkpointer=checkpointer)


def initial_state(**kwargs: Any) -> AgentState:
    return make_initial_state(**kwargs)


def run_agent(
    user_goal: str,
    *,
    user_id: str,
    user_role: str,
    allowed_teams: tuple[str, ...] = (),
    allowed_access_levels: tuple[str, ...] = ("public", "internal"),
    run_id: str | None = None,
    **kwargs: Any,
) -> AgentState:
    """Run one bounded workflow using local Ollama and the fixed tool registry."""

    state = initial_state(
        run_id=run_id or str(uuid4()),
        user_id=user_id,
        user_role=user_role,
        user_goal=user_goal,
        allowed_teams=allowed_teams,
        allowed_access_levels=allowed_access_levels,
        **kwargs,
    )
    return CorporateOperationsAgent().invoke(state)
