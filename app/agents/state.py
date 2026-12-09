"""Serializable AgentState and Pydantic domain contracts for LangGraph checkpointing."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class SubTask(BaseModel):
    task_id: str
    tool_target: Literal["fin_sql", "fin_rag", "fin_market", "fin_calc"]
    intent: str
    stock_codes: list[str] = Field(default_factory=list)
    report_year: int | None = None
    doc_type: str | None = None
    scope: Literal["consolidated", "parent"] = "consolidated"
    depends_on: list[str] = Field(default_factory=list)


class ToolObservation(BaseModel):
    cite_id: str
    task_id: str
    tool_name: str
    raw_query_or_args: dict[str, Any]
    data: dict[str, Any] | list[Any]
    source_meta: str
    success: bool
    error_msg: str | None = None
    attempts: int = 1
    repaired: bool = False


class VerificationIssue(BaseModel):
    severity: Literal["blocker", "warning"]
    category: Literal[
        "ungrounded_number",
        "scope_mismatch",
        "missing_evidence",
        "unit_error",
        "human_revision",
    ]
    detail: str


class HITLDecision(BaseModel):
    action: Literal["approve", "revise", "reject"]
    reviewer_id: str = Field(min_length=1)
    comment: str = ""
    edited_params: dict[str, Any] | None = None


class AgentState(TypedDict, total=False):
    # Identity & security context
    thread_id: str
    user_id: str
    user_role: str
    user_query: str

    # Extracted entities & routing
    target_stock_codes: list[str]
    target_years: list[int]
    requested_scope: Literal["consolidated", "parent", "both"]
    route_type: Literal["reject", "fast_lookup", "complex_analysis"]
    rejection_reason: str | None

    # Planning & parallel tool outputs (append-only reducer for Send fan-in)
    plan_tasks: list[dict[str, Any]]
    observations: Annotated[list[dict[str, Any]], operator.add]
    llm_metrics: Annotated[list[dict[str, Any]], operator.add]

    # Synthesis & verification loop
    draft_report: str | None
    citations_map: dict[str, dict[str, Any]]
    verification_passed: bool
    verification_issues: list[dict[str, Any]]
    human_feedback: str | None

    # Execution budget guardrails
    step_count: int
    revision_count: int
    max_revisions: int
    max_steps: int

    # HITL & terminal output
    hitl_required: bool
    hitl_payload: dict[str, Any] | None
    hitl_decision: dict[str, Any] | None
    final_report: str | None
    status: Literal["running", "waiting_hitl", "completed", "failed_closed", "rejected"]


def make_initial_state(
    *,
    thread_id: str,
    user_id: str,
    user_role: str,
    user_query: str,
    max_revisions: int = 2,
    max_steps: int = 16,
) -> AgentState:
    return {
        "thread_id": thread_id,
        "user_id": user_id,
        "user_role": user_role,
        "user_query": user_query,
        "target_stock_codes": [],
        "target_years": [],
        "requested_scope": "consolidated",
        "route_type": "complex_analysis",
        "rejection_reason": None,
        "plan_tasks": [],
        "observations": [],
        "llm_metrics": [],
        "draft_report": None,
        "citations_map": {},
        "verification_passed": False,
        "verification_issues": [],
        "human_feedback": None,
        "step_count": 0,
        "revision_count": 0,
        "max_revisions": max_revisions,
        "max_steps": max_steps,
        "hitl_required": False,
        "hitl_payload": None,
        "hitl_decision": None,
        "final_report": None,
        "status": "running",
    }
