"""Human-in-the-Loop (HITL) approval interrupt gate, commit, and abort audit nodes."""

from __future__ import annotations

import time
from typing import Any

from langgraph.types import interrupt

from app.agents.state import AgentState, HITLDecision
from app.infra.observability import ObservabilityManager


def make_hitl_gate_node(obs: ObservabilityManager):
    async def hitl_gate_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        thread_id = state["thread_id"]
        draft = state.get("draft_report") or ""
        citations = state.get("citations_map") or {}

        payload = {
            "thread_id": thread_id,
            "message": "高风险企业尽调/授信备忘录已通过自动核验，等待人工复核签批。",
            "draft_preview": draft[:1500],
            "citations_count": len(citations),
            "target_stock_codes": state.get("target_stock_codes", []),
            "allowed_actions": ["approve", "revise", "reject"],
        }
        rev = state.get("revision_count", 0)
        already_logged = any(
            e["event_type"] == "HITL_INTERRUPT" and e["payload"].get("revision_count") == rev
            for e in obs.get_audits(thread_id)
        )
        if not already_logged:
            await obs.record_audit(
                thread_id,
                state["user_id"],
                "HITL_INTERRUPT",
                {
                    "revision_count": rev,
                    "citations_count": len(citations),
                    "target_stock_codes": state.get("target_stock_codes", []),
                },
            )
            obs.record_span(thread_id, "hitl_gate:pause", t0, status="waiting_hitl")

        # Pause graph execution and persist checkpoint; resumes on Command(resume=decision).
        raw_decision = interrupt(payload)
        decision = HITLDecision.model_validate(raw_decision)

        await obs.record_audit(
            thread_id,
            decision.reviewer_id,
            "HITL_RESUME",
            decision.model_dump(),
        )
        score_val = 1.0 if decision.action == "approve" else (0.5 if decision.action == "revise" else 0.0)
        obs.record_score(thread_id, "hitl_approval", score_val, comment=decision.comment)
        obs.record_span(
            thread_id,
            "hitl_gate:resumed",
            t0,
            metadata={"action": decision.action, "reviewer_id": decision.reviewer_id},
        )

        if decision.action == "revise":
            # Grant one additional revision budget for explicit human-requested updates
            return {
                "hitl_decision": decision.model_dump(),
                "human_feedback": decision.comment or "请按审查人意见补充核验细节",
                "verification_issues": [
                    {
                        "severity": "blocker",
                        "category": "human_revision",
                        "detail": decision.comment or "人工复核打回修订",
                    }
                ],
                "revision_count": state.get("revision_count", 0) + 1,
                "max_revisions": max(state.get("max_revisions", 2), state.get("revision_count", 0) + 2),
                "status": "running",
            }

        return {
            "hitl_decision": decision.model_dump(),
            "hitl_payload": payload,
        }

    return hitl_gate_node


def make_final_commit_node(obs: ObservabilityManager):
    async def final_commit_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        draft = (state.get("draft_report") or "").replace("（待审批草稿）", "（已复核归档）")
        decision = state.get("hitl_decision")
        if decision and decision.get("action") == "approve":
            footer = (
                f"\n\n---\n**审批归档记录**：审查人 `{decision['reviewer_id']}` 已签批通过"
                + (f"（批注：{decision['comment']}）" if decision.get("comment") else "")
                + "。"
            )
            final_text = draft + footer
        else:
            final_text = draft

        await obs.record_audit(
            state["thread_id"],
            state["user_id"],
            "FINAL_REPORT",
            {
                "status": "completed",
                "citations_count": len(state.get("citations_map") or {}),
                "hitl_approved": bool(decision and decision.get("action") == "approve"),
            },
        )
        obs.record_span(state["thread_id"], "final_commit", t0, status="completed")
        return {
            "final_report": final_text,
            "status": "completed",
        }

    return final_commit_node


def make_abort_audit_node(obs: ObservabilityManager):
    async def abort_audit_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        decision = state.get("hitl_decision") or {}
        reason = decision.get("comment") or "人工审批节点驳回并终止发布。"
        report = f"## 【审批终止归档】\n审查人 `{decision.get('reviewer_id', 'unknown')}` 已驳回本次尽调报告：{reason}"
        await obs.record_audit(
            state["thread_id"],
            decision.get("reviewer_id", state["user_id"]),
            "HITL_ABORT",
            {"reason": reason},
        )
        obs.record_span(state["thread_id"], "abort_audit", t0, status="rejected")
        return {
            "final_report": report,
            "status": "rejected",
        }

    return abort_audit_node
