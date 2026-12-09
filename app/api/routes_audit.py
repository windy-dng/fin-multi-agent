"""Audit trail and trace observability endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import AppRuntime, get_current_principal, get_runtime
from app.core.security import Principal, Role

router = APIRouter(prefix="/api/v1", tags=["audit"])


@router.get("/tasks/{thread_id}/audit")
async def get_task_audit(
    thread_id: str,
    principal: Principal = Depends(get_current_principal),
    runtime: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    """Return append-only audit events and node-level trace latency breakdown for a thread."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = await runtime.graph.aget_state(config)
    values = snapshot.values if snapshot and snapshot.values else {}

    if (
        values
        and principal.role not in {Role.ADMIN, Role.APPROVER}
        and values.get("user_id") != principal.sub
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied to another user's audit trail.",
        )

    traces = runtime.observability.get_trace(thread_id)
    audits = runtime.observability.get_audits(thread_id)
    if not traces and not audits and not values:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No audit or trace records found for thread '{thread_id}'.",
        )

    total_duration_ms = round(sum(s.get("duration_ms", 0.0) for s in traces), 2)
    return {
        "thread_id": thread_id,
        "status": values.get("status", "unknown"),
        "total_duration_ms": total_duration_ms,
        "trace_spans": traces,
        "audit_events": audits,
        "llm_metrics": values.get("llm_metrics", []),
    }
