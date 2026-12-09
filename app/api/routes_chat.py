"""SSE streaming chat, HITL interrupt resume, and checkpoint inspection endpoints."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from langgraph.types import Command
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.agents.state import make_initial_state
from app.api.deps import AppRuntime, get_current_principal, get_runtime, require_roles
from app.core.security import Principal, Role, create_access_token
from app.infra.redis_client import get_redis_client

router = APIRouter(prefix="/api/v1", tags=["tasks"])


class TokenRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    role: Role = Role.CREDIT_ANALYST


class TaskStreamRequest(BaseModel):
    query: str = Field(min_length=2, max_length=4000)
    thread_id: str | None = Field(default=None, max_length=64)
    max_revisions: int = Field(default=2, ge=0, le=5)


class HITLResumeRequest(BaseModel):
    action: Literal["approve", "revise", "reject"]
    comment: str = Field(default="", max_length=1000)
    edited_params: dict[str, Any] | None = None


@router.post("/auth/token")
async def issue_demo_token(body: TokenRequest) -> dict[str, str]:
    """Issue a signed HS256 JWT token for local testing and Swagger/UI sessions."""
    try:
        token = create_access_token(body.user_id, body.role)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    return {"access_token": token, "token_type": "bearer", "role": body.role.value}


def _sse_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


async def _stream_graph_execution(
    *,
    runtime: AppRuntime,
    graph_input: Any,
    thread_id: str,
    user_id: str,
    lock_token: str,
) -> AsyncIterator[dict[str, str]]:
    callbacks = runtime.observability.get_langchain_callbacks(thread_id, user_id)
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    if callbacks:
        config["callbacks"] = callbacks

    redis = get_redis_client()
    interrupted = False
    try:
        async for chunk in runtime.graph.astream(graph_input, config=config, stream_mode="updates"):
            if "__interrupt__" in chunk:
                interrupted = True
                interrupt_objs = chunk["__interrupt__"]
                first = interrupt_objs[0] if interrupt_objs else None
                payload = getattr(first, "value", first) if first is not None else {}
                yield {
                    "event": "hitl_interrupt",
                    "data": _sse_json(
                        {
                            "thread_id": thread_id,
                            "status": "waiting_hitl",
                            "interrupt": payload,
                        }
                    ),
                }
                break

            for node_name, node_update in chunk.items():
                if not isinstance(node_update, dict):
                    continue
                summary: dict[str, Any] = {
                    "thread_id": thread_id,
                    "node": node_name,
                    "status": node_update.get("status", "running"),
                }
                if "route_type" in node_update:
                    summary["route_type"] = node_update["route_type"]
                if "plan_tasks" in node_update:
                    summary["task_count"] = len(node_update["plan_tasks"])
                if "observations" in node_update:
                    summary["observations_added"] = [
                        {
                            "cite_id": o.get("cite_id"),
                            "tool": o.get("tool_name"),
                            "success": o.get("success"),
                        }
                        for o in node_update["observations"]
                    ]
                if "verification_passed" in node_update:
                    summary["verification_passed"] = node_update["verification_passed"]
                    summary["issues"] = node_update.get("verification_issues", [])
                yield {"event": "node_update", "data": _sse_json(summary)}

        if not interrupted:
            snapshot = await runtime.graph.aget_state(config)
            values = snapshot.values or {}
            final_text = values.get("final_report") or values.get("draft_report") or ""
            # Stream report chunks incrementally as token events for responsive UI rendering
            chunk_size = 120
            for idx in range(0, len(final_text), chunk_size):
                yield {
                    "event": "token",
                    "data": _sse_json({"delta": final_text[idx : idx + chunk_size]}),
                }
            yield {
                "event": "done",
                "data": _sse_json(
                    {
                        "thread_id": thread_id,
                        "status": values.get("status", "completed"),
                        "final_report": final_text,
                        "citations_map": values.get("citations_map", {}),
                        "llm_metrics": values.get("llm_metrics", []),
                        "trace_spans": len(runtime.observability.get_trace(thread_id)),
                    }
                ),
            }
            runtime.observability.finish_trace(
                thread_id,
                status=values.get("status", "completed"),
                final_report=final_text,
                citations_count=len(values.get("citations_map") or {}),
            )
    finally:
        await redis.release_lock(f"thread:{thread_id}", lock_token)
        runtime.observability.flush()


@router.post("/tasks/stream")
async def stream_task(
    body: TaskStreamRequest,
    principal: Principal = Depends(
        require_roles(Role.CREDIT_ANALYST, Role.RESEARCHER, Role.APPROVER)
    ),
    runtime: AppRuntime = Depends(get_runtime),
) -> EventSourceResponse:
    """Start a multi-agent financial research/credit due-diligence run over SSE."""
    thread_id = body.thread_id or f"fin-{uuid4().hex[:12]}"
    redis = get_redis_client()
    lock_token = await redis.acquire_lock(f"thread:{thread_id}", ttl=120)
    if lock_token is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Task thread '{thread_id}' is currently running.",
        )

    state = make_initial_state(
        thread_id=thread_id,
        user_id=principal.sub,
        user_role=principal.role.value,
        user_query=body.query,
        max_revisions=body.max_revisions,
    )
    runtime.observability.start_trace(
        thread_id,
        user_id=principal.sub,
        query=body.query,
    )
    return EventSourceResponse(
        _stream_graph_execution(
            runtime=runtime,
            graph_input=state,
            thread_id=thread_id,
            user_id=principal.sub,
            lock_token=lock_token,
        )
    )


@router.post("/tasks/{thread_id}/resume")
async def resume_task(
    thread_id: str,
    body: HITLResumeRequest,
    principal: Principal = Depends(require_roles(Role.APPROVER, Role.CREDIT_ANALYST)),
    runtime: AppRuntime = Depends(get_runtime),
) -> EventSourceResponse:
    """Resume a checkpointed HITL-interrupted task with human approval/revision/rejection."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = await runtime.graph.aget_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Thread '{thread_id}' not found in checkpointer.",
        )
    if not snapshot.next:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Thread '{thread_id}' is not paused at an HITL interrupt.",
        )

    redis = get_redis_client()
    lock_token = await redis.acquire_lock(f"thread:{thread_id}", ttl=120)
    if lock_token is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Task thread '{thread_id}' is currently running.",
        )

    decision_payload = {
        "action": body.action,
        "reviewer_id": principal.sub,
        "comment": body.comment,
        "edited_params": body.edited_params,
    }
    return EventSourceResponse(
        _stream_graph_execution(
            runtime=runtime,
            graph_input=Command(resume=decision_payload),
            thread_id=thread_id,
            user_id=principal.sub,
            lock_token=lock_token,
        )
    )


@router.get("/tasks/{thread_id}/state")
async def get_task_state(
    thread_id: str,
    principal: Principal = Depends(get_current_principal),
    runtime: AppRuntime = Depends(get_runtime),
) -> dict[str, Any]:
    """Inspect persisted LangGraph checkpoint state and pending HITL interrupts."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = await runtime.graph.aget_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Thread '{thread_id}' not found.",
        )
    values = snapshot.values
    # IDOR defense: non-approver/non-admin users can only view their own threads
    if (
        principal.role not in {Role.ADMIN, Role.APPROVER}
        and values.get("user_id") != principal.sub
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied to another user's task thread.",
        )

    pending_interrupts = []
    for task in getattr(snapshot, "tasks", ()) or ():
        for intr in getattr(task, "interrupts", ()) or ():
            pending_interrupts.append(getattr(intr, "value", intr))

    return {
        "thread_id": thread_id,
        "status": "waiting_hitl" if pending_interrupts else values.get("status", "unknown"),
        "next_nodes": list(snapshot.next or ()),
        "pending_interrupts": pending_interrupts,
        "citations_count": len(values.get("citations_map") or {}),
        "revision_count": values.get("revision_count", 0),
        "verification_passed": values.get("verification_passed", False),
        "final_report": values.get("final_report"),
    }
