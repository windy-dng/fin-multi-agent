"""End-to-end FastAPI SSE streaming, JWT/RBAC/IDOR, HITL resume, and audit API tests."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from app.core.config import get_settings
from app.infra.redis_client import get_redis_client
from app.main import create_app


@pytest.fixture(autouse=True)
async def _api_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_BACKEND", "offline")
    monkeypatch.setenv("REDIS_BACKEND", "memory")
    monkeypatch.setenv("MARKET_OFFLINE_SNAPSHOT", "true")
    monkeypatch.setenv("MCP_TRANSPORT_MODE", "inprocess")
    monkeypatch.setenv("JWT_SECRET", "test-secret-key-at-least-32-bytes-long-0001")
    get_settings.cache_clear()
    get_redis_client.cache_clear()
    yield
    await get_redis_client().close()
    get_settings.cache_clear()
    get_redis_client.cache_clear()


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event = "message"
    for line in raw_text.splitlines():
        line = line.strip()
        if line.startswith("event:"):
            cur_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            events.append((cur_event, json.loads(line.split(":", 1)[1].strip())))
            cur_event = "message"
    return events


async def test_fastapi_sse_hitl_resume_audit_and_idor() -> None:
    app = create_app()
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Health & demo UI
            h = await client.get("/health")
            assert h.status_code == 200
            assert h.json()["status"] == "ok"

            ui = await client.get("/")
            assert ui.status_code == 200
            assert "FinSight Multi-Agent" in ui.text

            # 2. Auth enforcement
            unauth = await client.post("/api/v1/tasks/stream", json={"query": "查宁德时代股价"})
            assert unauth.status_code == 401

            # Issue researcher, other-researcher, and approver JWTs
            tok_r1 = (
                await client.post(
                    "/api/v1/auth/token", json={"user_id": "researcher-1", "role": "researcher"}
                )
            ).json()["access_token"]
            tok_r2 = (
                await client.post(
                    "/api/v1/auth/token", json={"user_id": "researcher-2", "role": "researcher"}
                )
            ).json()["access_token"]
            tok_app = (
                await client.post(
                    "/api/v1/auth/token", json={"user_id": "approver-1", "role": "approver"}
                )
            ).json()["access_token"]

            # 3. Start complex SSE due diligence -> pauses at HITL interrupt
            tid = "sse-thread-001"
            stream_resp = await client.post(
                "/api/v1/tasks/stream",
                headers={"Authorization": f"Bearer {tok_r1}"},
                json={
                    "thread_id": tid,
                    "query": "分析宁德时代(300750)2025年经营性现金流与资本开支剪刀差及存量授信敞口风险",
                },
            )
            assert stream_resp.status_code == 200
            events = _parse_sse(stream_resp.text)
            event_names = [ev for ev, _ in events]
            assert "node_update" in event_names
            assert "hitl_interrupt" in event_names
            assert "done" not in event_names  # Cleanly released SSE while awaiting approval

            # 4. State check + IDOR check (researcher-2 cannot read researcher-1's thread)
            st_owner = await client.get(
                f"/api/v1/tasks/{tid}/state",
                headers={"Authorization": f"Bearer {tok_r1}"},
            )
            assert st_owner.status_code == 200
            assert st_owner.json()["status"] == "waiting_hitl"
            assert len(st_owner.json()["pending_interrupts"]) == 1

            st_idor = await client.get(
                f"/api/v1/tasks/{tid}/state",
                headers={"Authorization": f"Bearer {tok_r2}"},
            )
            assert st_idor.status_code == 403

            # 5. RBAC check: researcher role cannot resume/approve HITL
            res_forbidden = await client.post(
                f"/api/v1/tasks/{tid}/resume",
                headers={"Authorization": f"Bearer {tok_r1}"},
                json={"action": "approve", "comment": "越权审批"},
            )
            assert res_forbidden.status_code == 403

            # 6. Approver resumes via SSE -> streams tokens + done
            resume_resp = await client.post(
                f"/api/v1/tasks/{tid}/resume",
                headers={"Authorization": f"Bearer {tok_app}"},
                json={"action": "approve", "comment": "复核无误，同意签批"},
            )
            assert resume_resp.status_code == 200
            resume_events = _parse_sse(resume_resp.text)
            resume_names = [ev for ev, _ in resume_events]
            assert "token" in resume_names
            assert "done" in resume_names
            done_payload = dict(resume_events)["done"]
            assert done_payload["status"] == "completed"
            assert "approver-1" in done_payload["final_report"]

            # 7. Audit & trace inspection
            audit_resp = await client.get(
                f"/api/v1/tasks/{tid}/audit",
                headers={"Authorization": f"Bearer {tok_app}"},
            )
            assert audit_resp.status_code == 200
            audit_data = audit_resp.json()
            assert audit_data["status"] == "completed"
            assert len(audit_data["trace_spans"]) >= 5
            audit_types = {e["event_type"] for e in audit_data["audit_events"]}
            assert {"SQL_EXEC", "HITL_INTERRUPT", "HITL_RESUME", "FINAL_REPORT"} <= audit_types
