"""FastAPI entry point wiring LangGraph runtime, checkpointer, MCP hub, and SSE/audit routes."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from app.agents.graph import build_financial_graph
from app.api.deps import AppRuntime
from app.api.routes_audit import router as audit_router
from app.api.routes_chat import router as chat_router
from app.core.config import Settings, get_settings
from app.infra.checkpointer import CheckpointerManager
from app.infra.db import database
from app.infra.llm_gateway import LLMGateway
from app.infra.observability import ObservabilityManager
from app.infra.redis_client import get_redis_client
from app.mcp_servers.client import MCPToolHub

_DEMO_UI_PATH = Path(__file__).parent / "api" / "demo_ui.html"


def create_app(
    *,
    settings: Settings | None = None,
    llm_gateway: LLMGateway | None = None,
    mcp_hub: MCPToolHub | None = None,
    observability: ObservabilityManager | None = None,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cp_mgr = CheckpointerManager(cfg)
        saver = await cp_mgr.open()
        gw = llm_gateway or LLMGateway(cfg)
        hub = mcp_hub or MCPToolHub(cfg.mcp_transport_mode)
        obs = observability or ObservabilityManager(cfg)
        graph = build_financial_graph(
            checkpointer=saver,
            llm_gateway=gw,
            mcp_hub=hub,
            observability=obs,
        )
        app.state.runtime = AppRuntime(
            graph=graph,
            checkpointer_mgr=cp_mgr,
            llm_gateway=gw,
            mcp_hub=hub,
            observability=obs,
        )
        try:
            yield
        finally:
            obs.flush()
            await cp_mgr.close()
            await database.close()
            await get_redis_client().close()

    app = FastAPI(
        title="FinSight Multi-Agent — 多源金融投研与授信尽调平台",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.include_router(chat_router)
    app.include_router(audit_router)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "llm_mode": cfg.llm_mode,
            "data_backend": cfg.data_backend,
            "mcp_transport_mode": cfg.mcp_transport_mode,
        }

    @app.get("/", response_class=HTMLResponse)
    async def demo_console() -> str:
        return _DEMO_UI_PATH.read_text(encoding="utf-8")

    return app


app = create_app()
