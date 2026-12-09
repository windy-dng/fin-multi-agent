"""Shared lifecycle and loopback transport settings for the four workers."""

import asyncio
import sys
from urllib.parse import urlsplit

from mcp.server.fastmcp import FastMCP

from app.core.config import get_settings


def create_server(name: str) -> FastMCP:
    service = name.removeprefix("fin-").removesuffix("-mcp")
    settings = get_settings()
    endpoint = urlsplit(getattr(settings, f"mcp_{service}_url"))

    return FastMCP(
        "fin-" + service + "-mcp", host=settings.mcp_http_host,
        port=endpoint.port or (443 if endpoint.scheme == "https" else 80),
        streamable_http_path=endpoint.path or "/mcp", stateless_http=True,
    )


def run_server(server: FastMCP) -> None:
    settings = get_settings()

    async def serve() -> None:
        try:
            if settings.mcp_transport_mode == "http":
                await server.run_streamable_http_async()
            else:
                await server.run_stdio_async()
        finally:
            # Resources belong to the process and may be shared across concurrent MCP sessions.
            if server.name in {"fin-sql-mcp", "fin-rag-mcp"}:
                from app.infra.db import database

                await database.close()
            if server.name == "fin-market-mcp":
                from app.infra.redis_client import get_redis_client

                await get_redis_client().close()

    windows_pg = sys.platform == "win32" and settings.data_backend == "postgres"
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop if windows_pg else None) as runner:
        runner.run(serve())
