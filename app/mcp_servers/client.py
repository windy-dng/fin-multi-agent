"""Dispatch the same named financial tools in-process or through an MCP session."""

import inspect
import json
import sys
from importlib import import_module
from typing import Any, Literal

from pydantic import SecretStr

from app.core.config import Settings, get_settings

_TOOLS = {
    "link_schema": "sql",
    "query_financial_sql": "sql",
    "search_financial_docs": "rag",
    "get_market_snapshot": "market",
    "get_recent_announcements": "market",
    "calc_financial_ratio": "calc",
    "batch_calc_ratios": "calc",
}
# Each stdio worker receives only its own settings, even when the parent loaded a shared .env.
_WORKER_FIELDS = {
    "sql": ("data_backend", "pg_readonly_dsn", "db_pool_max_size"),
    "rag": (
        "data_backend", "pg_app_dsn", "db_pool_max_size", "embedding_base_url",
        "embedding_api_key", "embedding_model", "reranker_model",
    ),
    "market": (
        "market_offline_snapshot", "redis_url", "redis_backend", "market_cache_ttl",
        "announcement_cache_ttl", "market_timeout_seconds",
    ),
    "calc": (),
}


def _worker_env(service: str, settings: Settings) -> dict[str, str]:
    env = {"FIN_WORKER_ENV_ONLY": "1", "MCP_TRANSPORT_MODE": "stdio", "PYTHONUTF8": "1"}
    for name in _WORKER_FIELDS[service]:
        value = getattr(settings, name)
        if value is not None:
            env[name.upper()] = value.get_secret_value() if isinstance(value, SecretStr) else str(value)
    return env


class MCPToolHub:
    def __init__(self, mode: Literal["inprocess", "stdio", "http"] | None = None):
        settings = get_settings()
        self.mode = mode or settings.mcp_transport_mode
        if self.mode not in {"inprocess", "stdio", "http"}:
            raise ValueError("unknown MCP transport mode")
        self._client = None
        if self.mode != "inprocess":
            from langchain_mcp_adapters.client import MultiServerMCPClient

            connections = {}
            for service in _WORKER_FIELDS:
                if self.mode == "stdio":
                    connections[service] = {
                        "transport": "stdio", "command": sys.executable,
                        "args": ["-m", f"app.mcp_servers.fin_{service}_server"],
                        "env": _worker_env(service, settings),
                    }
                else:
                    connections[service] = {
                        "transport": "streamable_http", "url": getattr(settings, f"mcp_{service}_url")
                    }
            self._client = MultiServerMCPClient(connections)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        service = _TOOLS.get(name)
        if service is None:
            raise ValueError(f"unknown financial tool: {name}")
        if self._client is None:
            module = import_module(f"app.mcp_servers.fin_{service}_server")
            result = getattr(module, name)(**arguments)
            return await result if inspect.isawaitable(result) else result

        async with self._client.session(service) as session:
            response = await session.call_tool(name, arguments)
        texts = [item.text for item in response.content if item.type == "text"]
        if response.isError:
            raise ValueError("\n".join(texts) or f"{name} failed")
        structured = response.structuredContent
        if structured is not None:
            # FastMCP wraps top-level lists to satisfy the MCP object output schema.
            return structured["result"] if set(structured) == {"result"} else structured
        if len(texts) == 1:
            return json.loads(texts[0])
        return [json.loads(text) for text in texts]
