"""Shared FastAPI application state, JWT auth, RBAC, and Redis rate-limit dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import PyJWTError

from app.core.security import Principal, Role, allow_request, require_role, verify_access_token
from app.infra.checkpointer import CheckpointerManager
from app.infra.llm_gateway import LLMGateway
from app.infra.observability import ObservabilityManager
from app.mcp_servers.client import MCPToolHub

_bearer = HTTPBearer(auto_error=False)


@dataclass
class AppRuntime:
    graph: Any
    checkpointer_mgr: CheckpointerManager
    llm_gateway: LLMGateway
    mcp_hub: MCPToolHub
    observability: ObservabilityManager


def get_runtime(request: Request) -> AppRuntime:
    runtime: AppRuntime | None = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Application runtime is not initialized.",
        )
    return runtime


async def get_current_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> Principal:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer JWT token.",
        )
    try:
        principal = verify_access_token(credentials.credentials)
    except (PyJWTError, ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {exc}",
        ) from exc

    if not await allow_request(principal.sub):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry shortly.",
        )
    return principal


def require_roles(*allowed: Role):
    async def _checker(principal: Principal = Depends(get_current_principal)) -> Principal:
        try:
            require_role(principal, *allowed)
        except PermissionError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
            ) from exc
        return principal

    return _checker
