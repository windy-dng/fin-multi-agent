"""JWT authentication, role checks and per-principal token buckets."""

from datetime import UTC, datetime, timedelta
from enum import StrEnum
from uuid import uuid4

import jwt
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.infra.redis_client import RedisClient, get_redis_client


class Role(StrEnum):
    CREDIT_ANALYST = "credit_analyst"
    RESEARCHER = "researcher"
    APPROVER = "approver"
    ADMIN = "admin"


class Principal(BaseModel):
    sub: str = Field(min_length=1)
    role: Role


def _signing_key() -> str:
    secret = get_settings().jwt_secret
    if secret is None or len(secret.get_secret_value().encode()) < 32:
        raise RuntimeError("JWT_SECRET must contain at least 32 bytes")
    return secret.get_secret_value()


def create_access_token(subject: str, role: Role | str) -> str:
    principal = Principal(sub=subject, role=Role(role))
    settings = get_settings()
    now = datetime.now(UTC)
    return jwt.encode(
        {
            **principal.model_dump(mode="json"), "iss": settings.jwt_issuer,
            "aud": settings.jwt_audience, "jti": str(uuid4()), "iat": now, "nbf": now,
            "exp": now + timedelta(minutes=settings.jwt_ttl_minutes),
        },
        _signing_key(),
        algorithm="HS256",
    )


def verify_access_token(token: str) -> Principal:
    settings = get_settings()
    claims = jwt.decode(
        token, _signing_key(), algorithms=["HS256"], audience=settings.jwt_audience,
        issuer=settings.jwt_issuer,
        options={"require": ["sub", "role", "iss", "aud", "jti", "iat", "nbf", "exp"]},
    )
    return Principal.model_validate(claims)


def require_role(principal: Principal, *allowed: Role) -> None:
    if principal.role != Role.ADMIN and principal.role not in allowed:
        raise PermissionError("role does not grant access to this operation")


async def allow_request(subject: str, *, client: RedisClient | None = None) -> bool:
    settings = get_settings()
    return await (client or get_redis_client()).consume_token(
        subject, settings.rate_limit_capacity, settings.rate_limit_per_second
    )
