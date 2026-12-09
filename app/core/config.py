"""Process configuration. Tool workers can start with only their own credentials."""

import os
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_ignore_empty=True, extra="ignore"
    )

    pg_app_dsn: str = Field(default="postgresql://fin_app@127.0.0.1:5432/finance", repr=False)
    pg_readonly_dsn: str = Field(
        default="postgresql://fin_readonly@127.0.0.1:5432/finance", repr=False
    )
    db_pool_max_size: int = Field(8, ge=1, le=128)
    data_backend: Literal["offline", "postgres"] = "offline"
    redis_url: str = Field(default="redis://127.0.0.1:6379/0", repr=False)
    redis_backend: Literal["memory", "redis", "auto"] = "auto"
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "http://127.0.0.1:3000"
    llm_mode: Literal["ON_PREM", "HYBRID", "API"] = "ON_PREM"
    llm_backend: Literal["auto", "live", "offline"] = "auto"
    vllm_base_url: str = "http://127.0.0.1:8000/v1"
    vllm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    vllm_specialist_model: str | None = None
    api_base_url: str | None = None
    api_model: str | None = None
    api_key: SecretStr | None = None
    embedding_base_url: str | None = None
    embedding_model: str = "BAAI/bge-m3"
    embedding_api_key: SecretStr | None = None
    reranker_model: str | None = None
    jwt_secret: SecretStr | None = None
    jwt_issuer: str = "fin-multi-agent"
    jwt_audience: str = "fin-tools"
    jwt_ttl_minutes: int = Field(30, ge=1, le=1440)
    rate_limit_capacity: int = Field(30, ge=1)
    rate_limit_per_second: float = Field(1, gt=0, allow_inf_nan=False)
    market_offline_snapshot: bool = True
    market_cache_ttl: int = Field(3600, ge=1)
    announcement_cache_ttl: int = Field(86400, ge=1)
    market_timeout_seconds: float = Field(10, gt=0, le=120)
    mcp_transport_mode: Literal["inprocess", "stdio", "http"] = "inprocess"
    mcp_http_host: str = "127.0.0.1"
    mcp_sql_url: str = "http://127.0.0.1:8101/mcp"
    mcp_rag_url: str = "http://127.0.0.1:8102/mcp"
    mcp_market_url: str = "http://127.0.0.1:8103/mcp"
    mcp_calc_url: str = "http://127.0.0.1:8104/mcp"


@lru_cache
def get_settings() -> Settings:
    # The stdio client supplies a per-worker environment. Skip the parent .env there.
    if os.environ.get("FIN_WORKER_ENV_ONLY") == "1":
        return Settings(_env_file=None)
    return Settings()
