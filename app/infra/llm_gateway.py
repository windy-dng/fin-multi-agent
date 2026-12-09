"""Unified LLM gateway with ON_PREM / HYBRID / API routing, PII redaction, and TTFT/TPOT timing."""

from __future__ import annotations

import json
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from app.core.config import Settings, get_settings

LLMTaskRole = Literal["router", "planner", "sql", "synthesizer", "critic"]

_PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[REDACTED_PHONE]"),
    (re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "[REDACTED_ID]"),
    (
        re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z])"),
        "[REDACTED_EMAIL]",
    ),
    (re.compile(r"(?<![A-Za-z0-9_-])DEMO-FAC-\d{3,}(?![A-Za-z0-9_-])"), "[REDACTED_FACILITY_ID]"),
)

# Tasks that touch raw internal schemas or sensitive routing must stay on-prem in HYBRID mode.
_ON_PREM_ONLY_ROLES: frozenset[str] = frozenset({"router", "sql"})


def redact_pii(text: str) -> str:
    """Mask PII and internal credit facility identifiers before any external API call."""
    masked = text
    for pattern, token in _PII_PATTERNS:
        masked = pattern.sub(token, masked)
    return masked


@dataclass(slots=True)
class LLMCallMetrics:
    role: LLMTaskRole
    provider: Literal["vllm", "api", "offline_deterministic"]
    model: str
    ttft_ms: float
    tpot_ms: float
    total_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_cny: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "provider": self.provider,
            "model": self.model,
            "ttft_ms": round(self.ttft_ms, 2),
            "tpot_ms": round(self.tpot_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "estimated_cost_cny": round(self.estimated_cost_cny, 6),
        }


@dataclass(slots=True)
class LLMResponse:
    content: str
    metrics: LLMCallMetrics
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class LLMGateway:
    """Route LLM calls across local vLLM and external OpenAI-compatible APIs.

    - ``ON_PREM``: Every call goes strictly to local vLLM (zero external data egress).
    - ``HYBRID``: ``router`` & ``sql`` stay strictly on vLLM; ``planner`` / ``synthesizer`` /
      ``critic`` may use external API after mandatory PII redaction.
    - ``API``: Benchmark baseline routing all calls to external API (with PII redaction).
    - ``offline_fallback=True``: Allows deterministic non-network execution in CI/demo runs
      when no GPU/vLLM endpoint or external API key is reachable.
    """

    # Rough blended CNY per 1k tokens for external API baseline estimation.
    API_INPUT_CNY_PER_1K = 0.004
    API_OUTPUT_CNY_PER_1K = 0.012

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        offline_mode: bool | None = None,
        timeout_seconds: float = 45.0,
    ) -> None:
        self.settings = settings or get_settings()
        # Default to offline deterministic mode if data_backend=='offline' and no API key set,
        # unless explicitly overridden by caller.
        if offline_mode is None:
            if self.settings.llm_backend == "offline":
                self.offline_mode = True
            elif self.settings.llm_backend == "live":
                self.offline_mode = False
            else:
                has_api = bool(self.settings.api_base_url and self.settings.api_key)
                self.offline_mode = self.settings.data_backend == "offline" and not has_api
        else:
            self.offline_mode = offline_mode
        self.timeout_seconds = timeout_seconds

    def resolve_route(self, role: LLMTaskRole) -> tuple[Literal["vllm", "api"], str, str, str]:
        """Return (provider, base_url, model, api_key) for the given task role."""
        mode = self.settings.llm_mode
        use_api = False
        if mode == "API":
            use_api = True
        elif mode == "HYBRID" and role not in _ON_PREM_ONLY_ROLES:
            use_api = bool(self.settings.api_base_url and self.settings.api_key)

        if use_api:
            if not self.settings.api_base_url or not self.settings.api_model:
                raise RuntimeError("API_BASE_URL and API_MODEL are required when routing to API.")
            key = self.settings.api_key.get_secret_value() if self.settings.api_key else ""
            return ("api", self.settings.api_base_url.rstrip("/"), self.settings.api_model, key)

        selected_vllm_model = (
            self.settings.vllm_specialist_model
            if (self.settings.vllm_specialist_model and role in _ON_PREM_ONLY_ROLES)
            else self.settings.vllm_model
        )
        return (
            "vllm",
            self.settings.vllm_base_url.rstrip("/"),
            selected_vllm_model,
            "EMPTY",
        )

    async def acomplete(
        self,
        role: LLMTaskRole,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Stream an OpenAI-compatible chat completion and record accurate TTFT / TPOT."""
        if self.offline_mode:
            t0 = time.perf_counter()
            prompt_chars = sum(len(m.get("content", "")) for m in messages)
            elapsed = (time.perf_counter() - t0) * 1000
            return LLMResponse(
                content="",
                metrics=LLMCallMetrics(
                    role=role,
                    provider="offline_deterministic",
                    model=f"offline-rule:{self.settings.vllm_model}",
                    ttft_ms=elapsed,
                    tpot_ms=0.0,
                    total_ms=elapsed,
                    prompt_tokens=max(1, prompt_chars // 2),
                    completion_tokens=0,
                    estimated_cost_cny=0.0,
                ),
            )

        provider, base_url, model, api_key = self.resolve_route(role)
        safe_messages = (
            [{"role": m["role"], "content": redact_pii(m["content"])} for m in messages]
            if provider == "api"
            else messages
        )
        payload: dict[str, Any] = {
            "model": model,
            "messages": safe_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if provider == "vllm" and not enable_thinking and "qwen3" in model.lower():
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        t_start = time.perf_counter()
        t_first: float | None = None
        chunks: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            async with client.stream(
                "POST", f"{base_url}/chat/completions", headers=headers, json=payload
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    event = json.loads(data_str)
                    usage = event.get("usage")
                    if usage:
                        prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                        completion_tokens = int(usage.get("completion_tokens", completion_tokens))
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content")
                    if text:
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunks.append(text)

        t_end = time.perf_counter()
        content = "".join(chunks)
        if prompt_tokens == 0:
            prompt_tokens = max(1, sum(len(m["content"]) for m in safe_messages) // 2)
        if completion_tokens == 0:
            completion_tokens = max(1, len(content) // 2) if content else 0

        ttft_ms = ((t_first or t_end) - t_start) * 1000
        total_ms = (t_end - t_start) * 1000
        tpot_ms = (
            ((t_end - t_first) * 1000 / max(1, completion_tokens - 1))
            if t_first is not None and completion_tokens > 1
            else 0.0
        )
        cost = (
            (prompt_tokens / 1000) * self.API_INPUT_CNY_PER_1K
            + (completion_tokens / 1000) * self.API_OUTPUT_CNY_PER_1K
            if provider == "api"
            else 0.0
        )
        return LLMResponse(
            content=content,
            metrics=LLMCallMetrics(
                role=role,
                provider=provider,
                model=model,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                total_ms=total_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                estimated_cost_cny=cost,
            ),
        )

    async def astream_text(
        self,
        role: LLMTaskRole,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        """Yield incremental text deltas for SSE streaming endpoints."""
        res = await self.acomplete(
            role, messages, temperature=temperature, max_tokens=max_tokens
        )
        if res.content:
            yield res.content
