"""Full-chain observability with Langfuse integration and local structured audit/trace fallback."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from app.core.config import Settings, get_settings
from app.infra.db import write_audit_log

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TraceSpan:
    thread_id: str
    node: str
    duration_ms: float
    status: str = "ok"
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "node": self.node,
            "duration_ms": round(self.duration_ms, 2),
            "status": self.status,
            "metadata": self.metadata,
            "timestamp": self.timestamp,
        }


class ObservabilityManager:
    """Emit Langfuse traces/scores when configured and maintain queryable local traces & audits."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._spans: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._audits: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._langfuse: Any = None
        self._init_langfuse()

    def _init_langfuse(self) -> None:
        if (
            self.settings.data_backend == "offline"
            or not (self.settings.langfuse_public_key and self.settings.langfuse_secret_key)
        ):
            return
        try:
            from langfuse import Langfuse

            self._langfuse = Langfuse(
                public_key=self.settings.langfuse_public_key,
                secret_key=self.settings.langfuse_secret_key.get_secret_value(),
                host=self.settings.langfuse_host,
            )
        except Exception as exc:
            logger.warning("Langfuse client unavailable (%s); using local traces.", type(exc).__name__)
            self._langfuse = None

    def get_langchain_callbacks(
        self, thread_id: str, user_id: str, tags: list[str] | None = None
    ) -> list[Any]:
        """Return Langfuse CallbackHandler for LangGraph config when enabled."""
        if (
            self.settings.data_backend == "offline"
            or not (self.settings.langfuse_public_key and self.settings.langfuse_secret_key)
        ):
            return []
        try:
            from langfuse.callback import CallbackHandler

            handler = CallbackHandler(
                public_key=self.settings.langfuse_public_key,
                secret_key=self.settings.langfuse_secret_key.get_secret_value(),
                host=self.settings.langfuse_host,
                session_id=thread_id,
                user_id=user_id,
                trace_name="fin-multi-agent-workflow",
                tags=tags or [self.settings.llm_mode],
            )
            return [handler]
        except Exception as exc:
            logger.warning("Langfuse CallbackHandler unavailable (%s).", type(exc).__name__)
            return []

    def start_trace(
        self,
        thread_id: str,
        *,
        user_id: str,
        query: str,
        tags: list[str] | None = None,
    ) -> None:
        if self._langfuse is None:
            return
        try:
            self._langfuse.trace(
                id=thread_id,
                name="fin-multi-agent-due-diligence",
                session_id=thread_id,
                user_id=user_id,
                input={"query": query},
                tags=tags or [self.settings.llm_mode, self.settings.data_backend],
            )
        except Exception as exc:
            logger.warning("Failed to start Langfuse trace (%s).", type(exc).__name__)

    def finish_trace(
        self,
        thread_id: str,
        *,
        status: str,
        final_report: str,
        citations_count: int,
    ) -> None:
        if self._langfuse is None:
            return
        try:
            self._langfuse.trace(
                id=thread_id,
                output={
                    "status": status,
                    "citations_count": citations_count,
                    "report_preview": final_report[:1200],
                },
            )
        except Exception as exc:
            logger.warning("Failed to finalize Langfuse trace (%s).", type(exc).__name__)

    def record_span(
        self,
        thread_id: str,
        node: str,
        start_perf: float,
        *,
        status: str = "ok",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        duration_ms = (time.perf_counter() - start_perf) * 1000
        end_dt = datetime.now(UTC)
        start_dt = end_dt - timedelta(milliseconds=max(1.0, duration_ms))
        span = TraceSpan(
            thread_id=thread_id,
            node=node,
            duration_ms=duration_ms,
            status=status,
            metadata=metadata or {},
            timestamp=end_dt.isoformat(),
        ).to_dict()
        self._spans[thread_id].append(span)
        if self._langfuse is not None:
            try:
                self._langfuse.span(
                    trace_id=thread_id,
                    name=node,
                    start_time=start_dt,
                    end_time=end_dt,
                    status_message=status,
                    metadata=metadata or {},
                )
            except Exception as exc:
                logger.warning("Failed to push Langfuse span (%s).", type(exc).__name__)
        return span

    def record_score(
        self, thread_id: str, name: str, value: float, comment: str = ""
    ) -> None:
        if self._langfuse is not None:
            try:
                self._langfuse.score(
                    trace_id=thread_id, name=name, value=value, comment=comment
                )
            except Exception as exc:
                logger.warning("Failed to push Langfuse score (%s).", type(exc).__name__)
        self._spans[thread_id].append(
            {
                "thread_id": thread_id,
                "node": "feedback_score",
                "duration_ms": 0.0,
                "status": "scored",
                "metadata": {"name": name, "value": value, "comment": comment},
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )

    async def record_audit(
        self,
        thread_id: str,
        user_id: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        entry = {
            "thread_id": thread_id,
            "user_id": user_id,
            "event_type": event_type,
            "payload": payload,
            "created_at": datetime.now(UTC).isoformat(),
        }
        self._audits[thread_id].append(entry)
        if self.settings.data_backend == "postgres":
            try:
                await write_audit_log(thread_id, user_id, event_type, payload)
            except Exception as exc:
                logger.warning("Postgres audit write failed (%s); kept in memory.", type(exc).__name__)
        return entry

    def get_trace(self, thread_id: str) -> list[dict[str, Any]]:
        return list(self._spans.get(thread_id, []))

    def get_audits(self, thread_id: str) -> list[dict[str, Any]]:
        return list(self._audits.get(thread_id, []))

    def flush(self) -> None:
        if self._langfuse is not None:
            try:
                self._langfuse.flush()
            except Exception:
                pass
