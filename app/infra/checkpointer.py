"""LangGraph Checkpointer factory supporting PostgreSQL durability and offline MemorySaver."""

from __future__ import annotations

import logging
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


class CheckpointerManager:
    """Lifecycle wrapper for AsyncPostgresSaver (production) or MemorySaver (offline/tests)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._pool: Any = None
        self._saver: Any = None

    @property
    def saver(self) -> Any:
        if self._saver is None:
            raise RuntimeError("CheckpointerManager has not been opened. Call await open() first.")
        return self._saver

    async def open(self) -> Any:
        if self._saver is not None:
            return self._saver

        if self.settings.data_backend == "postgres":
            try:
                from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
                from psycopg.rows import dict_row
                from psycopg_pool import AsyncConnectionPool

                self._pool = AsyncConnectionPool(
                    conninfo=self.settings.pg_app_dsn,
                    min_size=1,
                    max_size=self.settings.db_pool_max_size,
                    kwargs={
                        "autocommit": True,
                        "prepare_threshold": 0,
                        "row_factory": dict_row,
                    },
                    open=False,
                    timeout=5,
                    name="langgraph-checkpointer",
                )
                await self._pool.open(wait=True, timeout=5)
                saver = AsyncPostgresSaver(self._pool)
                await saver.setup()
                self._saver = saver
                logger.info("Opened AsyncPostgresSaver checkpointer.")
                return self._saver
            except Exception as exc:
                logger.warning(
                    "AsyncPostgresSaver unavailable (%s); falling back to MemorySaver.",
                    type(exc).__name__,
                )
                if self._pool is not None:
                    await self._pool.close()
                    self._pool = None

        self._saver = MemorySaver()
        return self._saver

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
        self._saver = None
