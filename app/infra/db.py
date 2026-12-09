"""Lazy, role-separated PostgreSQL pools and the hybrid-retrieval repository."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from app.core.config import get_settings
from app.infra.retrieval import compute_rrf_fusion, embed_texts, tokenize

if TYPE_CHECKING:
    from psycopg_pool import AsyncConnectionPool


class Database:
    """Open each pool independently. The SQL tool never opens the app pool."""

    def __init__(self) -> None:
        self.app_pool: AsyncConnectionPool | None = None
        self.readonly_pool: AsyncConnectionPool | None = None
        self._lock = asyncio.Lock()

    async def _open_pool(self, *, readonly: bool) -> AsyncConnectionPool:
        from psycopg.conninfo import conninfo_to_dict
        from psycopg.rows import dict_row
        from psycopg_pool import AsyncConnectionPool

        settings = get_settings()
        dsn = settings.pg_readonly_dsn if readonly else settings.pg_app_dsn
        kwargs: dict[str, Any] = {"row_factory": dict_row}
        if readonly:
            if conninfo_to_dict(dsn).get("user") != "fin_readonly":
                raise ValueError("PG_READONLY_DSN must explicitly specify the fin_readonly role")
            kwargs["options"] = (
                "-c default_transaction_read_only=on -c statement_timeout=5000 "
                "-c search_path=pg_catalog,fin_data"
            )
        elif conninfo_to_dict(dsn).get("user") == "fin_readonly":
            raise ValueError("PG_APP_DSN must specify the separate application role")
        pool = AsyncConnectionPool(
            dsn,
            min_size=1,
            max_size=settings.db_pool_max_size,
            kwargs=kwargs,
            open=False,
            timeout=5,
            name="financial-readonly" if readonly else "application",
        )
        try:
            await pool.open(wait=True, timeout=5)
        except BaseException:
            await pool.close()
            raise
        return pool

    async def get_readonly_pool(self) -> AsyncConnectionPool:
        async with self._lock:
            if self.readonly_pool is None:
                self.readonly_pool = await self._open_pool(readonly=True)
            return self.readonly_pool

    async def get_app_pool(self) -> AsyncConnectionPool:
        async with self._lock:
            if self.app_pool is None:
                self.app_pool = await self._open_pool(readonly=False)
            return self.app_pool

    async def close(self) -> None:
        async with self._lock:
            pools = [pool for pool in (self.app_pool, self.readonly_pool) if pool is not None]
            await asyncio.gather(*(pool.close() for pool in pools))
            self.app_pool = self.readonly_pool = None


database = Database()


async def write_audit_log(
    thread_id: str,
    user_id: str,
    event_type: str,
    payload: dict[str, Any],
) -> None:
    """Commit one append-only audit event. Surface failures to the caller."""
    from psycopg.types.json import Jsonb

    pool = await database.get_app_pool()
    async with pool.connection() as conn:
        await conn.execute(
            "INSERT INTO app_meta.audit_logs (thread_id, user_id, event_type, payload) "
            "VALUES (%s, %s, %s, %s)",
            (thread_id, user_id, event_type, Jsonb(payload)),
        )


@dataclass(frozen=True, slots=True)
class DocumentFilters:
    stock_code: str | None = None
    report_year: int | None = None
    doc_type: str | None = None

    def active(self) -> dict[str, str | int]:
        fields = {
            "stock_code": self.stock_code,
            "report_year": self.report_year,
            "doc_type": self.doc_type,
        }
        return {name: value for name, value in fields.items() if value is not None}


class VectorStoreRepository(Protocol):
    async def search(
        self,
        query: str,
        filters: DocumentFilters,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Return scored evidence with chunk_id, cite_id, source and document metadata."""
        ...


def ranked_chunks(
    rows: dict[int, dict[str, Any]],
    dense: list[int],
    sparse: list[int],
    top_k: int,
) -> list[dict[str, Any]]:
    scores = compute_rrf_fusion(dense, sparse)
    return [
        {**rows[key], "cite_id": f"doc:{key}", "rrf_score": scores[key]}
        for key in list(scores)[:top_k]
    ]


def candidate_limit(top_k: int) -> int:
    return min(400, max(20, 4 * top_k))


class PgVectorRepository:
    async def search(
        self,
        query: str,
        filters: DocumentFilters,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Retrieve bounded cosine and OR-lexical candidate lists in one SQL snapshot."""
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms:
            return []
        (vector,) = await embed_texts([query])
        active_filters = filters.active()
        # Column names are fixed dataclass fields. Filter values stay bound parameters.
        predicate = "".join(f" AND {name} = %({name})s" for name in active_filters)
        query_sql = f"""
            WITH dense AS (
                SELECT chunk_id, embedding <=> %(vector)s::public.vector AS distance
                FROM app_meta.doc_chunks WHERE embedding IS NOT NULL {predicate}
                ORDER BY embedding <=> %(vector)s::public.vector LIMIT %(limit)s
            ), sparse AS (
                SELECT chunk_id, ts_rank_cd(search_tokens, q) AS relevance
                FROM app_meta.doc_chunks, to_tsquery('simple', %(terms)s) AS q
                WHERE search_tokens @@ q {predicate}
                ORDER BY relevance DESC, chunk_id LIMIT %(limit)s
            ), candidates AS (
                SELECT chunk_id, 'dense' AS channel, distance AS sort_key FROM dense
                UNION ALL
                SELECT chunk_id, 'sparse', -relevance FROM sparse
            )
            SELECT c.channel, d.chunk_id, d.stock_code, d.company_name, d.report_year,
                   d.report_period, d.scope, d.doc_type, d.section_title, d.page_no,
                   d.source, d.content
            FROM candidates c JOIN app_meta.doc_chunks d USING (chunk_id)
            ORDER BY c.channel, c.sort_key, c.chunk_id
        """
        params = {
            **active_filters,
            "vector": json.dumps(vector, allow_nan=False),
            "terms": " | ".join(terms),
            "limit": candidate_limit(top_k),
        }
        pool = await database.get_app_pool()
        async with pool.connection() as conn:
            # pgvector 0.8+ can expand the HNSW scan when metadata excludes early hits.
            await conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            cursor = await conn.execute(query_sql, params)
            candidates = await cursor.fetchall()
        rows: dict[int, dict[str, Any]] = {}
        ranks: dict[str, list[int]] = {"dense": [], "sparse": []}
        for row in candidates:
            channel = row.pop("channel")
            key = row["chunk_id"]
            rows[key] = row
            ranks[channel].append(key)
        return ranked_chunks(rows, ranks["dense"], ranks["sparse"], top_k)


class MilvusVectorRepository:
    """Extension point for deployments above 10M chunks.

    Backfill a collection keyed by PostgreSQL chunk_id with the same vectors,
    searchable text and stock_code/year/doc_type scalar indexes. Apply metadata
    filters in both Milvus searches, fuse candidate IDs with ranked_chunks and
    hydrate authoritative text/provenance from PostgreSQL. Dual-write changes
    and compare filtered recall on the frozen blind set before switching reads.
    """

    async def search(
        self,
        query: str,
        filters: DocumentFilters,
        top_k: int,
    ) -> list[dict[str, Any]]:
        raise NotImplementedError("Implement the Milvus adapter before selecting this backend")
