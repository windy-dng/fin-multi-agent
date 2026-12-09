"""Filtered Chinese report retrieval for the fin-rag MCP server."""

from __future__ import annotations

import asyncio
import logging
import math
from collections import Counter
from functools import lru_cache
from typing import Any

from app.core.config import get_settings
from app.infra.db import (
    DocumentFilters,
    PgVectorRepository,
    VectorStoreRepository,
    candidate_limit,
    ranked_chunks,
)
from app.infra.retrieval import (
    compute_rrf_fusion as compute_rrf_fusion,
)
from app.infra.retrieval import deterministic_embedding, tokenize
from app.mcp_servers.runtime import create_server, run_server

mcp = create_server("fin-rag-mcp")
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1024)
def _term_counts(content: str) -> Counter[str]:
    return Counter(tokenize(content))


class SampleVectorRepository:
    """Exact cosine + BM25 over the metadata-matched synthetic corpus."""

    async def search(
        self,
        query: str,
        filters: DocumentFilters,
        top_k: int,
    ) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._search, query, filters, top_k)

    @staticmethod
    def _search(query: str, filters: DocumentFilters, top_k: int) -> list[dict[str, Any]]:
        from deploy.seed_data.sample_dataset import DOC_CHUNKS

        selected = filters.active()
        rows = {
            row["chunk_id"]: row
            for row in DOC_CHUNKS
            if all(row[column] == value for column, value in selected.items())
        }
        terms = set(tokenize(query))
        if not rows or not terms:
            return []
        vector = deterministic_embedding(query)
        counts = {key: _term_counts(row["content"]) for key, row in rows.items()}
        avg_length = sum(c.total() for c in counts.values()) / len(rows)
        frequencies = {term: sum(term in c for c in counts.values()) for term in terms}
        idf = {
            term: math.log1p((len(rows) - count + 0.5) / (count + 0.5))
            for term, count in frequencies.items()
        }
        dense: dict[int, float] = {}
        sparse: dict[int, float] = {}
        for key, counter in counts.items():
            doc_vector = deterministic_embedding(rows[key]["content"])
            dense[key] = sum(x * y for x, y in zip(vector, doc_vector, strict=True))
            length_penalty = 1.2 * (0.25 + 0.75 * counter.total() / avg_length)
            lexical = math.fsum(
                idf[term] * counter[term] * 2.2 / (counter[term] + length_penalty)
                for term in terms
                if term in counter
            )
            if lexical > 0:
                sparse[key] = lexical
        limit = candidate_limit(top_k)
        dense_ids = sorted(dense, key=lambda key: (-dense[key], key))[:limit]
        sparse_ids = sorted(sparse, key=lambda key: (-sparse[key], key))[:limit]
        return ranked_chunks(rows, dense_ids, sparse_ids, top_k)


@lru_cache(maxsize=1)
def _cross_encoder(model: str) -> Any:
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model, device="cpu", local_files_only=True)


def _rerank(model: str, query: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    try:
        encoder = _cross_encoder(model)
        scores = encoder.predict([(query, row["content"]) for row in rows], show_progress_bar=False)
        ranked = [
            {**row, "rerank_score": float(score)} for row, score in zip(rows, scores, strict=True)
        ]
        if not all(math.isfinite(row["rerank_score"]) for row in ranked):
            raise ValueError("Reranker returned a non-finite score")
    except (ImportError, OSError, ValueError, RuntimeError):
        logger.warning("CrossEncoder unavailable; using reciprocal-rank fusion", exc_info=True)
        return rows
    return sorted(ranked, key=lambda row: row["rerank_score"], reverse=True)


@mcp.tool()
async def search_financial_docs(
    query: str,
    stock_code: str | None = None,
    report_year: int | None = None,
    doc_type: str | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve cited Chinese report excerpts with optional ticker/year/document-type filters."""
    query = query.strip()
    if not 1 <= len(query) <= 4096:
        raise ValueError("query length must be between 1 and 4096 characters")
    if not 1 <= top_k <= 50:
        raise ValueError("top_k must be between 1 and 50")
    settings = get_settings()
    repo: VectorStoreRepository
    if settings.data_backend == "offline":
        repo = SampleVectorRepository()
    else:
        repo = PgVectorRepository()
    rows = await repo.search(
        query,
        DocumentFilters(stock_code, report_year, doc_type),
        top_k * 2 if settings.reranker_model else top_k,
    )
    if settings.reranker_model and rows:
        rows = await asyncio.to_thread(_rerank, settings.reranker_model, query, rows)
    return [{**row, "retrieval_backend": settings.data_backend} for row in rows[:top_k]]


if __name__ == "__main__":
    run_server(mcp)
