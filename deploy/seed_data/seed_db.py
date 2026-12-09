"""Seed the complete synthetic dataset in one PostgreSQL transaction.

Run from the project root with python -m deploy.seed_data.seed_db.
Database-generated IDs are preserved on reruns. No rows are deleted.
"""

import argparse
import asyncio
import json
import sys

from psycopg import AsyncConnection, AsyncCursor, sql

from app.core.config import get_settings
from app.infra.retrieval import embed_texts, tokenize
from deploy.seed_data.sample_dataset import (
    COMPANIES,
    CREDIT_FACILITIES,
    DOC_CHUNKS,
    FINANCIAL_STATEMENTS,
)


async def _prepare_chunks(batch_size: int) -> list[dict]:
    chunks = []
    for start in range(0, len(DOC_CHUNKS), batch_size):
        batch = DOC_CHUNKS[start : start + batch_size]
        embeddings = await embed_texts([doc["content"] for doc in batch])
        for doc, embedding in zip(batch, embeddings, strict=True):
            chunks.append(
                {
                    **doc,
                    "search_tokens": " ".join(tokenize(doc["content"])),
                    "embedding": json.dumps(embedding, allow_nan=False, separators=(",", ":")),
                }
            )
    return chunks


async def _upsert(
    cursor: AsyncCursor,
    schema: str,
    table: str,
    rows: list[dict],
    generated_id: str,
    natural_key: tuple[str, ...],
) -> None:
    columns = [col for col in rows[0] if col != generated_id]
    assignments = [
        sql.SQL("{} = EXCLUDED.{}").format(sql.Identifier(col), sql.Identifier(col))
        for col in columns
        if col not in natural_key
    ]
    parameters = []
    for col in columns:
        parameter = sql.Placeholder(col)
        if col == "search_tokens":
            parameter = sql.SQL("to_tsvector('pg_catalog.simple', {})").format(parameter)
        elif col == "embedding":
            parameter = sql.SQL("{}::public.vector").format(parameter)
        parameters.append(parameter)
    stmt = sql.SQL("INSERT INTO {} ({}) VALUES ({}) ON CONFLICT ({}) DO UPDATE SET {}").format(
        sql.Identifier(schema, table),
        sql.SQL(", ").join(map(sql.Identifier, columns)),
        sql.SQL(", ").join(parameters),
        sql.SQL(", ").join(map(sql.Identifier, natural_key)),
        sql.SQL(", ").join(assignments),
    )
    await cursor.executemany(stmt, rows)


async def seed(batch_size: int = 32) -> dict[str, int]:
    if not 1 <= batch_size <= 256:
        raise ValueError("embedding batch size must be in [1, 256]")
    # A remote model failure must leave the previously committed dataset intact.
    chunks = await _prepare_chunks(batch_size)
    dsn = get_settings().pg_app_dsn
    async with await AsyncConnection.connect(dsn, connect_timeout=8) as connection:
        async with connection.cursor() as cursor:
            await _upsert(cursor, "fin_data", "companies", COMPANIES, "company_id", ("stock_code",))
            await _upsert(
                cursor,
                "fin_data",
                "financial_statements",
                FINANCIAL_STATEMENTS,
                "id",
                ("stock_code", "report_year", "report_period", "scope"),
            )
            await _upsert(
                cursor,
                "fin_data",
                "credit_facilities",
                CREDIT_FACILITIES,
                "facility_id",
                ("source_key",),
            )
            await _upsert(
                cursor,
                "app_meta",
                "doc_chunks",
                chunks,
                "chunk_id",
                (
                    "source",
                    "stock_code",
                    "report_year",
                    "report_period",
                    "scope",
                    "doc_type",
                    "section_title",
                    "page_no",
                ),
            )
    return {
        "companies": len(COMPANIES),
        "financial_statements": len(FINANCIAL_STATEMENTS),
        "credit_facilities": len(CREDIT_FACILITIES),
        "doc_chunks": len(chunks),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-batch-size", type=int, default=32, metavar="N")
    args = parser.parse_args()
    loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    with asyncio.Runner(loop_factory=loop_factory) as runner:
        counts = runner.run(seed(args.embedding_batch_size))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
