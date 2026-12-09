"""End-to-end live verification against real PostgreSQL 16 (pgvector), Redis 7, and AsyncPostgresSaver.

Run after `docker compose --env-file .env -f deploy/docker-compose.yml up -d` and `python -m deploy.seed_data.seed_db`:
    python -m deploy.verify_live_stack
"""

from __future__ import annotations

import asyncio
import json
import sys
from uuid import uuid4

from langgraph.types import Command
from psycopg import errors as pg_errors

from app.agents.graph import build_financial_graph
from app.agents.state import make_initial_state
from app.core.config import Settings
from app.infra.checkpointer import CheckpointerManager
from app.infra.db import database
from app.infra.llm_gateway import LLMGateway
from app.infra.observability import ObservabilityManager
from app.infra.redis_client import RedisClient
from app.mcp_servers import fin_market_server, fin_rag_server, fin_sql_server
from app.mcp_servers.client import MCPToolHub


async def verify_live_stack() -> dict:
    cfg = Settings(
        data_backend="postgres",
        redis_backend="redis",
        market_offline_snapshot=True,
        mcp_transport_mode="inprocess",
    )
    results: dict = {}

    # 1. Verify fin_readonly database-level RBAC & read-only enforcement
    ro_pool = await database.get_readonly_pool()
    async with ro_pool.connection() as conn:
        cur = await conn.execute("SELECT COUNT(*) AS cnt FROM fin_data.companies")
        row = await cur.fetchone()
        assert row and row["cnt"] == 30, f"Expected 30 seeded companies, got {row}"
        results["pg_companies_count"] = row["cnt"]

        # Confirm fin_readonly is denied access to app_meta.audit_logs
        audit_denied = False
        try:
            await conn.execute("SELECT * FROM app_meta.audit_logs LIMIT 1")
        except pg_errors.InsufficientPrivilege:
            audit_denied = True
            await conn.rollback()
        assert audit_denied, "SECURITY FAILURE: fin_readonly could read app_meta.audit_logs!"

        # Confirm fin_readonly cannot write to fin_data
        write_denied = False
        try:
            await conn.execute("DELETE FROM fin_data.companies WHERE stock_code = '300750'")
        except (pg_errors.ReadOnlySqlTransaction, pg_errors.InsufficientPrivilege):
            write_denied = True
            await conn.rollback()
        assert write_denied, "SECURITY FAILURE: fin_readonly could mutate fin_data!"

    results["pg_readonly_rbac_verified"] = True

    # 2. Verify real PgVectorRepository hybrid retrieval (pgvector HNSW + jieba tsvector + RRF)
    rag_hits = await fin_rag_server.search_financial_docs(
        query="亿纬锂能 经营现金流 资本开支 剪刀差 授信额度",
        stock_code="300014",
        report_year=2025,
        top_k=3,
    )
    assert len(rag_hits) >= 2, f"Expected pgvector hybrid hits, got {rag_hits}"
    assert rag_hits[0]["retrieval_backend"] == "postgres"
    results["pgvector_hybrid_hits"] = len(rag_hits)

    # 3. Verify real SQL tool over PostgreSQL fin_readonly
    sql_res = await fin_sql_server.query_financial_sql(
        natural_intent="查询亿纬锂能2025年合并年报营收与现金流",
        sql=(
            "SELECT stock_code, report_year, report_period, scope, revenue, operating_cash_flow, capex "
            "FROM fin_data.financial_statements "
            "WHERE stock_code = '300014' AND report_year = 2025 AND report_period = 'FY' AND scope = 'consolidated'"
        ),
    )
    assert sql_res["success"] is True and sql_res["source"] == "postgres:fin_data"
    assert len(sql_res["rows"]) == 1
    results["pg_sql_source"] = sql_res["source"]

    # 4. Verify real Redis 7 caching, distributed lock, and Lua token bucket
    redis = RedisClient(cfg.redis_url, backend="redis")
    try:
        tok = await redis.acquire_lock("live-verify-lock", ttl=10)
        assert tok is not None
        assert await redis.acquire_lock("live-verify-lock", ttl=10) is None
        assert await redis.release_lock("live-verify-lock", tok) is True
        assert await redis.consume_token("live-verify-user", capacity=5, refill_per_second=1.0) is True
        mkt1 = await fin_market_server.get_market_snapshot("300014")
        mkt2 = await fin_market_server.get_market_snapshot("300014")
        assert mkt1["ok"] is True and mkt2["cache_hit"] is True
        results["redis_live_verified"] = True
    finally:
        await redis.close()

    # 5. Verify REAL AsyncPostgresSaver cross-restart HITL durability + immutable audit_logs
    tid = f"pg-live-{uuid4().hex[:10]}"
    obs = ObservabilityManager(cfg)
    hub = MCPToolHub("inprocess")
    llm = LLMGateway(cfg, offline_mode=True)

    # Process 1: Run until HITL interrupt, persist to PostgreSQL, then CLOSE pool!
    cp1 = CheckpointerManager(cfg)
    saver1 = await cp1.open()
    assert type(saver1).__name__ == "AsyncPostgresSaver", f"Expected AsyncPostgresSaver, got {type(saver1)}"
    graph1 = build_financial_graph(checkpointer=saver1, llm_gateway=llm, mcp_hub=hub, observability=obs)
    state = make_initial_state(
        thread_id=tid,
        user_id="live-rm-01",
        user_role="credit_analyst",
        user_query="分析亿纬锂能(300014)2025年经营性现金流与资本开支剪刀差及存量授信敞口风险",
    )
    paused = await graph1.ainvoke(state, config={"configurable": {"thread_id": tid}})
    assert "__interrupt__" in paused, "Expected HITL interrupt before commit!"
    await cp1.close()

    # Process 2: Open brand-new pool & freshly compiled graph -> resume from PostgreSQL!
    cp2 = CheckpointerManager(cfg)
    saver2 = await cp2.open()
    graph2 = build_financial_graph(checkpointer=saver2, llm_gateway=llm, mcp_hub=hub, observability=obs)
    done = await graph2.ainvoke(
        Command(resume={"action": "approve", "reviewer_id": "live-approver-1", "comment": "PostgreSQL 断点恢复核验通过"}),
        config={"configurable": {"thread_id": tid}},
    )
    assert done["status"] == "completed"
    assert "live-approver-1" in done["final_report"]
    await cp2.close()

    # Verify rows exist in PostgreSQL checkpoints & immutable app_meta.audit_logs
    app_pool = await database.get_app_pool()
    async with app_pool.connection() as conn:
        cp_cur = await conn.execute(
            "SELECT COUNT(*) AS cnt FROM langgraph_cp.checkpoints WHERE thread_id = %s", (tid,)
        )
        cp_row = await cp_cur.fetchone()
        aud_cur = await conn.execute(
            "SELECT event_type FROM app_meta.audit_logs WHERE thread_id = %s ORDER BY audit_id",
            (tid,),
        )
        aud_rows = await aud_cur.fetchall()

    results["pg_checkpointer_class"] = "AsyncPostgresSaver"
    results["pg_checkpoints_persisted"] = cp_row["cnt"] if cp_row else 0
    results["pg_audit_events"] = [r["event_type"] for r in aud_rows]
    assert results["pg_checkpoints_persisted"] >= 1
    assert {"SQL_EXEC", "HITL_INTERRUPT", "HITL_RESUME", "FINAL_REPORT"} <= set(
        results["pg_audit_events"]
    )

    await database.close()
    return results


def main() -> None:
    import os

    os.environ["DATA_BACKEND"] = "postgres"
    os.environ["REDIS_BACKEND"] = "redis"
    from app.core.config import get_settings
    from app.infra.redis_client import get_redis_client

    get_settings.cache_clear()
    get_redis_client.cache_clear()

    loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    with asyncio.Runner(loop_factory=loop_factory) as runner:
        out = runner.run(verify_live_stack())
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
