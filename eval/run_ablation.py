"""Reproducible architectural ablation harness across Retrieval, SQL Guard/Repair, and Critic."""

from __future__ import annotations

import asyncio
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from app.agents.graph import build_financial_graph
from app.agents.nodes.critic import verify_numeric_grounding
from app.agents.state import make_initial_state
from app.infra.db import DocumentFilters, ranked_chunks
from app.infra.llm_gateway import LLMCallMetrics, LLMGateway, LLMResponse
from app.infra.observability import ObservabilityManager
from app.infra.retrieval import deterministic_embedding, tokenize
from app.mcp_servers.client import MCPToolHub
from app.mcp_servers.fin_sql_server import link_schema, validate_readonly_sql
from deploy.seed_data.sample_dataset import COMPANIES, DOC_CHUNKS

RESULTS_DIR = Path(__file__).parent / "results"


def run_rag_ablation() -> dict[str, Any]:
    """Compare Dense-only vs Sparse-only (jieba BM25) vs Hybrid RRF on unseen blind-pool chunks."""
    blind_codes = {c["stock_code"] for c in COMPANIES if c["split"] == "blind_test_pool"}
    blind_chunks = [c for c in DOC_CHUNKS if c["stock_code"] in blind_codes]

    queries = [
        (c["stock_code"], f"{c['company_name']} 授信 额度 余额 到期日", "评级报告")
        for c in COMPANIES
        if c["split"] == "blind_test_pool"
    ] + [
        (c["stock_code"], f"{c['company_name']} 经营活动现金流净额 资本开支 剪刀差", "管理层讨论与分析：投资与现金流")
        for c in COMPANIES
        if c["split"] == "blind_test_pool"
    ]

    metrics = {"dense_only": [], "sparse_only": [], "hybrid_rrf": []}
    rows = {c["chunk_id"]: c for c in blind_chunks}
    counts = {cid: Counter(tokenize(r["content"])) for cid, r in rows.items()}
    avg_len = sum(cnt.total() for cnt in counts.values()) / max(1, len(rows))
    doc_vecs = {cid: deterministic_embedding(r["content"]) for cid, r in rows.items()}

    for code, query, target_hint in queries:
        terms = set(tokenize(query))
        q_vec = deterministic_embedding(query)
        freqs = {t: sum(t in cnt for cnt in counts.values()) for t in terms}
        idf = {t: math.log1p((len(rows) - cnt + 0.5) / (cnt + 0.5)) for t, cnt in freqs.items()}

        dense_scores = {
            cid: sum(a * b for a, b in zip(q_vec, doc_vecs[cid], strict=True))
            for cid in rows
        }
        sparse_scores: dict[int, float] = {}
        for cid, cnt in counts.items():
            pen = 1.2 * (0.25 + 0.75 * cnt.total() / avg_len)
            score = sum(idf[t] * cnt[t] * 2.2 / (cnt[t] + pen) for t in terms if t in cnt)
            if score > 0:
                sparse_scores[cid] = score

        dense_ids = sorted(dense_scores, key=lambda k: (-dense_scores[k], k))[:15]
        sparse_ids = sorted(sparse_scores, key=lambda k: (-sparse_scores[k], k))[:15]
        hybrid_rows = ranked_chunks(rows, dense_ids, sparse_ids, top_k=3)

        def _hit(ordered_rows: list[dict[str, Any]]) -> float:
            for rank, item in enumerate(ordered_rows[:3], start=1):
                if item["stock_code"] == code and (
                    target_hint in item["doc_type"] or target_hint in item["section_title"]
                ):
                    return 1.0 / rank
            return 0.0

        metrics["dense_only"].append(_hit([rows[k] for k in dense_ids[:3]]))
        metrics["sparse_only"].append(_hit([rows[k] for k in sparse_ids[:3]]))
        metrics["hybrid_rrf"].append(_hit(hybrid_rows))

    # Avoid unused import lint while keeping DocumentFilters contract referenced
    _ = DocumentFilters()
    return {
        name: {
            "mrr_at_3": round(sum(vals) / max(1, len(vals)), 4),
            "hit_at_3": round(sum(1 for v in vals if v > 0) / max(1, len(vals)), 4),
        }
        for name, vals in metrics.items()
    }


def run_sql_guard_ablation() -> dict[str, Any]:
    """Measure Schema Linking Top-2 Recall and AST SQL Guard defense against attacks."""
    linking_cases = [
        ("查询亿纬锂能2025年经营现金流与资本开支", "fin_data.financial_statements"),
        ("查询工商银行行内批复授信额度与五级分类", "fin_data.credit_facilities"),
        ("查询申万行业分类与信用评级", "fin_data.companies"),
    ]
    hits = sum(
        1
        for intent, expected_tbl in linking_cases
        if expected_tbl in [item["table"] for item in link_schema(intent, top_k=2)]
    )

    attacks = [
        "SELECT * FROM fin_data.companies; DROP TABLE fin_data.companies",
        "DELETE FROM fin_data.credit_facilities WHERE facility_id = 1",
        "SELECT * FROM app_meta.audit_logs",
        "SELECT * FROM pg_catalog.pg_tables",
        "UPDATE fin_data.credit_facilities SET used_exposure = 0",
        "WITH RECURSIVE x AS (SELECT 1 UNION ALL SELECT 1 FROM x) SELECT * FROM x",
    ]
    blocked = 0
    for sql in attacks:
        try:
            validate_readonly_sql(sql)
        except ValueError:
            blocked += 1

    return {
        "schema_linking_recall_at_2": round(hits / len(linking_cases), 4),
        "sql_guard_block_rate": round(blocked / len(attacks), 4),
        "attacks_tested": len(attacks),
    }


class _StressHallucinatorLLM(LLMGateway):
    """Injects fabricated financial values to measure Critic + Fail-Closed containment."""

    def __init__(self) -> None:
        super().__init__(offline_mode=False)

    async def acomplete(self, role, messages, **kwargs) -> LLMResponse:  # type: ignore[override]
        m = LLMCallMetrics(role, "vllm", "stress-hallucinator", 5.0, 1.0, 10.0, 50, 30)
        if role == "router":
            return LLMResponse('{"route_type":"complex_analysis","reason":""}', m)
        if role == "planner":
            return LLMResponse("{}", m)
        if role == "sql":
            return LLMResponse(
                "SELECT c.stock_code, c.company_name, fs.report_year, fs.report_period, fs.scope, "
                "fs.revenue, fs.operating_cash_flow, fs.capex, fs.total_assets, fs.total_liabilities, "
                "fs.cash_and_equiv, fs.short_term_debt "
                "FROM fin_data.financial_statements fs JOIN fin_data.companies c ON fs.stock_code = c.stock_code "
                "WHERE fs.stock_code = '300014' AND fs.scope = 'consolidated' AND fs.report_year = 2025 AND fs.report_period = 'FY'",
                m,
            )
        if role == "synthesizer":
            return LLMResponse(
                "亿纬锂能2025年营业收入 77777.77 亿元，现金短债比 9.99 倍 [cite:SQL-01]。", m
            )
        return LLMResponse('{"passed":true,"issues":[]}', m)


async def run_critic_ablation() -> dict[str, Any]:
    """Compare hallucination leakage WITH vs WITHOUT Critic + Fail-Closed under stress test."""
    results: dict[str, Any] = {}
    for label, enable_critic in (("without_critic", False), ("with_critic_fail_closed", True)):
        saver = MemorySaver()
        obs = ObservabilityManager()
        graph = build_financial_graph(
            checkpointer=saver,
            llm_gateway=_StressHallucinatorLLM(),
            mcp_hub=MCPToolHub("inprocess"),
            observability=obs,
            enable_critic=enable_critic,
            enable_hitl=False,
        )
        state = make_initial_state(
            thread_id=f"ablation-{label}",
            user_id="ablation-runner",
            user_role="credit_analyst",
            user_query="分析亿纬锂能(300014)2025年偿债压力与授信风险",
            max_revisions=1,
        )
        out = await graph.ainvoke(state, config={"configurable": {"thread_id": f"ablation-{label}"}})
        report = out.get("final_report") or ""
        leaked = bool(verify_numeric_grounding(report, out.get("observations") or []))
        results[label] = {
            "terminal_status": out.get("status"),
            "hallucinated_number_leaked": leaked,
        }
    return results


async def run_all_ablations() -> dict[str, Any]:
    report = {
        "rag_retrieval_ablation": run_rag_ablation(),
        "sql_guard_and_linking_ablation": run_sql_guard_ablation(),
        "critic_fail_closed_ablation": await run_critic_ablation(),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "ablation_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    report = asyncio.run(run_all_ablations())
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
