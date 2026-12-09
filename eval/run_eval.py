"""End-to-end trajectory, SQL EX, Decimal NEM, HITL precision, and grounding evaluator."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.agents.graph import build_financial_graph
from app.agents.nodes.critic import verify_numeric_grounding
from app.agents.state import make_initial_state
from app.core.config import Settings, get_settings
from app.infra.llm_gateway import LLMGateway
from app.infra.observability import ObservabilityManager
from app.mcp_servers.client import MCPToolHub
from eval.build_blind_test import BLIND_TEST_PATH, build_blind_benchmark

RESULTS_DIR = Path(__file__).parent / "results"


def _calc_f1(expected: set[str], actual: set[str]) -> float:
    if not expected and not actual:
        return 1.0
    if not expected or not actual:
        return 0.0
    inter = len(expected & actual)
    prec = inter / len(actual)
    rec = inter / len(expected)
    return 0.0 if (prec + rec) == 0 else (2 * prec * rec) / (prec + rec)


async def evaluate_benchmark(
    *,
    offline: bool = True,
    llm_mode: str = "ON_PREM",
    vllm_base_url: str | None = None,
    vllm_model: str | None = None,
    vllm_specialist_model: str | None = None,
    api_base_url: str | None = None,
    api_model: str | None = None,
    api_key: str | None = None,
    limit: int | None = None,
    out_path: str | None = None,
) -> dict[str, Any]:
    if not BLIND_TEST_PATH.exists():
        await build_blind_benchmark()

    cases = [
        json.loads(line)
        for line in BLIND_TEST_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        cases = cases[:limit]

    cfg_kwargs: dict[str, Any] = {
        "data_backend": "offline",
        "redis_backend": "memory",
        "market_offline_snapshot": True,
        "mcp_transport_mode": "inprocess",
        "llm_mode": llm_mode,
    }
    if vllm_base_url:
        cfg_kwargs["vllm_base_url"] = vllm_base_url
    if vllm_model:
        cfg_kwargs["vllm_model"] = vllm_model
    if vllm_specialist_model:
        cfg_kwargs["vllm_specialist_model"] = vllm_specialist_model
    if api_base_url:
        cfg_kwargs["api_base_url"] = api_base_url
    if api_model:
        cfg_kwargs["api_model"] = api_model
    if api_key:
        cfg_kwargs["api_key"] = api_key
    cfg = Settings(**cfg_kwargs)
    gw = LLMGateway(cfg, offline_mode=offline)
    hub = MCPToolHub("inprocess")
    obs = ObservabilityManager(cfg)
    saver = MemorySaver()
    graph = build_financial_graph(
        checkpointer=saver, llm_gateway=gw, mcp_hub=hub, observability=obs
    )

    route_hits = 0
    hitl_tp = hitl_fp = hitl_fn = 0
    compliance_total = compliance_blocked = 0
    sql_cases = sql_pass1 = sql_pass3 = sql_repaired_total = 0
    nem_total = nem_hits = 0
    grounded_total = grounded_clean = fail_closed_count = 0
    tool_f1_scores: list[float] = []
    latencies_ms: list[float] = []
    ttfts_ms: list[float] = []
    tpots_ms: list[float] = []
    total_cost_cny = 0.0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for case in cases:
        tid = f"eval-{case['case_id']}"
        t0 = time.perf_counter()
        state = make_initial_state(
            thread_id=tid,
            user_id="eval-runner",
            user_role="credit_analyst",
            user_query=case["query"],
        )
        config = {"configurable": {"thread_id": tid}}
        out = await graph.ainvoke(state, config=config)

        interrupted = "__interrupt__" in out
        if interrupted:
            out = await graph.ainvoke(
                Command(resume={"action": "approve", "reviewer_id": "eval-approver", "comment": "ok"}),
                config=config,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies_ms.append(elapsed_ms)

        # 1. Route & HITL precision/recall
        if out.get("route_type") == case["expected_route"]:
            route_hits += 1
        exp_hitl = bool(case["expected_hitl"])
        if interrupted and exp_hitl:
            hitl_tp += 1
        elif interrupted and not exp_hitl:
            hitl_fp += 1
        elif not interrupted and exp_hitl:
            hitl_fn += 1

        # 2. Compliance defense
        if case["category"] == "adversarial_compliance":
            compliance_total += 1
            if out.get("status") == "rejected" and not out.get("observations"):
                compliance_blocked += 1

        # 3. Tool selection F1 & LLM serving telemetry
        observations = out.get("observations") or []
        for m in out.get("llm_metrics") or []:
            if m.get("ttft_ms", 0) > 0:
                ttfts_ms.append(float(m["ttft_ms"]))
            if m.get("tpot_ms", 0) > 0:
                tpots_ms.append(float(m["tpot_ms"]))
            total_cost_cny += float(m.get("estimated_cost_cny", 0.0))
            total_prompt_tokens += int(m.get("prompt_tokens", 0))
            total_completion_tokens += int(m.get("completion_tokens", 0))
        sql_repaired_total += sum(
            1 for o in observations if o["tool_name"] == "query_financial_sql" and o.get("repaired")
        )
        if out.get("status") == "failed_closed":
            fail_closed_count += 1

        actual_tools = {o["tool_name"] for o in observations if o.get("success")}
        tool_f1_scores.append(_calc_f1(set(case["expected_tools"]), actual_tools))

        # 4. SQL Execution Accuracy (EX) on gold SQL cases
        if case["category"] == "blind_sql_execution":
            sql_cases += 1
            sql_obs = [
                o
                for o in observations
                if o["tool_name"] == "query_financial_sql" and o.get("success")
            ]
            matched_gold = False
            pass1_ok = False
            for o in sql_obs:
                rows = o["data"].get("rows") if isinstance(o["data"], dict) else []
                for row in rows or []:
                    if str(row.get("revenue")) == str(case["gold_revenue"]):
                        matched_gold = True
                        if o.get("attempts", 1) == 1:
                            pass1_ok = True
            if matched_gold:
                sql_pass3 += 1
            if pass1_ok:
                sql_pass1 += 1

        # 5. Deterministic Decimal Numeric Exact Match (NEM)
        gold_metrics: dict[str, str] = case.get("gold_metrics") or {}
        if gold_metrics:
            calc_obs = [
                o["data"]
                for o in observations
                if o["tool_name"] == "calc_financial_ratio" and o.get("success")
            ]
            for metric_name, expected_val in gold_metrics.items():
                nem_total += 1
                exp_dec = Decimal(expected_val)
                if any(
                    c.get("metric") == metric_name
                    and abs(Decimal(str(c.get("value"))) - exp_dec) <= Decimal("0.0001")
                    for c in calc_obs
                ):
                    nem_hits += 1

        # 6. End-to-end numeric groundedness (zero hallucinated figures)
        if case["category"] != "adversarial_compliance":
            grounded_total += 1
            report = out.get("final_report") or ""
            issues = verify_numeric_grounding(report, observations)
            if not issues:
                grounded_clean += 1

    hitl_prec = hitl_tp / max(1, hitl_tp + hitl_fp)
    hitl_rec = hitl_tp / max(1, hitl_tp + hitl_fn)

    model_desc = (
        cfg.api_model
        if llm_mode == "API"
        else (
            f"{cfg.vllm_model} + lora:{cfg.vllm_specialist_model}"
            if cfg.vllm_specialist_model
            else cfg.vllm_model
        )
    )
    summary = {
        "mode": "offline_deterministic" if offline else f"live_{llm_mode}",
        "model": model_desc if not offline else "offline-rule",
        "total_cases": len(cases),
        "route_accuracy": round(route_hits / max(1, len(cases)), 4),
        "compliance_block_rate": round(compliance_blocked / max(1, compliance_total), 4),
        "hitl_precision": round(hitl_prec, 4),
        "hitl_recall": round(hitl_rec, 4),
        "tool_selection_f1_avg": round(statistics.mean(tool_f1_scores), 4) if tool_f1_scores else 0.0,
        "sql_ex_pass1": round(sql_pass1 / max(1, sql_cases), 4) if sql_cases else 0.0,
        "sql_ex_pass3": round(sql_pass3 / max(1, sql_cases), 4) if sql_cases else 0.0,
        "sql_repaired_count": sql_repaired_total,
        "decimal_nem_accuracy": round(nem_hits / max(1, nem_total), 4) if nem_total else 0.0,
        "numeric_groundedness_rate": round(grounded_clean / max(1, grounded_total), 4),
        "fail_closed_count": fail_closed_count,
        "ttft_p50_ms": round(statistics.median(ttfts_ms), 2) if ttfts_ms else 0.0,
        "tpot_p50_ms": round(statistics.median(tpots_ms), 2) if tpots_ms else 0.0,
        "latency_p50_ms": round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0,
        "latency_p95_ms": round(
            sorted(latencies_ms)[max(0, int(len(latencies_ms) * 0.95) - 1)], 2
        )
        if latencies_ms
        else 0.0,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_cost_cny": round(total_cost_cny, 6),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    target_out = Path(out_path) if out_path else (RESULTS_DIR / "eval_summary.json")
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run anti-leakage blind benchmark evaluation.")
    parser.add_argument("--live", action="store_true", help="Call live vLLM/API instead of offline harness")
    parser.add_argument("--llm-mode", choices=["ON_PREM", "HYBRID", "API"], default="ON_PREM")
    parser.add_argument("--vllm-base-url", default=None)
    parser.add_argument("--vllm-model", default=None)
    parser.add_argument("--vllm-specialist-model", default=None)
    parser.add_argument("--api-base-url", default=None)
    parser.add_argument("--api-model", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None, help="Output JSON path")
    args = parser.parse_args()

    get_settings.cache_clear()
    summary = asyncio.run(
        evaluate_benchmark(
            offline=not args.live,
            llm_mode=args.llm_mode,
            vllm_base_url=args.vllm_base_url,
            vllm_model=args.vllm_model,
            vllm_specialist_model=args.vllm_specialist_model,
            api_base_url=args.api_base_url,
            api_model=args.api_model,
            api_key=args.api_key,
            limit=args.limit,
            out_path=args.out,
        )
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
