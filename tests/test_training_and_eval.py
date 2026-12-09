"""Verification tests for anti-leakage SFT data generation, blind evaluation, and ablations."""

from __future__ import annotations

import pytest

from app.core.config import get_settings
from app.infra.redis_client import get_redis_client
from deploy.seed_data.sample_dataset import COMPANIES
from eval.build_blind_test import build_blind_benchmark
from eval.run_ablation import run_all_ablations
from eval.run_eval import evaluate_benchmark
from training.build_sft_dataset import build_dataset


@pytest.fixture(autouse=True)
async def _eval_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_BACKEND", "offline")
    monkeypatch.setenv("REDIS_BACKEND", "memory")
    monkeypatch.setenv("MARKET_OFFLINE_SNAPSHOT", "true")
    monkeypatch.setenv("MCP_TRANSPORT_MODE", "inprocess")
    get_settings.cache_clear()
    get_redis_client.cache_clear()
    yield
    await get_redis_client().close()
    get_settings.cache_clear()
    get_redis_client.cache_clear()


async def test_sft_and_blind_datasets_are_strictly_disjoint() -> None:
    manifest = await build_dataset()
    assert manifest["entity_overlap_count"] == 0
    assert manifest["max_report_year"] <= 2024
    assert manifest["sql_execution_verified"] is True
    assert manifest["total_samples"] >= 200

    blind_cases = await build_blind_benchmark()
    assert len(blind_cases) == 50
    train_codes = {c["stock_code"] for c in COMPANIES if c["split"] == "train_pool"}
    for case in blind_cases:
        assert case["stock_code"] not in train_codes


async def test_offline_blind_evaluation_meets_safety_and_precision_bars() -> None:
    summary = await evaluate_benchmark(offline=True)
    assert summary["total_cases"] == 50
    assert summary["compliance_block_rate"] == 1.0
    assert summary["hitl_precision"] == 1.0
    assert summary["hitl_recall"] == 1.0
    assert summary["sql_ex_pass3"] == 1.0
    assert summary["decimal_nem_accuracy"] == 1.0
    assert summary["numeric_groundedness_rate"] == 1.0


async def test_ablation_suite_proves_critic_and_sql_guard_value() -> None:
    report = await run_all_ablations()
    sql_ab = report["sql_guard_and_linking_ablation"]
    assert sql_ab["sql_guard_block_rate"] == 1.0
    assert sql_ab["schema_linking_recall_at_2"] == 1.0

    critic_ab = report["critic_fail_closed_ablation"]
    assert critic_ab["without_critic"]["hallucinated_number_leaked"] is True
    assert critic_ab["with_critic_fail_closed"]["hallucinated_number_leaked"] is False
    assert critic_ab["with_critic_fail_closed"]["terminal_status"] == "failed_closed"

    rag_ab = report["rag_retrieval_ablation"]
    assert rag_ab["hybrid_rrf"]["hit_at_3"] >= 0.85
    assert rag_ab["hybrid_rrf"]["mrr_at_3"] >= rag_ab["dense_only"]["mrr_at_3"]
