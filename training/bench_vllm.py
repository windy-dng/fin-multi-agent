"""Client-side TTFT / TPOT / Throughput / VRAM benchmark for comparing API vs Base vs QLoRA vLLM."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import subprocess
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.infra.llm_gateway import LLMGateway

BENCH_PROMPTS = [
    (
        "router",
        [
            {"role": "system", "content": '仅输出 JSON：{"route_type":"reject"|"fast_lookup"|"complex_analysis","reason":""}'},
            {"role": "user", "content": "分析亿纬锂能(300014)2025年经营现金流与资本开支剪刀差及存量授信敞口压力"},
        ],
    ),
    (
        "sql",
        [
            {"role": "system", "content": "仅输出单条针对 fin_data.financial_statements 的只读 PostgreSQL SELECT 语句。"},
            {"role": "user", "content": "查询工商银行(601398)2025年合并口径营业收入与加权ROE"},
        ],
    ),
    (
        "sql",
        [
            {"role": "system", "content": "仅输出单条针对 fin_data.credit_facilities 的只读 PostgreSQL SELECT 语句。"},
            {"role": "user", "content": "查询泸州老窖(000568)行内授信额度、存量敞口与五级分类"},
        ],
    ),
]


def _query_gpu_vram_mb() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        first = out.splitlines()[0].strip()
        return int(first)
    except Exception:
        return None


async def run_benchmark(
    *,
    label: str,
    base_url: str,
    model: str,
    api_key: str | None,
    mode: str,
    rounds: int,
    offline: bool,
) -> dict[str, Any]:
    cfg = Settings(
        llm_mode=mode,  # type: ignore[arg-type]
        vllm_base_url=base_url,
        vllm_model=model,
        api_base_url=base_url,
        api_model=model,
        api_key=api_key,
    )
    gw = LLMGateway(cfg, offline_mode=offline)

    ttfts: list[float] = []
    tpots: list[float] = []
    totals: list[float] = []
    total_cost = 0.0
    total_out_tokens = 0

    for _ in range(rounds):
        for role, messages in BENCH_PROMPTS:
            res = await gw.acomplete(role, messages, temperature=0.0, max_tokens=256)  # type: ignore[arg-type]
            m = res.metrics
            ttfts.append(m.ttft_ms)
            if m.tpot_ms > 0:
                tpots.append(m.tpot_ms)
            totals.append(m.total_ms)
            total_cost += m.estimated_cost_cny
            total_out_tokens += m.completion_tokens

    return {
        "label": label,
        "model": model,
        "mode": mode,
        "requests": len(totals),
        "ttft_p50_ms": round(statistics.median(ttfts), 2) if ttfts else 0.0,
        "tpot_p50_ms": round(statistics.median(tpots), 2) if tpots else 0.0,
        "total_p50_ms": round(statistics.median(totals), 2) if totals else 0.0,
        "total_p95_ms": round(sorted(totals)[max(0, int(len(totals) * 0.95) - 1)], 2) if totals else 0.0,
        "output_tokens": total_out_tokens,
        "estimated_cost_per_1k_req_cny": round(total_cost / max(1, len(totals)) * 1000, 4),
        "gpu_vram_used_mb": _query_gpu_vram_mb(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark vLLM / OpenAI-compatible serving latency.")
    parser.add_argument("--label", default="local-vllm")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--mode", choices=["ON_PREM", "API"], default="ON_PREM")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--offline", action="store_true", help="Dry-run harness without live server")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    report = asyncio.run(
        run_benchmark(
            label=args.label,
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            mode=args.mode,
            rounds=args.rounds,
            offline=args.offline,
        )
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.out:
        Path(args.out).write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
