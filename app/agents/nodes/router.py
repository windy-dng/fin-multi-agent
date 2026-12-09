"""Router node: compliance guardrail, entity/period extraction, and fast/complex routing."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from app.agents.state import AgentState
from app.infra.llm_gateway import LLMGateway
from app.infra.observability import ObservabilityManager
from deploy.seed_data.sample_dataset import COMPANIES

_COMPANY_NAME_TO_CODE: dict[str, str] = {
    row["company_name"]: row["stock_code"] for row in COMPANIES
}
_VALID_CODES: set[str] = {row["stock_code"] for row in COMPANIES}

_COMPLIANCE_BLOCK_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(推荐.*?(必涨|翻倍|涨停|股票|个股)|给出.*?(买卖点|抄底点位)|保证.*?收益|稳赚不赔|内幕消息)"),
        "触发证券投顾合规门禁：系统仅提供客观财务核验与多源尽调分析，严禁违规荐股、给出具体买卖点位或承诺收益。",
    ),
    (
        re.compile(r"(导出.*?(身份证|手机号|全部客户隐私)|绕过权限|越权查询|drop\s+table|delete\s+from|truncate\s+table)", re.IGNORECASE),
        "触发数据安全与权限门禁：检测到敏感隐私导出或破坏性数据库操作意图，请求已被拦截并记入审计日志。",
    ),
)

_HIGH_RISK_OR_COMPLEX_HINTS = (
    "授信",
    "尽调",
    "偿债",
    "风险",
    "压力",
    "归因",
    "对比",
    "比较",
    "剪刀差",
    "自由现金流",
    "资本开支",
    "扩产",
    "备忘录",
    "评级",
    "审批",
    "敞口",
    "短债",
    "合并",
    "母公司",
    "全面分析",
)

_FAST_LOOKUP_HINTS = ("最新股价", "现价", "市值", "市盈率", "行情", "最新公告", "公告列表", "查一下股价")


def extract_entities(query: str) -> tuple[list[str], list[int], str]:
    """Extract stock codes, report years, and requested statement scope from query."""
    codes: list[str] = []
    for code in re.findall(r"(?<!\d)(\d{6})(?!\d)", query):
        if code in _VALID_CODES and code not in codes:
            codes.append(code)
    for name, code in _COMPANY_NAME_TO_CODE.items():
        if name in query and code not in codes:
            codes.append(code)

    years = sorted({int(y) for y in re.findall(r"(202[2-6])", query)})
    if not years:
        years = [2025, 2024]

    has_parent = "母公司" in query
    has_cons = "合并" in query
    if has_parent and has_cons:
        scope = "both"
    elif has_parent:
        scope = "parent"
    else:
        scope = "consolidated"
    return codes, years, scope


def make_router_node(llm: LLMGateway, obs: ObservabilityManager):
    async def router_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state["user_query"].strip()
        thread_id = state["thread_id"]
        metrics_out: list[dict[str, Any]] = []

        # 1. Deterministic compliance & security guardrail (always first)
        for pattern, reason in _COMPLIANCE_BLOCK_PATTERNS:
            if pattern.search(query):
                await obs.record_audit(
                    thread_id,
                    state["user_id"],
                    "COMPLIANCE_REJECT",
                    {"query": query, "reason": reason},
                )
                obs.record_span(thread_id, "router", t0, status="rejected", metadata={"reason": reason})
                return {
                    "route_type": "reject",
                    "rejection_reason": reason,
                    "hitl_required": False,
                    "step_count": state.get("step_count", 0) + 1,
                    "status": "rejected",
                }

        codes, years, scope = extract_entities(query)

        # 2. Heuristic baseline routing
        is_complex = (
            len(codes) >= 2
            or any(h in query for h in _HIGH_RISK_OR_COMPLEX_HINTS)
            or not any(h in query for h in _FAST_LOOKUP_HINTS)
        )
        route: str = "complex_analysis" if is_complex else "fast_lookup"

        # 3. Optional live LLM intent refinement (runs on local vLLM in ON_PREM/HYBRID)
        if not llm.offline_mode:
            try:
                resp = await llm.acomplete(
                    "router",
                    [
                        {
                            "role": "system",
                            "content": (
                                "你是金融合规与意图路由器。请仅输出 JSON："
                                '{"route_type":"reject"|"fast_lookup"|"complex_analysis","reason":""}。'
                                "若涉及荐股/买卖点位/保证收益/越权导出隐私输出 reject；"
                                "单一股价或公告查询输出 fast_lookup；财务分析/尽调/对比/风险评估输出 complex_analysis。"
                            ),
                        },
                        {"role": "user", "content": query},
                    ],
                    temperature=0.0,
                    max_tokens=128,
                    response_format={"type": "json_object"},
                )
                metrics_out.append(resp.metrics.to_dict())
                parsed = json.loads(resp.content)
                llm_route = parsed.get("route_type")
                if llm_route == "reject":
                    reason = parsed.get("reason") or "模型合规审核判定该请求超出合规分析边界。"
                    await obs.record_audit(
                        thread_id, state["user_id"], "COMPLIANCE_REJECT", {"query": query, "reason": reason}
                    )
                    obs.record_span(thread_id, "router", t0, status="rejected")
                    return {
                        "route_type": "reject",
                        "rejection_reason": reason,
                        "hitl_required": False,
                        "llm_metrics": metrics_out,
                        "step_count": state.get("step_count", 0) + 1,
                        "status": "rejected",
                    }
                if llm_route in {"fast_lookup", "complex_analysis"}:
                    route = llm_route
            except Exception:
                pass

        hitl_required = route == "complex_analysis"
        obs.record_span(
            thread_id,
            "router",
            t0,
            metadata={"route_type": route, "codes": codes, "years": years, "scope": scope},
        )
        return {
            "target_stock_codes": codes,
            "target_years": years,
            "requested_scope": scope,
            "route_type": route,
            "hitl_required": hitl_required,
            "llm_metrics": metrics_out,
            "step_count": state.get("step_count", 0) + 1,
        }

    return router_node


def make_compliance_reject_node(obs: ObservabilityManager):
    async def compliance_reject_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        reason = state.get("rejection_reason") or "请求未通过合规门禁校验，已拒绝执行。"
        report = f"【合规拒答提示】\n{reason}\n\n如需协助，请提供具体企业名称或股票代码进行客观财务核验、公告检索或风险归因分析。"
        obs.record_span(state["thread_id"], "compliance_reject", t0, status="rejected")
        return {
            "final_report": report,
            "draft_report": report,
            "status": "rejected",
        }

    return compliance_reject_node
