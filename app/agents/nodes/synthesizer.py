"""Synthesizer node: compose grounded, cited financial due-diligence & attribution memos."""

from __future__ import annotations

import json
import time
from typing import Any

from app.agents.state import AgentState
from app.infra.llm_gateway import LLMGateway
from app.infra.observability import ObservabilityManager


def _build_citations_map(observations: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    citations: dict[str, dict[str, Any]] = {}
    for item in observations:
        if item.get("success"):
            citations[item["cite_id"]] = {
                "tool_name": item["tool_name"],
                "source_meta": item["source_meta"],
                "args": item["raw_query_or_args"],
            }
    return citations


def _render_deterministic_memo(state: AgentState) -> str:
    observations = [o for o in state.get("observations", []) if o.get("success")]
    if not observations:
        return "【数据不足提示】未能从结构化库、文档库或行情接口获取到有效证据，暂不输出结论。"

    lines: list[str] = []
    query = state["user_query"]
    feedback = state.get("human_feedback")

    if state.get("route_type") == "fast_lookup":
        lines.append(f"## 金融快速核查结果\n**查询**：{query}\n")
        for item in observations:
            cid = item["cite_id"]
            data = item["data"]
            if item["tool_name"] == "get_market_snapshot+announcements" and isinstance(data, dict):
                q = data.get("quote", {})
                if q.get("ok"):
                    lines.append(
                        f"- **{q.get('company_name', q.get('stock_code'))}（{q.get('stock_code')}）**："
                        f"最新参考价 {q.get('price')} 元，总市值 {q.get('market_cap')} 亿元，"
                        f"PE(TTM) {q.get('pe_ttm')} 倍，PB {q.get('pb')} 倍（数据日期 {q.get('as_of')}）[cite:{cid}]。"
                    )
                notices = (data.get("announcements") or {}).get("announcements") or []
                for n in notices[:3]:
                    lines.append(f"  - 公告（{n.get('date')}）：{n.get('title')} [cite:{cid}]")
        return "\n".join(lines)

    lines.append("## 多源企业尽调与投研归因备忘录（待审批草稿）")
    lines.append(f"- **分析主题**：{query}")
    lines.append(
        "- **报表口径声明**：除显式注明母公司口径外，财务指标均采用合并口径（`consolidated`），金额单位统一为人民币亿元（`CNY_100M`）。"
    )
    if feedback:
        lines.append(f"- **已采纳人工复核修订要求**：{feedback}")
    lines.append("")

    # Section 1: Structured financials & credit exposure
    lines.append("### 一、结构化财务数据与存量授信敞口")
    sql_rendered = False
    for item in observations:
        if item["tool_name"] == "query_financial_sql" and isinstance(item["data"], dict):
            cid = item["cite_id"]
            rows = item["data"].get("rows") or []
            for row in rows[:8]:
                if "revenue" in row:
                    sql_rendered = True
                    scope_cn = "合并" if row.get("scope") == "consolidated" else "母公司"
                    lines.append(
                        f"- **{row.get('company_name')}（{row.get('stock_code')}）{row.get('report_year')} {row.get('report_period')}（{scope_cn}）**："
                        f"营业收入 {row.get('revenue')} 亿元，经营现金流净额 {row.get('operating_cash_flow')} 亿元，"
                        f"资本开支 {row.get('capex')} 亿元，货币资金 {row.get('cash_and_equiv')} 亿元"
                        + (f"，短期债务 {row.get('short_term_debt')} 亿元" if row.get("short_term_debt") is not None else "")
                        + f" [cite:{cid}]。"
                    )
                elif "approved_limit" in row:
                    sql_rendered = True
                    lines.append(
                        f"- **授信台账｜{row.get('company_name')}（{row.get('stock_code')}）**："
                        f"品种 {row.get('facility_type')}，批复额度 {row.get('approved_limit')} 亿元，"
                        f"已用敞口 {row.get('used_exposure')} 亿元，到期日 {row.get('maturity_date')}，"
                        f"五级分类「{row.get('risk_classification')}」[cite:{cid}]。"
                    )
    if not sql_rendered:
        lines.append("- 本次未命中结构化财务或授信台账记录。")
    lines.append("")

    # Section 2: Deterministic Decimal calculations
    lines.append("### 二、确定性财务指标核算（Decimal 引擎）")
    calc_rendered = False
    metric_labels = {
        "fcf_scissors": ("经营现金流与资本开支剪刀差", "亿元"),
        "debt_to_asset": ("资产负债率", "%"),
        "cash_short_debt_ratio": ("现金短债比", "倍"),
        "yoy_growth": ("营业收入同比增速", "%"),
        "credit_utilization_rate": ("授信额度使用率", "%"),
    }
    for item in observations:
        if item["tool_name"] == "calc_financial_ratio" and isinstance(item["data"], dict):
            calc_rendered = True
            d = item["data"]
            label, unit = metric_labels.get(d.get("metric", ""), (d.get("metric", ""), ""))
            yr = f"{d.get('report_year')}年 " if d.get("report_year") else ""
            lines.append(
                f"- **{d.get('company_name') or d.get('stock_code')} {yr}{label}**："
                f"**{d.get('value')} {unit}**（公式：`{d.get('formula')}`）[cite:{item['cite_id']}]。"
            )
    if not calc_rendered:
        lines.append("- 未触发衍生财务比率核算。")
    lines.append("")

    # Section 3: Unstructured report RAG & market disclosures
    lines.append("### 三、年报/评级文本证据与市场公告")
    for item in observations:
        cid = item["cite_id"]
        if item["tool_name"] == "search_financial_docs" and isinstance(item["data"], list):
            for chunk in item["data"][:2]:
                lines.append(
                    f"- **[{chunk.get('company_name')} {chunk.get('report_year')} {chunk.get('doc_type')}·{chunk.get('section_title')} P{chunk.get('page_no')}]**："
                    f"{chunk.get('content')} [cite:{cid}]"
                )
        elif item["tool_name"] == "get_market_snapshot+announcements" and isinstance(item["data"], dict):
            q = item["data"].get("quote", {})
            if q.get("ok"):
                lines.append(
                    f"- **市场估值｜{q.get('company_name')}（{q.get('stock_code')}）**："
                    f"股价 {q.get('price')} 元，总市值 {q.get('market_cap')} 亿元，PE(TTM) {q.get('pe_ttm')} 倍（截至 {q.get('as_of')}）[cite:{cid}]。"
                )
            notices = (item["data"].get("announcements") or {}).get("announcements") or []
            for n in notices[:2]:
                lines.append(f"  - 近期公告（{n.get('date')}）：{n.get('title')} [cite:{cid}]")
    lines.append("")

    # Section 4: Risk assessment & HITL recommendation
    lines.append("### 四、风险提示与审批建议")
    lines.append(
        "- 以上核心数值均来源于只读财务库、混合检索年报与 `Decimal` 确定性计算引擎，已完成跨源口径标注；"
        "涉及授信敞口评估与资本开支偿债压力判断，须经审查人复核确认后方可正式归档。"
    )
    return "\n".join(lines)


def make_synthesizer_node(llm: LLMGateway, obs: ObservabilityManager):
    async def synthesizer_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        citations_map = _build_citations_map(state.get("observations", []))
        draft = _render_deterministic_memo(state)
        metrics_out: list[dict[str, Any]] = []

        if not llm.offline_mode and citations_map:
            try:
                compact_obs = [
                    {
                        "cite_id": o["cite_id"],
                        "tool": o["tool_name"],
                        "source": o["source_meta"],
                        "data": o["data"],
                    }
                    for o in state.get("observations", [])
                    if o.get("success")
                ]
                issues_hint = state.get("verification_issues") or []
                resp = await llm.acomplete(
                    "synthesizer",
                    [
                        {
                            "role": "system",
                            "content": (
                                "你是银行对公授信与券商投研专家。请严格基于提供的工具观察结果撰写中文尽调备忘录。\n"
                                "硬性规则：\n"
                                "1. 严禁编造任何工具未返回的数字，所有金额、比率、增速必须与工具返回值完全一致并标注 [cite:cite_id]；\n"
                                "2. 明确区分合并口径(consolidated)与母公司口径(parent)，金额单位为亿元；\n"
                                "3. 若存在 Critic 核验指出的问题，必须逐项修正。"
                            ),
                        },
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "query": state["user_query"],
                                    "human_feedback": state.get("human_feedback"),
                                    "previous_issues": issues_hint,
                                    "observations": compact_obs,
                                },
                                ensure_ascii=False,
                            ),
                        },
                    ],
                    temperature=0.1,
                    max_tokens=1536,
                )
                metrics_out.append(resp.metrics.to_dict())
                if resp.content.strip():
                    draft = resp.content.strip()
            except Exception:
                pass

        obs.record_span(
            state["thread_id"],
            "synthesizer",
            t0,
            metadata={"citations": len(citations_map), "draft_len": len(draft)},
        )
        return {
            "draft_report": draft,
            "citations_map": citations_map,
            "llm_metrics": metrics_out,
            "step_count": state.get("step_count", 0) + 1,
        }

    return synthesizer_node
