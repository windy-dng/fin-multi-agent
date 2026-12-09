"""Planner node: decompose complex financial analysis into parallel typed MCP sub-tasks."""

from __future__ import annotations

import json
import time
from typing import Any

from app.agents.state import AgentState, SubTask
from app.infra.llm_gateway import LLMGateway
from app.infra.observability import ObservabilityManager


def _build_default_plan(state: AgentState) -> list[dict[str, Any]]:
    query = state["user_query"]
    codes = state.get("target_stock_codes") or []
    years = state.get("target_years") or [2025, 2024]
    scope = state.get("requested_scope", "consolidated")
    route = state.get("route_type", "complex_analysis")
    rev = state.get("revision_count", 0)
    feedback = state.get("human_feedback") or ""
    issues = state.get("verification_issues") or []

    # Fast lookup path: minimal single-source task
    if route == "fast_lookup":
        if any(k in query for k in ("公告", "披露", "风险提示")):
            return [
                SubTask(
                    task_id=f"mkt_notice_r{rev}",
                    tool_target="fin_market",
                    intent=f"查询目标企业最新公告：{query}",
                    stock_codes=codes,
                ).model_dump()
            ]
        return [
            SubTask(
                task_id=f"mkt_quote_r{rev}",
                tool_target="fin_market",
                intent=f"查询目标企业最新行情快照：{query}",
                stock_codes=codes,
            ).model_dump()
        ]

    # Re-plan path triggered by Critic issues or HITL human revision
    if rev > 0 and (issues or feedback):
        tasks: list[dict[str, Any]] = []
        issue_cats = {item.get("category") for item in issues}
        if "scope_mismatch" in issue_cats or "母公司" in feedback:
            tasks.append(
                SubTask(
                    task_id=f"sql_scope_fix_r{rev}",
                    tool_target="fin_sql",
                    intent=f"按明确口径补查财报数据（含合并/母公司区分）：{query} {feedback}",
                    stock_codes=codes,
                    report_year=max(years),
                    scope="parent" if "母公司" in (query + feedback) else "consolidated",
                ).model_dump()
            )
        if "missing_evidence" in issue_cats or feedback:
            tasks.append(
                SubTask(
                    task_id=f"rag_supplement_r{rev}",
                    tool_target="fin_rag",
                    intent=f"补充检索年报与评级报告关键证据：{query} {feedback}",
                    stock_codes=codes,
                    report_year=max(years),
                ).model_dump()
            )
        if not tasks:
            # Ungrounded number or verification retry: refresh structured SQL facts cleanly
            tasks.append(
                SubTask(
                    task_id=f"sql_recheck_r{rev}",
                    tool_target="fin_sql",
                    intent=f"复核核心财务与授信台账数据：{query}",
                    stock_codes=codes,
                    report_year=max(years),
                    scope="consolidated",
                ).model_dump()
            )
        return tasks

    # Standard complex multi-source analysis: parallel fan-out across SQL + RAG + Market
    sql_scope = "parent" if scope == "parent" else "consolidated"
    tasks = [
        SubTask(
            task_id=f"sql_fin_r{rev}",
            tool_target="fin_sql",
            intent=f"查询结构化财报核心指标（营收、归母净利润、经营现金流、资本开支、货币资金、短债、总资产负债）：{query}",
            stock_codes=codes,
            report_year=max(years),
            scope=sql_scope,
        ).model_dump(),
        SubTask(
            task_id=f"sql_credit_r{rev}",
            tool_target="fin_sql",
            intent=f"查询行内对公授信台账（批复额度、存量用信敞口、到期日、五级风险分类）：{query}",
            stock_codes=codes,
            scope="consolidated",
        ).model_dump(),
        SubTask(
            task_id=f"rag_filing_r{rev}",
            tool_target="fin_rag",
            intent=f"检索年报/季报/评级报告中的经营复盘、资本开支与债务契约风险披露：{query}",
            stock_codes=codes,
            report_year=max(years),
        ).model_dump(),
        SubTask(
            task_id=f"mkt_snapshot_r{rev}",
            tool_target="fin_market",
            intent=f"查询实时/快照行情估值及近期公告舆情：{query}",
            stock_codes=codes,
        ).model_dump(),
    ]
    if scope == "both":
        tasks.append(
            SubTask(
                task_id=f"sql_parent_r{rev}",
                tool_target="fin_sql",
                intent=f"单独查询母公司口径财务报表数据以便与合并报表对照：{query}",
                stock_codes=codes,
                report_year=max(years),
                scope="parent",
            ).model_dump()
        )
    return tasks


def make_planner_node(llm: LLMGateway, obs: ObservabilityManager):
    async def planner_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        tasks = _build_default_plan(state)
        metrics_out: list[dict[str, Any]] = []

        if not llm.offline_mode and state.get("route_type") == "complex_analysis":
            try:
                resp = await llm.acomplete(
                    "planner",
                    [
                        {
                            "role": "system",
                            "content": (
                                "你是金融多源尽调规划器。将用户问题拆解为并行子任务 JSON："
                                '{"tasks":[{"task_id":"...","tool_target":"fin_sql"|"fin_rag"|"fin_market",'
                                '"intent":"...","scope":"consolidated"|"parent"}]}'
                            ),
                        },
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "query": state["user_query"],
                                    "stock_codes": state.get("target_stock_codes", []),
                                    "issues": state.get("verification_issues", []),
                                    "human_feedback": state.get("human_feedback"),
                                },
                                ensure_ascii=False,
                            ),
                        },
                    ],
                    temperature=0.0,
                    max_tokens=512,
                    response_format={"type": "json_object"},
                )
                metrics_out.append(resp.metrics.to_dict())
                parsed = json.loads(resp.content)
                raw_tasks = parsed.get("tasks") or []
                validated: list[dict[str, Any]] = []
                for idx, item in enumerate(raw_tasks[:5]):
                    if item.get("tool_target") in {"fin_sql", "fin_rag", "fin_market"}:
                        validated.append(
                            SubTask(
                                task_id=item.get("task_id") or f"llm_t{idx}_r{state.get('revision_count', 0)}",
                                tool_target=item["tool_target"],
                                intent=item.get("intent") or state["user_query"],
                                stock_codes=state.get("target_stock_codes", []),
                                report_year=max(state.get("target_years") or [2025]),
                                scope=item.get("scope", "consolidated"),
                            ).model_dump()
                        )
                if validated:
                    tasks = validated
            except Exception:
                pass

        obs.record_span(
            state["thread_id"],
            "planner",
            t0,
            metadata={"task_count": len(tasks), "revision_count": state.get("revision_count", 0)},
        )
        return {
            "plan_tasks": tasks,
            "llm_metrics": metrics_out,
            "step_count": state.get("step_count", 0) + 1,
        }

    return planner_node
