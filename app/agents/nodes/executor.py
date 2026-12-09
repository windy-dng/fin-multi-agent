"""Parallel MCP worker execution (with SQL Auto-Repair) and deterministic Decimal calculation."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from langgraph.types import Send

from app.agents.state import AgentState, ToolObservation
from app.infra.llm_gateway import LLMGateway
from app.infra.observability import ObservabilityManager
from app.mcp_servers.client import MCPToolHub

_SQL_BLOCK_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def dispatch_workers(state: AgentState) -> list[Send] | str:
    """Fan out independent planned tasks in parallel using LangGraph Send API."""
    tasks = state.get("plan_tasks") or []
    if not tasks:
        return "calc_and_aggregate"
    return [
        Send(
            "worker_exec",
            {
                "thread_id": state["thread_id"],
                "user_id": state["user_id"],
                "user_query": state["user_query"],
                "target_years": state.get("target_years") or [2025, 2024],
                "task": task,
            },
        )
        for task in tasks
    ]


def _extract_sql(text: str) -> str:
    match = _SQL_BLOCK_RE.search(text)
    if match:
        return match.group(1).strip().rstrip(";")
    return text.strip().rstrip(";")


def _build_deterministic_sql(task: dict[str, Any], target_years: list[int]) -> str:
    codes: list[str] = task.get("stock_codes") or []
    intent: str = task.get("intent", "")
    scope: str = task.get("scope", "consolidated")
    task_id: str = task.get("task_id", "")

    code_filter = ""
    if codes:
        quoted = ", ".join(f"'{c}'" for c in codes)
        code_filter = f" AND c.stock_code IN ({quoted})"

    is_credit_task = "credit" in task_id or (
        ("授信" in intent or "敞口" in intent)
        and "sql_fin" not in task_id
        and "sql_parent" not in task_id
        and "sql_scope" not in task_id
        and "结构化财报" not in intent
    )
    if is_credit_task:
        where_clause = f"WHERE 1=1{code_filter}"
        return (
            "SELECT c.stock_code, c.company_name, c.credit_rating, "
            "f.facility_type, f.approved_limit, f.used_exposure, f.maturity_date, f.risk_classification "
            "FROM fin_data.credit_facilities f "
            "JOIN fin_data.companies c ON f.stock_code = c.stock_code "
            f"{where_clause} ORDER BY f.used_exposure DESC LIMIT 20"
        )

    years_set = sorted(set(target_years) | {2025, 2024})
    years_sql = ", ".join(str(y) for y in years_set)
    period_filter = "fs.report_period IN ('FY', 'Q3', 'H1')"
    if "年报" in intent or "全年" in intent:
        period_filter = "fs.report_period = 'FY'"

    return (
        "SELECT c.stock_code, c.company_name, c.industry_sw1, "
        "fs.report_year, fs.report_period, fs.scope, fs.unit, "
        "fs.revenue, fs.net_profit_parent, fs.operating_cash_flow, fs.capex, "
        "fs.total_assets, fs.total_liabilities, fs.cash_and_equiv, fs.short_term_debt, fs.roe_weighted "
        "FROM fin_data.financial_statements fs "
        "JOIN fin_data.companies c ON fs.stock_code = c.stock_code "
        f"WHERE fs.scope = '{scope}' AND fs.report_year IN ({years_sql}) AND {period_filter}"
        f"{code_filter} "
        "ORDER BY c.stock_code, fs.report_year DESC, fs.report_period DESC LIMIT 40"
    )


async def _execute_sql_with_repair(
    *,
    hub: MCPToolHub,
    llm: LLMGateway,
    obs: ObservabilityManager,
    thread_id: str,
    user_id: str,
    task: dict[str, Any],
    target_years: list[int],
    max_attempts: int = 3,
) -> tuple[ToolObservation, list[dict[str, Any]]]:
    intent = task["intent"]
    metrics_out: list[dict[str, Any]] = []
    schema_hints = await hub.call_tool("link_schema", {"intent": intent, "top_k": 3})

    sql = _build_deterministic_sql(task, target_years) if llm.offline_mode else ""
    if not llm.offline_mode:
        try:
            resp = await llm.acomplete(
                "sql",
                [
                    {
                        "role": "system",
                        "content": (
                            "你是金融 Text2SQL 专家。仅输出单条 PostgreSQL SELECT 语句（禁止 DDL/DML），"
                            "必须使用 fin_data 表并显式限定 scope（默认 'consolidated'）和 LIMIT。"
                            f"\n可用 Schema：\n{json.dumps(schema_hints, ensure_ascii=False)}"
                        ),
                    },
                    {"role": "user", "content": f"业务意图：{intent}\n股票代码：{task.get('stock_codes', [])}"},
                ],
                temperature=0.0,
                max_tokens=512,
            )
            metrics_out.append(resp.metrics.to_dict())
            sql = _extract_sql(resp.content)
        except Exception as exc:
            return (
                ToolObservation(
                    cite_id=f"SQL-{task['task_id']}",
                    task_id=task["task_id"],
                    tool_name="query_financial_sql",
                    raw_query_or_args={"intent": intent, "sql": ""},
                    data={"success": False, "error": f"LLM SQL generation failed: {exc}"},
                    source_meta="fin_data",
                    success=False,
                    error_msg=str(exc),
                    attempts=1,
                ),
                metrics_out,
            )

    last_result: dict[str, Any] = {}
    attempts = 0
    repaired = False
    for attempt in range(1, max_attempts + 1):
        attempts = attempt
        last_result = await hub.call_tool(
            "query_financial_sql", {"natural_intent": intent, "sql": sql}
        )
        await obs.record_audit(
            thread_id,
            user_id,
            "SQL_EXEC",
            {
                "task_id": task["task_id"],
                "attempt": attempt,
                "success": last_result.get("success", False),
                "sql": last_result.get("executed_sql") or sql,
                "error": last_result.get("error"),
            },
        )
        if last_result.get("success"):
            if attempt > 1:
                repaired = True
            break

        # Auto-repair loop: feed DB error + schema_hint back to SQL generator
        err_msg = last_result.get("error", "SQL execution failed")
        if not llm.offline_mode:
            try:
                repair_resp = await llm.acomplete(
                    "sql",
                    [
                        {
                            "role": "system",
                            "content": (
                                "上一条 PostgreSQL SELECT 查询失败。请根据报错与 Schema 提示输出修复后的单条只读 SELECT 语句。"
                                f"\nSchema 提示：{json.dumps(last_result.get('schema_hint') or schema_hints, ensure_ascii=False)}"
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"原 SQL：\n{sql}\n报错信息：{err_msg}\n请直接输出修复后的 SQL。",
                        },
                    ],
                    temperature=0.0,
                    max_tokens=512,
                )
                metrics_out.append(repair_resp.metrics.to_dict())
                sql = _extract_sql(repair_resp.content)
                continue
            except Exception:
                break
        else:
            # Deterministic repair fallback only in offline harness mode
            sql = _build_deterministic_sql(task, target_years)

    observation = ToolObservation(
        cite_id=f"SQL-{task['task_id']}",
        task_id=task["task_id"],
        tool_name="query_financial_sql",
        raw_query_or_args={"intent": intent, "sql": last_result.get("executed_sql") or sql},
        data=last_result,
        source_meta=f"{last_result.get('source', 'fin_data')} | {last_result.get('unit_note', '亿元')}",
        success=bool(last_result.get("success")),
        error_msg=last_result.get("error"),
        attempts=attempts,
        repaired=repaired,
    )
    return observation, metrics_out


def make_worker_node(hub: MCPToolHub, llm: LLMGateway, obs: ObservabilityManager):
    async def worker_exec_node(payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        task: dict[str, Any] = payload["task"]
        thread_id: str = payload["thread_id"]
        user_id: str = payload["user_id"]
        target_years: list[int] = payload.get("target_years") or [2025, 2024]
        tool_target = task["tool_target"]
        metrics_out: list[dict[str, Any]] = []
        observations: list[dict[str, Any]] = []

        if tool_target == "fin_sql":
            item, m = await _execute_sql_with_repair(
                hub=hub,
                llm=llm,
                obs=obs,
                thread_id=thread_id,
                user_id=user_id,
                task=task,
                target_years=target_years,
            )
            observations.append(item.model_dump())
            metrics_out.extend(m)

        elif tool_target == "fin_rag":
            codes = task.get("stock_codes") or [None]
            for idx, code in enumerate(codes[:3]):
                args: dict[str, Any] = {"query": task["intent"], "top_k": 4}
                if code:
                    args["stock_code"] = code
                if task.get("report_year"):
                    args["report_year"] = task["report_year"]
                chunks = await hub.call_tool("search_financial_docs", args)
                observations.append(
                    ToolObservation(
                        cite_id=f"RAG-{task['task_id']}-{idx + 1}",
                        task_id=task["task_id"],
                        tool_name="search_financial_docs",
                        raw_query_or_args=args,
                        data=chunks,
                        source_meta=f"fin-rag-mcp (code={code or 'ALL'}, year={task.get('report_year')})",
                        success=bool(chunks),
                        error_msg=None if chunks else "未命中符合过滤条件的文档片段",
                    ).model_dump()
                )

        elif tool_target == "fin_market":
            codes = task.get("stock_codes") or []
            for idx, code in enumerate(codes[:3]):
                quote = await hub.call_tool("get_market_snapshot", {"stock_code": code})
                notices = await hub.call_tool(
                    "get_recent_announcements", {"stock_code": code, "limit": 3}
                )
                observations.append(
                    ToolObservation(
                        cite_id=f"MKT-{task['task_id']}-{idx + 1}",
                        task_id=task["task_id"],
                        tool_name="get_market_snapshot+announcements",
                        raw_query_or_args={"stock_code": code},
                        data={"quote": quote, "announcements": notices},
                        source_meta=f"fin-market-mcp ({quote.get('data_mode', 'unknown')}, as_of={quote.get('as_of', '-')})",
                        success=bool(quote.get("ok")),
                        error_msg=None if quote.get("ok") else quote.get("error_type"),
                    ).model_dump()
                )

        obs.record_span(
            thread_id,
            f"worker:{tool_target}",
            t0,
            metadata={"task_id": task["task_id"], "observations": len(observations)},
        )
        return {"observations": observations, "llm_metrics": metrics_out}

    return worker_exec_node


def make_calc_aggregate_node(hub: MCPToolHub, obs: ObservabilityManager):
    """Run deterministic Decimal calculations over retrieved SQL rows via fin-calc-mcp."""

    async def calc_and_aggregate_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        if state.get("route_type") == "fast_lookup":
            obs.record_span(state["thread_id"], "calc_and_aggregate", t0, metadata={"skipped": True})
            return {"step_count": state.get("step_count", 0) + 1}

        # Avoid duplicate calc on re-run if already computed for same key
        existing_calc_keys = {
            item["task_id"] for item in state.get("observations", []) if item["tool_name"] == "calc_financial_ratio"
        }

        fin_rows: list[dict[str, Any]] = []
        credit_rows: list[dict[str, Any]] = []
        for item in state.get("observations", []):
            if item["tool_name"] == "query_financial_sql" and item["success"]:
                rows = item["data"].get("rows", []) if isinstance(item["data"], dict) else []
                for row in rows:
                    if "operating_cash_flow" in row:
                        fin_rows.append(row)
                    if "approved_limit" in row and "used_exposure" in row:
                        credit_rows.append(row)

        calc_observations: list[dict[str, Any]] = []
        seen_company_fy: set[tuple[str, int, str, str]] = set()
        fy_by_company: dict[str, dict[int, dict[str, Any]]] = {}

        for row in fin_rows:
            code = str(row.get("stock_code", ""))
            year = int(row.get("report_year", 0))
            period = str(row.get("report_period", ""))
            scope = str(row.get("scope", "consolidated"))
            key = (code, year, period, scope)
            if key in seen_company_fy:
                continue
            seen_company_fy.add(key)

            if period == "FY" and scope == "consolidated":
                fy_by_company.setdefault(code, {})[year] = row

            # Compute FCF scissors, debt-to-asset, cash/short-term-debt for latest FY rows
            if period == "FY" and year >= 2024 and scope == "consolidated":
                jobs: list[tuple[str, str, dict[str, str]]] = []
                if row.get("operating_cash_flow") is not None and row.get("capex") is not None:
                    jobs.append(
                        (
                            f"fcf_{code}_{year}",
                            "fcf_scissors",
                            {
                                "operating_cash_flow": str(row["operating_cash_flow"]),
                                "capex": str(row["capex"]),
                            },
                        )
                    )
                if row.get("total_liabilities") is not None and row.get("total_assets") is not None:
                    jobs.append(
                        (
                            f"dta_{code}_{year}",
                            "debt_to_asset",
                            {
                                "total_liabilities": str(row["total_liabilities"]),
                                "total_assets": str(row["total_assets"]),
                            },
                        )
                    )
                if row.get("cash_and_equiv") is not None and row.get("short_term_debt") not in (None, "0", "0.0000"):
                    jobs.append(
                        (
                            f"csd_{code}_{year}",
                            "cash_short_debt_ratio",
                            {
                                "cash_and_equiv": str(row["cash_and_equiv"]),
                                "short_term_debt": str(row["short_term_debt"]),
                            },
                        )
                    )

                for job_id, metric_name, inputs in jobs:
                    if job_id in existing_calc_keys:
                        continue
                    try:
                        res = await hub.call_tool(
                            "calc_financial_ratio", {"metric": metric_name, "inputs": inputs}
                        )
                        calc_observations.append(
                            ToolObservation(
                                cite_id=f"CALC-{job_id}",
                                task_id=job_id,
                                tool_name="calc_financial_ratio",
                                raw_query_or_args={"stock_code": code, "year": year, "metric": metric_name, "inputs": inputs},
                                data={**res, "stock_code": code, "company_name": row.get("company_name"), "report_year": year},
                                source_meta=f"fin-calc-mcp ({res['formula']})",
                                success=True,
                            ).model_dump()
                        )
                    except Exception as exc:
                        calc_observations.append(
                            ToolObservation(
                                cite_id=f"CALC-{job_id}",
                                task_id=job_id,
                                tool_name="calc_financial_ratio",
                                raw_query_or_args={"metric": metric_name, "inputs": inputs},
                                data={},
                                source_meta="fin-calc-mcp",
                                success=False,
                                error_msg=str(exc),
                            ).model_dump()
                        )

        # Compute YoY revenue growth between 2025 and 2024 FY
        for code, year_map in fy_by_company.items():
            if (
                2025 in year_map
                and 2024 in year_map
                and year_map[2025].get("revenue") is not None
                and year_map[2024].get("revenue") is not None
            ):
                job_id = f"rev_yoy_{code}_2025"
                if job_id not in existing_calc_keys:
                    inputs = {
                        "current": str(year_map[2025]["revenue"]),
                        "previous": str(year_map[2024]["revenue"]),
                    }
                    try:
                        res = await hub.call_tool(
                            "calc_financial_ratio", {"metric": "yoy_growth", "inputs": inputs}
                        )
                    except Exception:
                        continue
                    calc_observations.append(
                        ToolObservation(
                            cite_id=f"CALC-{job_id}",
                            task_id=job_id,
                            tool_name="calc_financial_ratio",
                            raw_query_or_args={"stock_code": code, "year": 2025, "metric": "yoy_growth", "inputs": inputs},
                            data={**res, "stock_code": code, "company_name": year_map[2025].get("company_name"), "report_year": 2025},
                            source_meta=f"fin-calc-mcp ({res['formula']})",
                            success=True,
                        ).model_dump()
                    )

        # Credit utilization rate
        seen_credit: set[str] = set()
        for row in credit_rows:
            code = str(row.get("stock_code", ""))
            job_id = f"credit_util_{code}"
            if (
                code in seen_credit
                or job_id in existing_calc_keys
                or row.get("used_exposure") is None
                or row.get("approved_limit") is None
            ):
                continue
            seen_credit.add(code)
            inputs = {
                "used_exposure": str(row["used_exposure"]),
                "approved_limit": str(row["approved_limit"]),
            }
            try:
                res = await hub.call_tool(
                    "calc_financial_ratio", {"metric": "credit_utilization_rate", "inputs": inputs}
                )
            except Exception:
                continue
            calc_observations.append(
                ToolObservation(
                    cite_id=f"CALC-{job_id}",
                    task_id=job_id,
                    tool_name="calc_financial_ratio",
                    raw_query_or_args={"stock_code": code, "metric": "credit_utilization_rate", "inputs": inputs},
                    data={**res, "stock_code": code, "company_name": row.get("company_name")},
                    source_meta=f"fin-calc-mcp ({res['formula']})",
                    success=True,
                ).model_dump()
            )

        obs.record_span(
            state["thread_id"],
            "calc_and_aggregate",
            t0,
            metadata={"calc_count": len(calc_observations)},
        )
        return {
            "observations": calc_observations,
            "step_count": state.get("step_count", 0) + 1,
        }

    return calc_and_aggregate_node
