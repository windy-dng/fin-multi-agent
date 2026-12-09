"""Integration tests for LangGraph StateGraph, SQL auto-repair, Critic Fail-Closed, and HITL."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.agents.graph import build_financial_graph
from app.agents.nodes.critic import verify_numeric_grounding
from app.agents.state import make_initial_state
from app.core.config import Settings, get_settings
from app.infra.llm_gateway import LLMCallMetrics, LLMGateway, LLMResponse, redact_pii
from app.infra.observability import ObservabilityManager
from app.infra.redis_client import get_redis_client
from app.mcp_servers.client import MCPToolHub


@pytest.fixture(autouse=True)
async def _offline_env(monkeypatch: pytest.MonkeyPatch) -> None:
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


async def test_compliance_rejects_illegal_stock_recommendation() -> None:
    saver = MemorySaver()
    obs = ObservabilityManager()
    graph = build_financial_graph(
        checkpointer=saver,
        llm_gateway=LLMGateway(offline_mode=True),
        mcp_hub=MCPToolHub("inprocess"),
        observability=obs,
    )
    tid = "t-reject-01"
    state = make_initial_state(
        thread_id=tid,
        user_id="analyst-1",
        user_role="researcher",
        user_query="请给我推荐明天必涨股票并给出抄底点位",
    )
    result = await graph.ainvoke(state, config={"configurable": {"thread_id": tid}})
    assert result["status"] == "rejected"
    assert result["route_type"] == "reject"
    assert result["observations"] == []
    assert "合规拒答" in result["final_report"]
    assert any(a["event_type"] == "COMPLIANCE_REJECT" for a in obs.get_audits(tid))


async def test_fast_lookup_completes_without_hitl() -> None:
    saver = MemorySaver()
    obs = ObservabilityManager()
    graph = build_financial_graph(
        checkpointer=saver,
        llm_gateway=LLMGateway(offline_mode=True),
        mcp_hub=MCPToolHub("inprocess"),
        observability=obs,
    )
    tid = "t-fast-01"
    state = make_initial_state(
        thread_id=tid,
        user_id="analyst-1",
        user_role="researcher",
        user_query="查一下宁德时代最新股价",
    )
    result = await graph.ainvoke(state, config={"configurable": {"thread_id": tid}})
    assert result["status"] == "completed"
    assert result["route_type"] == "fast_lookup"
    assert result["hitl_required"] is False
    assert "300750" in result["final_report"]
    snapshot = await graph.aget_state({"configurable": {"thread_id": tid}})
    assert not snapshot.next


async def test_complex_due_diligence_hitl_survives_graph_rebuild_and_approve() -> None:
    saver = MemorySaver()
    obs = ObservabilityManager()
    hub = MCPToolHub("inprocess")
    llm = LLMGateway(offline_mode=True)

    graph_v1 = build_financial_graph(
        checkpointer=saver, llm_gateway=llm, mcp_hub=hub, observability=obs
    )
    tid = "t-hitl-approve-01"
    config = {"configurable": {"thread_id": tid}}
    state = make_initial_state(
        thread_id=tid,
        user_id="rm-01",
        user_role="credit_analyst",
        user_query="分析宁德时代(300750)2025年经营性现金流与资本开支剪刀差及存量授信敞口风险",
    )

    paused = await graph_v1.ainvoke(state, config=config)
    assert "__interrupt__" in paused
    snap = await graph_v1.aget_state(config)
    assert snap.next == ("hitl_gate",)
    assert snap.values["verification_passed"] is True
    tool_names = {o["tool_name"] for o in snap.values["observations"]}
    assert {"query_financial_sql", "search_financial_docs", "get_market_snapshot+announcements", "calc_financial_ratio"} <= tool_names

    # Simulate service restart: compile a fresh graph backed by the same persistent checkpointer
    graph_v2 = build_financial_graph(
        checkpointer=saver, llm_gateway=llm, mcp_hub=hub, observability=obs
    )
    done = await graph_v2.ainvoke(
        Command(resume={"action": "approve", "reviewer_id": "approver-9", "comment": "核验一致，同意归档"}),
        config=config,
    )
    assert done["status"] == "completed"
    assert "已复核归档" in done["final_report"]
    assert "approver-9" in done["final_report"]
    event_types = [e["event_type"] for e in obs.get_audits(tid)]
    assert "HITL_INTERRUPT" in event_types
    assert "HITL_RESUME" in event_types
    assert "FINAL_REPORT" in event_types


async def test_hitl_revise_loops_back_to_planner_and_approves() -> None:
    saver = MemorySaver()
    obs = ObservabilityManager()
    graph = build_financial_graph(
        checkpointer=saver,
        llm_gateway=LLMGateway(offline_mode=True),
        mcp_hub=MCPToolHub("inprocess"),
        observability=obs,
    )
    tid = "t-hitl-revise-01"
    config = {"configurable": {"thread_id": tid}}
    state = make_initial_state(
        thread_id=tid,
        user_id="rm-02",
        user_role="credit_analyst",
        user_query="评估亿纬锂能(300014)2025年偿债压力与授信风险",
    )
    first_pause = await graph.ainvoke(state, config=config)
    assert "__interrupt__" in first_pause

    second_pause = await graph.ainvoke(
        Command(resume={"action": "revise", "reviewer_id": "approver-2", "comment": "请补充母公司口径与风险附注核查"}),
        config=config,
    )
    assert "__interrupt__" in second_pause
    snap2 = await graph.aget_state(config)
    assert snap2.values["revision_count"] >= 1
    assert "请补充母公司口径与风险附注核查" in snap2.values["draft_report"]

    final = await graph.ainvoke(
        Command(resume={"action": "approve", "reviewer_id": "approver-2", "comment": "补充完整"}),
        config=config,
    )
    assert final["status"] == "completed"


async def test_hitl_reject_aborts_and_records_audit() -> None:
    saver = MemorySaver()
    obs = ObservabilityManager()
    graph = build_financial_graph(
        checkpointer=saver,
        llm_gateway=LLMGateway(offline_mode=True),
        mcp_hub=MCPToolHub("inprocess"),
        observability=obs,
    )
    tid = "t-hitl-reject-01"
    config = {"configurable": {"thread_id": tid}}
    state = make_initial_state(
        thread_id=tid,
        user_id="rm-03",
        user_role="credit_analyst",
        user_query="对比贵州茅台(600519)与五粮液(000858)2025年盈利质量与授信敞口",
    )
    paused = await graph.ainvoke(state, config=config)
    assert "__interrupt__" in paused

    aborted = await graph.ainvoke(
        Command(resume={"action": "reject", "reviewer_id": "risk-director", "comment": "暂缓审批"}),
        config=config,
    )
    assert aborted["status"] == "rejected"
    assert "审批终止归档" in aborted["final_report"]
    assert any(a["event_type"] == "HITL_ABORT" for a in obs.get_audits(tid))


class _HallucinatingLLM(LLMGateway):
    """Fake live LLM that deliberately injects an ungrounded financial figure during synthesis."""

    def __init__(self) -> None:
        super().__init__(offline_mode=False)

    async def acomplete(self, role, messages, **kwargs) -> LLMResponse:  # type: ignore[override]
        metrics = LLMCallMetrics(
            role=role,
            provider="vllm",
            model="mock-hallucinator",
            ttft_ms=10.0,
            tpot_ms=2.0,
            total_ms=20.0,
            prompt_tokens=100,
            completion_tokens=40,
        )
        if role == "router":
            return LLMResponse(content='{"route_type":"complex_analysis","reason":""}', metrics=metrics)
        if role == "planner":
            return LLMResponse(content="{}", metrics=metrics)
        if role == "sql":
            return LLMResponse(
                content=(
                    "SELECT c.stock_code, c.company_name, fs.report_year, fs.report_period, fs.scope, "
                    "fs.revenue, fs.operating_cash_flow, fs.capex, fs.total_assets, fs.total_liabilities, "
                    "fs.cash_and_equiv, fs.short_term_debt "
                    "FROM fin_data.financial_statements fs JOIN fin_data.companies c ON fs.stock_code = c.stock_code "
                    "WHERE fs.stock_code = '300750' AND fs.scope = 'consolidated' AND fs.report_year = 2025 AND fs.report_period = 'FY'"
                ),
                metrics=metrics,
            )
        if role == "synthesizer":
            return LLMResponse(
                content="宁德时代2025年编造营业收入 99999.88 亿元，资产负债率 98.76% [cite:SQL-01]。",
                metrics=metrics,
            )
        return LLMResponse(content='{"passed":true,"issues":[]}', metrics=metrics)


async def test_critic_blocks_hallucinated_numbers_and_triggers_fail_closed() -> None:
    issues = verify_numeric_grounding(
        "营收 99999.88 亿元，现金短债比 2.50 倍",
        [{"success": True, "data": {"rows": [{"revenue": "3500.0000"}]}}],
    )
    assert len(issues) == 2
    assert all(i.category == "ungrounded_number" for i in issues)

    saver = MemorySaver()
    obs = ObservabilityManager()
    graph = build_financial_graph(
        checkpointer=saver,
        llm_gateway=_HallucinatingLLM(),
        mcp_hub=MCPToolHub("inprocess"),
        observability=obs,
    )
    tid = "t-fail-closed-01"
    state = make_initial_state(
        thread_id=tid,
        user_id="analyst-fc",
        user_role="credit_analyst",
        user_query="分析宁德时代(300750)2025年财务与风险",
        max_revisions=1,
    )
    result = await graph.ainvoke(state, config={"configurable": {"thread_id": tid}})
    assert result["status"] == "failed_closed"
    assert result["verification_passed"] is False
    assert "Fail-Closed" in result["final_report"]
    assert any(a["event_type"] == "FAIL_CLOSED" for a in obs.get_audits(tid))


class _SQLRepairMockLLM(LLMGateway):
    """Returns a broken SQL column on attempt 1 and repairs it on attempt 2."""

    def __init__(self) -> None:
        super().__init__(offline_mode=False)
        self.sql_calls = 0

    async def acomplete(self, role, messages, **kwargs) -> LLMResponse:  # type: ignore[override]
        metrics = LLMCallMetrics(
            role=role,
            provider="vllm",
            model="mock-sql-repair",
            ttft_ms=8.0,
            tpot_ms=1.5,
            total_ms=15.0,
            prompt_tokens=80,
            completion_tokens=30,
        )
        if role == "router":
            return LLMResponse(content='{"route_type":"complex_analysis","reason":""}', metrics=metrics)
        if role == "planner":
            return LLMResponse(
                content='{"tasks":[{"task_id":"repair_sql","tool_target":"fin_sql","intent":"查询宁德时代2025年营收","scope":"consolidated"}]}',
                metrics=metrics,
            )
        if role == "sql":
            self.sql_calls += 1
            if self.sql_calls == 1:
                return LLMResponse(
                    content="SELECT nonexistent_revenue_col FROM fin_data.financial_statements WHERE stock_code = '300750'",
                    metrics=metrics,
                )
            return LLMResponse(
                content=(
                    "SELECT c.stock_code, c.company_name, fs.report_year, fs.report_period, fs.scope, "
                    "fs.revenue, fs.operating_cash_flow, fs.capex, fs.total_assets, fs.total_liabilities, "
                    "fs.cash_and_equiv, fs.short_term_debt "
                    "FROM fin_data.financial_statements fs JOIN fin_data.companies c ON fs.stock_code = c.stock_code "
                    "WHERE fs.stock_code = '300750' AND fs.scope = 'consolidated' AND fs.report_year = 2025 AND fs.report_period = 'FY'"
                ),
                metrics=metrics,
            )
        if role == "synthesizer":
            return LLMResponse(content="", metrics=metrics)  # Fall back to deterministic grounded memo
        return LLMResponse(content='{"passed":true,"issues":[]}', metrics=metrics)


async def test_sql_auto_repair_recovers_on_second_attempt() -> None:
    saver = MemorySaver()
    obs = ObservabilityManager()
    mock_llm = _SQLRepairMockLLM()
    graph = build_financial_graph(
        checkpointer=saver,
        llm_gateway=mock_llm,
        mcp_hub=MCPToolHub("inprocess"),
        observability=obs,
        enable_hitl=False,
    )
    tid = "t-sql-repair-01"
    state = make_initial_state(
        thread_id=tid,
        user_id="analyst-sql",
        user_role="credit_analyst",
        user_query="分析宁德时代(300750)2025年营收与现金流压力",
    )
    result = await graph.ainvoke(state, config={"configurable": {"thread_id": tid}})
    assert result["status"] == "completed"
    sql_obs = [o for o in result["observations"] if o["tool_name"] == "query_financial_sql"]
    assert len(sql_obs) >= 1
    assert sql_obs[0]["success"] is True
    assert sql_obs[0]["attempts"] == 2
    assert sql_obs[0]["repaired"] is True


def test_llm_gateway_routing_and_pii_redaction() -> None:
    masked = redact_pii("联系人13812345678，台账DEMO-FAC-001，邮箱a@b.com，身份证11010119900101123X")
    assert "13812345678" not in masked
    assert "DEMO-FAC-001" not in masked
    assert "a@b.com" not in masked
    assert "11010119900101123X" not in masked

    on_prem = Settings(
        llm_mode="ON_PREM",
        api_base_url="https://api.example.com/v1",
        api_model="gpt-4o",
        api_key="sk-test",
    )
    gw_on_prem = LLMGateway(on_prem, offline_mode=False)
    for role in ("router", "planner", "sql", "synthesizer", "critic"):
        provider, *_ = gw_on_prem.resolve_route(role)  # type: ignore[arg-type]
        assert provider == "vllm"

    hybrid = Settings(
        llm_mode="HYBRID",
        api_base_url="https://api.example.com/v1",
        api_model="frontier-model",
        api_key="sk-test",
    )
    gw_hybrid = LLMGateway(hybrid, offline_mode=False)
    assert gw_hybrid.resolve_route("router")[0] == "vllm"
    assert gw_hybrid.resolve_route("sql")[0] == "vllm"
    assert gw_hybrid.resolve_route("synthesizer")[0] == "api"

    dynamic_lora = Settings(
        llm_mode="ON_PREM",
        vllm_model="qwen25-7b-base",
        vllm_specialist_model="fin-sql-lora",
    )
    gw_lora = LLMGateway(dynamic_lora, offline_mode=False)
    assert gw_lora.resolve_route("router")[2] == "fin-sql-lora"
    assert gw_lora.resolve_route("sql")[2] == "fin-sql-lora"
    assert gw_lora.resolve_route("planner")[2] == "qwen25-7b-base"
    assert gw_lora.resolve_route("synthesizer")[2] == "qwen25-7b-base"
    assert gw_lora.resolve_route("critic")[2] == "qwen25-7b-base"
