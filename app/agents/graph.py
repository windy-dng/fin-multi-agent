"""Compiled LangGraph StateGraph wiring Router, Planner, Parallel MCP Workers, Critic, and HITL."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.nodes.critic import make_critic_node, make_fail_closed_node
from app.agents.nodes.executor import (
    dispatch_workers,
    make_calc_aggregate_node,
    make_worker_node,
)
from app.agents.nodes.hitl import (
    make_abort_audit_node,
    make_final_commit_node,
    make_hitl_gate_node,
)
from app.agents.nodes.planner import make_planner_node
from app.agents.nodes.router import make_compliance_reject_node, make_router_node
from app.agents.nodes.synthesizer import make_synthesizer_node
from app.agents.state import AgentState
from app.infra.llm_gateway import LLMGateway
from app.infra.observability import ObservabilityManager
from app.mcp_servers.client import MCPToolHub


def _route_after_router(state: AgentState) -> str:
    if state.get("route_type") == "reject":
        return "compliance_reject"
    return "planner"


def _route_after_critic(state: AgentState) -> str:
    if not state.get("verification_passed", False):
        rev = state.get("revision_count", 0)
        max_rev = state.get("max_revisions", 2)
        steps = state.get("step_count", 0)
        max_steps = state.get("max_steps", 16)
        if rev <= max_rev and steps < max_steps:
            return "planner"
        return "fail_closed"
    if state.get("hitl_required", False):
        return "hitl_gate"
    return "final_commit"


def _route_after_hitl(state: AgentState) -> str:
    decision = state.get("hitl_decision") or {}
    action = decision.get("action")
    if action == "approve":
        return "final_commit"
    if action == "revise":
        return "planner"
    return "abort_audit"


def build_financial_graph(
    *,
    checkpointer: Any,
    llm_gateway: LLMGateway | None = None,
    mcp_hub: MCPToolHub | None = None,
    observability: ObservabilityManager | None = None,
    enable_critic: bool = True,
    enable_hitl: bool = True,
) -> Any:
    """Compile the full multi-source financial due diligence StateGraph.

    ``enable_critic`` and ``enable_hitl`` flags also power reproducible ablation benchmarks.
    """
    llm = llm_gateway or LLMGateway()
    hub = mcp_hub or MCPToolHub()
    obs = observability or ObservabilityManager()

    builder = StateGraph(AgentState)
    builder.add_node("router", make_router_node(llm, obs))
    builder.add_node("compliance_reject", make_compliance_reject_node(obs))
    builder.add_node("planner", make_planner_node(llm, obs))
    builder.add_node("worker_exec", make_worker_node(hub, llm, obs))
    builder.add_node("calc_and_aggregate", make_calc_aggregate_node(hub, obs))
    builder.add_node("synthesizer", make_synthesizer_node(llm, obs))
    builder.add_node("critic", make_critic_node(llm, obs))
    builder.add_node("fail_closed", make_fail_closed_node(obs))
    builder.add_node("hitl_gate", make_hitl_gate_node(obs))
    builder.add_node("final_commit", make_final_commit_node(obs))
    builder.add_node("abort_audit", make_abort_audit_node(obs))

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        _route_after_router,
        {"compliance_reject": "compliance_reject", "planner": "planner"},
    )
    builder.add_edge("compliance_reject", END)

    builder.add_conditional_edges(
        "planner",
        dispatch_workers,
        ["worker_exec", "calc_and_aggregate"],
    )
    builder.add_edge("worker_exec", "calc_and_aggregate")
    builder.add_edge("calc_and_aggregate", "synthesizer")

    if enable_critic:
        builder.add_edge("synthesizer", "critic")

        def _critic_router(state: AgentState) -> str:
            target = _route_after_critic(state)
            if target == "hitl_gate" and not enable_hitl:
                return "final_commit"
            return target

        builder.add_conditional_edges(
            "critic",
            _critic_router,
            {
                "planner": "planner",
                "fail_closed": "fail_closed",
                "hitl_gate": "hitl_gate",
                "final_commit": "final_commit",
            },
        )
    else:
        # Ablation mode: bypass Critic directly to HITL or commit
        builder.add_conditional_edges(
            "synthesizer",
            lambda s: "hitl_gate" if (enable_hitl and s.get("hitl_required")) else "final_commit",
            {"hitl_gate": "hitl_gate", "final_commit": "final_commit"},
        )

    builder.add_edge("fail_closed", END)
    builder.add_conditional_edges(
        "hitl_gate",
        _route_after_hitl,
        {"final_commit": "final_commit", "planner": "planner", "abort_audit": "abort_audit"},
    )
    builder.add_edge("final_commit", END)
    builder.add_edge("abort_audit", END)

    return builder.compile(checkpointer=checkpointer)
