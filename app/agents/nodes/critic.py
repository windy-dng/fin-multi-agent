"""Critic / Verifier node: deterministic numeric grounding, scope consistency, and Fail-Closed guard."""

from __future__ import annotations

import json
import re
import time
from decimal import Decimal, InvalidOperation
from typing import Any

from app.agents.state import AgentState, VerificationIssue
from app.infra.llm_gateway import LLMGateway
from app.infra.observability import ObservabilityManager

# Match financial quantities attached to financial units in the draft report.
_FIN_NUM_WITH_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(-?\d+(?:\.\d+)?)\s*(亿元|万元|元/股|元|%|倍)"
)
_RAW_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])")


def _to_decimal(text: str) -> Decimal | None:
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def collect_authorized_numbers(observations: list[dict[str, Any]]) -> list[Decimal]:
    """Collect every numeric value returned by successful MCP tool observations."""
    numbers: list[Decimal] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, (int, float)):
            d = _to_decimal(str(obj))
            if d is not None:
                numbers.append(d)
        elif isinstance(obj, str):
            for match in _RAW_NUMBER_RE.findall(obj):
                d = _to_decimal(match)
                if d is not None:
                    numbers.append(d)
        elif isinstance(obj, dict):
            for val in obj.values():
                _walk(val)
        elif isinstance(obj, list):
            for val in obj:
                _walk(val)

    for item in observations:
        if item.get("success"):
            _walk(item.get("data"))
    return numbers


def verify_numeric_grounding(
    draft: str, observations: list[dict[str, Any]]
) -> list[VerificationIssue]:
    """Verify every financial quantity in draft traces back to a recorded tool observation."""
    authorized = collect_authorized_numbers(observations)
    issues: list[VerificationIssue] = []
    seen_ungrounded: set[str] = set()

    for raw_num, unit in _FIN_NUM_WITH_UNIT_RE.findall(draft):
        val = _to_decimal(raw_num)
        if val is None:
            continue
        matched = any(abs(val - ref) <= Decimal("0.01") for ref in authorized)
        if not matched and f"{raw_num}{unit}" not in seen_ungrounded:
            seen_ungrounded.add(f"{raw_num}{unit}")
            issues.append(
                VerificationIssue(
                    severity="blocker",
                    category="ungrounded_number",
                    detail=f"草稿中出现未在任何工具返回结果中查证的数值：{raw_num}{unit}",
                )
            )
    return issues


def verify_scope_and_completeness(state: AgentState) -> list[VerificationIssue]:
    """Check tool success completeness and consolidated vs parent statement scope consistency."""
    issues: list[VerificationIssue] = []
    observations = state.get("observations", [])
    successful = [o for o in observations if o.get("success")]

    if not successful:
        issues.append(
            VerificationIssue(
                severity="blocker",
                category="missing_evidence",
                detail="所有多源工具均未返回有效数据，无法支持合规结论输出。",
            )
        )
        return issues

    if state.get("route_type") == "complex_analysis":
        sql_obs = [o for o in observations if o["tool_name"] == "query_financial_sql"]
        if sql_obs and not any(o.get("success") for o in sql_obs):
            issues.append(
                VerificationIssue(
                    severity="blocker",
                    category="missing_evidence",
                    detail="结构化财务 SQL 查询全部失败，缺乏底层财务数据支撑。",
                )
            )

        # Check scope consistency: if both parent and consolidated rows exist, draft must disclose both
        scopes_seen: set[str] = set()
        for o in successful:
            if o["tool_name"] == "query_financial_sql" and isinstance(o["data"], dict):
                for row in o["data"].get("rows") or []:
                    if row.get("scope"):
                        scopes_seen.add(str(row["scope"]))
        draft = state.get("draft_report") or ""
        if {"consolidated", "parent"} <= scopes_seen and ("母公司" not in draft or "合并" not in draft):
            issues.append(
                VerificationIssue(
                    severity="blocker",
                    category="scope_mismatch",
                    detail="底层工具同时返回了合并报表与母公司报表数据，草稿未显式区分两种口径。",
                )
            )
    return issues


def make_critic_node(llm: LLMGateway, obs: ObservabilityManager):
    async def critic_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        draft = state.get("draft_report") or ""
        observations = state.get("observations", [])
        metrics_out: list[dict[str, Any]] = []

        # 1. Hard deterministic verification (code-enforced)
        issues = verify_scope_and_completeness(state)
        issues.extend(verify_numeric_grounding(draft, observations))

        # 2. Optional semantic cross-source Critic via LLM when live
        if not issues and not llm.offline_mode and state.get("route_type") == "complex_analysis":
            try:
                resp = await llm.acomplete(
                    "critic",
                    [
                        {
                            "role": "system",
                            "content": (
                                "你是金融风控核验官。检查备忘录草稿是否存在口径错位、报告期混淆或无依据推论。"
                                '仅输出 JSON：{"passed":true|false,"issues":[{"severity":"blocker"|"warning",'
                                '"category":"scope_mismatch"|"unit_error"|"missing_evidence","detail":"..."}]}'
                            ),
                        },
                        {"role": "user", "content": draft},
                    ],
                    temperature=0.0,
                    max_tokens=256,
                    response_format={"type": "json_object"},
                )
                metrics_out.append(resp.metrics.to_dict())
                parsed = json.loads(resp.content)
                if parsed.get("passed") is False:
                    for item in parsed.get("issues") or []:
                        if item.get("severity") == "blocker":
                            issues.append(
                                VerificationIssue(
                                    severity="blocker",
                                    category=item.get("category", "scope_mismatch"),
                                    detail=item.get("detail", "Critic 语义核验未通过"),
                                )
                            )
            except Exception:
                pass

        blockers = [i for i in issues if i.severity == "blocker"]
        passed = len(blockers) == 0
        next_rev = state.get("revision_count", 0) + (0 if passed else 1)

        obs.record_span(
            state["thread_id"],
            "critic",
            t0,
            status="passed" if passed else "failed",
            metadata={"blocker_count": len(blockers), "revision_count": next_rev},
        )
        return {
            "verification_passed": passed,
            "verification_issues": [i.model_dump() for i in issues],
            "revision_count": next_rev,
            "llm_metrics": metrics_out,
            "step_count": state.get("step_count", 0) + 1,
        }

    return critic_node


def make_fail_closed_node(obs: ObservabilityManager):
    async def fail_closed_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        issues = state.get("verification_issues") or []
        sanitized_lines: list[str] = []
        ungrounded_count = sum(1 for item in issues if item.get("category") == "ungrounded_number")
        if ungrounded_count:
            sanitized_lines.append(
                f"- [ungrounded_number] 检测到 {ungrounded_count} 处未经工具查证的财务数值，已全部拦截（原始明细已写入审计日志）"
            )
        for item in issues:
            if item.get("category") != "ungrounded_number":
                sanitized_lines.append(f"- [{item.get('category')}] {item.get('detail')}")
        bullet_lines = "\n".join(sanitized_lines)
        report = (
            "## 【Fail-Closed 核验阻断：拒绝输出未验证结论】\n"
            f"系统在达到最大重试预算（{state.get('max_revisions', 2)} 次）后，仍存在以下未消除的数据或口径核验阻断项：\n"
            f"{bullet_lines}\n\n"
            "为严格遵守金融零幻觉风控准则，系统已中止正式报告生成，请补充原始披露材料或缩小查询范围后重试。"
        )
        await obs.record_audit(
            state["thread_id"],
            state["user_id"],
            "FAIL_CLOSED",
            {"issues": issues, "revision_count": state.get("revision_count", 0)},
        )
        obs.record_span(state["thread_id"], "fail_closed", t0, status="failed_closed")
        return {
            "final_report": report,
            "status": "failed_closed",
        }

    return fail_closed_node
