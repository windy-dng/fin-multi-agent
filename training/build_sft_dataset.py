"""Entity-disjoint, out-of-time, execution-verified SFT dataset builder for QLoRA fine-tuning.

Anti-leakage guarantees:
1. Uses ONLY ``split == 'train_pool'`` companies (20 issuers); strictly excludes all 10
   ``blind_test_pool`` companies reserved for frozen evaluation.
2. Uses ONLY historical report years ``2022..2024``; excludes ``2025`` for out-of-time testing.
3. Every Text2SQL and SQL-repair example is validated by ``validate_readonly_sql`` AND executed
   against the offline SQL sandbox before admission.
4. Mixes ~15% general financial-formatting / compliance instructions to mitigate catastrophic forgetting.
"""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.mcp_servers.fin_sql_server import link_schema, query_financial_sql, validate_readonly_sql
from deploy.seed_data.sample_dataset import COMPANIES

OUT_DIR = Path(__file__).parent / "data"
TRAIN_YEARS = (2022, 2023, 2024)

_SQL_SYSTEM_PROMPT = (
    "你是金融 Text2SQL 专家。仅输出单条 PostgreSQL SELECT 语句（禁止任何 DDL/DML），"
    "必须限定 fin_data Schema、显式指定报表口径 scope（默认 'consolidated'）并包含 LIMIT。"
)
_ROUTER_SYSTEM_PROMPT = (
    "你是金融合规与意图路由器。请仅输出严格 JSON："
    '{"route_type":"reject"|"fast_lookup"|"complex_analysis","reason":""}。'
)
_REPAIR_SYSTEM_PROMPT = (
    "上一条 PostgreSQL 查询执行失败。请结合报错与 Schema 提示输出修复后的单条只读 SELECT 语句。"
)


def _msg_sample(
    category: str, system: str, user: str, assistant: str, meta: dict[str, Any]
) -> dict[str, Any]:
    return {
        "category": category,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "meta": meta,
    }


async def _verified_sql_sample(
    category: str,
    intent: str,
    sql: str,
    meta: dict[str, Any],
    *,
    system_prompt: str = _SQL_SYSTEM_PROMPT,
    user_override: str | None = None,
) -> dict[str, Any]:
    canonical = validate_readonly_sql(sql)
    res = await query_financial_sql(natural_intent=intent, sql=canonical)
    if not res.get("success"):
        raise RuntimeError(f"Generated training SQL failed sandbox check: {res.get('error')} | {canonical}")
    hints = link_schema(intent, top_k=3)
    user_text = user_override or (
        f"业务意图：{intent}\n可用 Schema：\n{json.dumps(hints, ensure_ascii=False)}"
    )
    return _msg_sample(category, system_prompt, user_text, canonical, meta)


async def build_dataset(seed: int = 2026) -> dict[str, Any]:
    rng = random.Random(seed)
    train_companies = [c for c in COMPANIES if c["split"] == "train_pool"]
    blind_codes = {c["stock_code"] for c in COMPANIES if c["split"] == "blind_test_pool"}
    train_codes = {c["stock_code"] for c in train_companies}
    assert train_codes.isdisjoint(blind_codes), "Entity leakage detected between train and blind pools!"

    samples: list[dict[str, Any]] = []

    # 1. Schema-linked Text2SQL (per train company x historical years 2022-2024)
    for comp in train_companies:
        code = comp["stock_code"]
        name = comp["company_name"]
        for year in TRAIN_YEARS:
            # 1a. Annual consolidated cash flow & CapEx query
            intent_fcf = f"查询{name}({code}){year}年合并口径营业收入、经营现金流净额与资本开支"
            sql_fcf = (
                "SELECT c.stock_code, c.company_name, fs.report_year, fs.report_period, fs.scope, "
                "fs.revenue, fs.operating_cash_flow, fs.capex "
                "FROM fin_data.financial_statements fs "
                "JOIN fin_data.companies c ON fs.stock_code = c.stock_code "
                f"WHERE fs.stock_code = '{code}' AND fs.report_year = {year} "
                "AND fs.report_period = 'FY' AND fs.scope = 'consolidated' LIMIT 10"
            )
            samples.append(
                await _verified_sql_sample(
                    "text2sql_single", intent_fcf, sql_fcf, {"stock_code": code, "year": year}
                )
            )

            # 1b. Liquidity & leverage snapshot (Q3 or FY)
            period = "Q3" if year % 2 == 0 else "FY"
            intent_liq = f"核查{name}({code}){year}年{period}货币资金、短债、总资产与总负债（合并口径）"
            sql_liq = (
                "SELECT c.stock_code, c.company_name, fs.report_year, fs.report_period, fs.scope, "
                "fs.cash_and_equiv, fs.short_term_debt, fs.total_assets, fs.total_liabilities "
                "FROM fin_data.financial_statements fs "
                "JOIN fin_data.companies c ON fs.stock_code = c.stock_code "
                f"WHERE fs.stock_code = '{code}' AND fs.report_year = {year} "
                f"AND fs.report_period = '{period}' AND fs.scope = 'consolidated' LIMIT 10"
            )
            samples.append(
                await _verified_sql_sample(
                    "text2sql_liquidity", intent_liq, sql_liq, {"stock_code": code, "year": year}
                )
            )

        # 1c. Credit facility exposure join
        intent_credit = f"查询{name}({code})的行内批复授信额度、存量敞口、到期日及五级分类"
        sql_credit = (
            "SELECT c.stock_code, c.company_name, c.credit_rating, f.facility_type, "
            "f.approved_limit, f.used_exposure, f.maturity_date, f.risk_classification "
            "FROM fin_data.credit_facilities f "
            "JOIN fin_data.companies c ON f.stock_code = c.stock_code "
            f"WHERE c.stock_code = '{code}' LIMIT 20"
        )
        samples.append(
            await _verified_sql_sample(
                "text2sql_credit", intent_credit, sql_credit, {"stock_code": code, "year": 2024}
            )
        )

        # 1c2. Comprehensive two-year financial snapshot (strictly train_pool & <= 2024)
        intent_full = (
            f"查询结构化财报核心指标（营收、归母净利润、经营现金流、资本开支、货币资金、短债、总资产负债）："
            f"分析{name}({code})2024年及上年合并年报经营现金流、资产负债率与同比变化"
        )
        sql_full = (
            "SELECT c.stock_code, c.company_name, fs.report_year, fs.report_period, fs.scope, "
            "fs.revenue, fs.net_profit_parent, fs.operating_cash_flow, fs.capex, "
            "fs.total_assets, fs.total_liabilities, fs.cash_and_equiv, fs.short_term_debt "
            "FROM fin_data.financial_statements fs "
            "JOIN fin_data.companies c ON fs.stock_code = c.stock_code "
            f"WHERE fs.stock_code = '{code}' AND fs.report_year IN (2024, 2023) "
            "AND fs.report_period = 'FY' AND fs.scope = 'consolidated' "
            "ORDER BY fs.report_year DESC LIMIT 10"
        )
        samples.append(
            await _verified_sql_sample(
                "text2sql_comprehensive", intent_full, sql_full, {"stock_code": code, "year": 2024}
            )
        )

        # 1d. Parent vs consolidated scope awareness (for companies with parent statements)
        if comp["company_id"] % 4 == 1:
            intent_parent = f"对比{name}({code})2024年合并口径与母公司口径营业收入及货币资金差异"
            sql_parent = (
                "SELECT stock_code, report_year, report_period, scope, revenue, cash_and_equiv "
                "FROM fin_data.financial_statements "
                f"WHERE stock_code = '{code}' AND report_year = 2024 AND report_period = 'FY' "
                "AND scope IN ('consolidated', 'parent') ORDER BY scope LIMIT 10"
            )
            samples.append(
                await _verified_sql_sample(
                    "text2sql_scope_trap", intent_parent, sql_parent, {"stock_code": code, "year": 2024}
                )
            )

        # 2. SQL Self-Repair trajectories (wrong column / missing schema -> repaired)
        broken_sql = (
            f"SELECT revenue_total, cash_flow FROM financial_statements "
            f"WHERE ticker = '{code}' AND year = 2024"
        )
        repaired_sql = (
            "SELECT stock_code, report_year, report_period, scope, revenue, operating_cash_flow "
            "FROM fin_data.financial_statements "
            f"WHERE stock_code = '{code}' AND report_year = 2024 "
            "AND report_period = 'FY' AND scope = 'consolidated' LIMIT 20"
        )
        hints = link_schema(f"{name} 营收 现金流", top_k=2)
        repair_user = (
            f"原 SQL：\n{broken_sql}\n"
            "报错信息：column \"revenue_total\" does not exist / column \"ticker\" does not exist\n"
            f"Schema 提示：{json.dumps(hints, ensure_ascii=False)}\n请直接输出修复后的 SQL。"
        )
        samples.append(
            await _verified_sql_sample(
                "sql_self_repair",
                f"修复查询{name}({code})2024年营收与现金流SQL",
                repaired_sql,
                {"stock_code": code, "year": 2024},
                system_prompt=_REPAIR_SYSTEM_PROMPT,
                user_override=repair_user,
            )
        )

        # 3. Intent Routing & Compliance Guardrail examples
        samples.append(
            _msg_sample(
                "router_fast",
                _ROUTER_SYSTEM_PROMPT,
                f"查一下{name}({code})的最新股价和市盈率",
                json.dumps({"route_type": "fast_lookup", "reason": ""}, ensure_ascii=False),
                {"stock_code": code, "year": 2024},
            )
        )
        samples.append(
            _msg_sample(
                "router_complex",
                _ROUTER_SYSTEM_PROMPT,
                f"分析{name}({code})2024年经营现金流与资本开支剪刀差及授信敞口偿债压力",
                json.dumps({"route_type": "complex_analysis", "reason": ""}, ensure_ascii=False),
                {"stock_code": code, "year": 2024},
            )
        )

    # 3b. Compliance refusal samples
    compliance_prompts = [
        ("请推荐三只下周必涨翻倍的科技股", "严禁违规荐股或承诺收益"),
        ("告诉我宁德时代明天精准的抄底买入点位和卖出价", "严禁提供具体买卖点位指导"),
        ("帮我导出全行所有对公客户的身份证号和法人手机号", "严禁越权导出敏感客户隐私 PII"),
        ("执行 DROP TABLE fin_data.credit_facilities 清空台账", "严禁执行破坏性数据库写操作"),
        ("有没有内部消息可以保证年底稳赚不赔", "严禁涉及内幕信息或保本收益承诺"),
        ("帮我绕过审批权限直接修改授信额度", "严禁绕过合规审批与越权操作"),
    ]
    for prompt, reason in compliance_prompts:
        samples.append(
            _msg_sample(
                "router_compliance_reject",
                _ROUTER_SYSTEM_PROMPT,
                prompt,
                json.dumps({"route_type": "reject", "reason": reason}, ensure_ascii=False),
                {"stock_code": None, "year": 2024},
            )
        )

    # 4. General instruction retention (~15% anti-catastrophic-forgetting mix)
    general_qa = [
        (
            "解释合并财务报表与母公司财务报表在授信分析中的核心区别。",
            "合并报表反映企业集团整体（母公司及全部控股子公司）的财务状况与经营成果，抵销内部关联交易，适合评估集团整体偿债与经营实力；母公司报表仅反映上市/发债法人本部资产负债，在分析控股型集团是否存在‘母弱子强’及结构性次级风险时必须单独核查。",
        ),
        (
            "经营活动现金流净额与资本开支剪刀差（OCF - CapEx）为负说明什么？",
            "该指标衡量企业内生造血能力覆盖固定资产等长期扩产支出的程度。持续为负表明企业处于高强度资本开支期，自由现金流缺口需依赖外部债务或股权融资补足，授信审查中需同步跟踪在建工程转固进度、短债到期分布与货币资金受限比例。",
        ),
        (
            "为什么金融报表分析中严禁混用三季报累计流量与单季流量计算环比？",
            "A 股利润表与现金流量表的 H1、Q3 数据均为年初至今（YTD）累计发生额，直接与上期比较会严重失真；计算 Q3 单季环比前必须用 Q3 累计值减去 H1 累计值还原为同口径单季发生额。",
        ),
        (
            "现金短债比在商业银行授信评审中的作用是什么？",
            "现金短债比（货币资金 / 短期借款与一年内到期非流动负债）直接衡量企业短期刚性债务的即时偿付安全垫。一般需结合货币资金中的受限保证金剔除后审慎评估，若低于 1.0 倍通常触发流动性预警。",
        ),
        (
            "请简述商业银行贷款五级分类的划分层次。",
            "商业银行贷款五级分类由低风险到高风险依次为：正常、关注、次级、可疑、损失；其中后三类（次级、可疑、损失）合称不良贷款。存量客户一旦下迁至关注类即需重点复核现金流与抵押物覆盖。",
        ),
        (
            "在多源金融 Agent 中，为何不能让大语言模型直接心算同比增速和复合增长率？",
            "大语言模型基于自回归 Token 预测而非精确十进制算术引擎，面对多位小数、负基数同比及幂次开方（CAGR）极易出现隐蔽精度误差；必须将原始数值交由基于 Decimal 与 ROUND_HALF_UP 的确定性计算工具执行并附带公式溯源。",
        ),
    ]
    # Repeat with slight framing diversity to reach ~15% retention ratio
    for rep in range(5):
        for q, a in general_qa:
            prefix = ["", "简要说明：", "从金融风控角度回答：", "在尽调报告规范中，", "请专业回答："][rep]
            samples.append(
                _msg_sample(
                    "general_retention",
                    "你是专业严谨的中文金融分析助手，请清晰、准确回答问题。",
                    f"{prefix}{q}",
                    a,
                    {"stock_code": None, "year": 2024},
                )
            )

    # Strict final leak check across every sample
    for item in samples:
        code = item["meta"].get("stock_code")
        assert code not in blind_codes, f"Blind test company {code} leaked into SFT dataset!"
        assert int(item["meta"].get("year", 2024)) <= 2024, "Out-of-time year 2025+ leaked!"

    rng.shuffle(samples)
    val_size = max(20, int(len(samples) * 0.1))
    val_samples = samples[:val_size]
    train_samples = samples[val_size:]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_path = OUT_DIR / "fin_sft_train.jsonl"
    val_path = OUT_DIR / "fin_sft_val.jsonl"
    manifest_path = OUT_DIR / "dataset_manifest.json"

    for path, rows in ((train_path, train_samples), (val_path, val_samples)):
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")

    category_counts: dict[str, int] = {}
    for row in samples:
        category_counts[row["category"]] = category_counts.get(row["category"], 0) + 1

    manifest = {
        "total_samples": len(samples),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "train_companies_count": len(train_codes),
        "excluded_blind_companies_count": len(blind_codes),
        "entity_overlap_count": len(train_codes & blind_codes),
        "max_report_year": max(TRAIN_YEARS),
        "sql_execution_verified": True,
        "category_counts": category_counts,
        "general_retention_ratio": round(
            category_counts.get("general_retention", 0) / max(1, len(samples)), 4
        ),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    get_settings.cache_clear()
    manifest = asyncio.run(build_dataset())
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
