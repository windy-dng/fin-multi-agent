"""Schema-linked, read-only financial SQL with an explicitly selected fixture backend."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from contextlib import closing
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import sqlglot
from psycopg import Error as PostgresError
from psycopg_pool import PoolTimeout
from sqlglot import exp
from sqlglot.errors import ErrorLevel, SqlglotError
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.scope import Scope, traverse_scope

from app.core.config import get_settings
from app.infra.db import database
from app.mcp_servers.runtime import create_server, run_server

mcp = create_server("fin-sql")
ROW_LIMIT = 200
_UNIT_NOTE = (
    "金额单位为人民币亿元（CNY_100M）。同比须匹配报告期和口径，H1/Q3 的流量为年初至今累计。"
)
_JOIN_KEY = "stock_code → fin_data.companies.stock_code"

SCHEMA_CATALOG: dict[str, dict[str, Any]] = {
    "fin_data.companies": {
        "description": "A 股主体、行业、评级与训练/盲测归属",
        "columns": {
            "company_id": "企业主键",
            "stock_code": "六位股票代码",
            "company_name": "公司名称",
            "industry_sw1": "申万一级行业",
            "industry_group": "样本行业分组",
            "credit_rating": "信用评级",
            "split": "主体数据集划分",
            "updated_at": "更新时间",
        },
        "enums": {"split": ["train_pool", "blind_test_pool"]},
        "join_keys": [_JOIN_KEY],
        "keywords": [
            "企业",
            "公司",
            "名称",
            "行业",
            "行业分类",
            "板块",
            "评级",
            "股票代码",
            "盲测",
        ],
    },
    "fin_data.financial_statements": {
        "description": "标准化利润、现金流与资产负债表；期间流量均为年初至报告期末累计",
        "columns": {
            "id": "记录主键",
            "stock_code": "股票代码",
            "report_year": "报告年度",
            "report_period": "报告期",
            "scope": "合并或母公司报表",
            "currency": "币种 CNY",
            "unit": "金额单位 CNY_100M",
            "revenue": "营业总收入",
            "net_profit_parent": "归母净利润",
            "operating_cash_flow": "经营活动现金流净额",
            "capex": "资本开支",
            "total_assets": "总资产",
            "total_liabilities": "总负债",
            "cash_and_equiv": "货币资金",
            "short_term_debt": "短期借款及一年内到期非流动负债",
            "roe_weighted": "加权 ROE，单位 %",
            "current_assets": "流动资产",
            "current_liabilities": "流动负债",
        },
        "enums": {
            "report_period": ["Q1", "H1", "Q3", "FY"],
            "scope": ["consolidated", "parent"],
            "currency": ["CNY"],
            "unit": ["CNY_100M"],
        },
        "unit_note": _UNIT_NOTE,
        "join_keys": [_JOIN_KEY, "同口径比较键 (stock_code, report_period, scope, unit)"],
        "keywords": [
            "财报",
            "报表",
            "收入",
            "营收",
            "利润",
            "现金流",
            "资本开支",
            "资本支出",
            "剪刀差",
            "流动",
            "资产",
            "负债",
            "短债",
            "偿债",
            "母公司",
            "合并",
            "同比",
            "环比",
            "季度",
        ],
    },
    "fin_data.credit_facilities": {
        "description": "匿名授信台账的批复额度、存量敞口、到期日及风险分类",
        "columns": {
            "facility_id": "台账主键",
            "source_key": "脱敏授信记录编号",
            "stock_code": "股票代码",
            "facility_type": "授信业务品种",
            "approved_limit": "批复授信额度",
            "used_exposure": "已用授信敞口",
            "maturity_date": "到期日",
            "risk_classification": "五级风险分类",
        },
        "enums": {"risk_classification": ["正常", "关注", "次级", "可疑", "损失"]},
        "unit_note": "approved_limit、used_exposure 单位为人民币亿元（CNY_100M）。",
        "join_keys": [_JOIN_KEY],
        "keywords": ["授信", "五级", "风险分类", "额度", "敞口", "用信", "到期", "流贷", "台账"],
    },
}


@mcp.tool()
def link_schema(intent: str, top_k: int = 3) -> list[dict]:
    """Rank relevant business tables and return column, join, unit and enum hints."""
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    query = intent.casefold()

    def relevance(entry: tuple[str, dict]) -> int:
        name, meta = entry
        matches = sum(word.casefold() in query for word in meta["keywords"])
        fields = sum(field in query for field in meta["columns"])
        enum_matches = sum(
            value.casefold() in query for values in meta["enums"].values() for value in values
        )
        return 8 * (name.split(".")[1] in query) + 3 * fields + 2 * matches + enum_matches

    ranked = sorted(SCHEMA_CATALOG.items(), key=relevance, reverse=True)
    return [
        {"table": name, **{k: v for k, v in meta.items() if k != "keywords"}}
        for name, meta in ranked[:top_k]
    ]


# A positive grammar keeps new SQLGlot node types and unreviewed database functions closed.
_READ_NODES = frozenset(
    """
    select with cte subquery from table tablealias column identifier star alias distinct
    join where group having order ordered limit offset and or not eq neq gt gte lt lte
    is null boolean between in exists like ilike escape paren tuple literal add sub mul
    div mod neg count sum avg max min round abs coalesce nullif cast datatype datatypeparam
    case if window windowspec rownumber rank denserank lag lead filter
""".split()
)
_CAST_TYPES = {
    "INT",
    "BIGINT",
    "SMALLINT",
    "DECIMAL",
    "DOUBLE",
    "FLOAT",
    "DATE",
    "TIMESTAMP",
    "TEXT",
    "VARCHAR",
    "BOOLEAN",
}


def _normalize_tables(root: exp.Select) -> None:
    # Only references actually resolved to a visible CTE can omit physical-table validation.
    cte_references: set[int] = set()
    for scope in traverse_scope(root):
        for node, source in scope.selected_sources.values():
            if isinstance(node, exp.Table) and isinstance(source, Scope) and not node.db:
                cte_references.add(id(node))
    for table in root.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise ValueError("Expected a named financial table or a CTE.")
        if id(table) in cte_references:
            continue
        schema = table.db or "fin_data"
        if table.catalog or f"{schema}.{table.name}" not in SCHEMA_CATALOG:
            raise ValueError("Table access is limited to the fin_data schema catalog.")
        table.set("db", exp.to_identifier("fin_data"))


def validate_readonly_sql(sql: str) -> str:
    """Return canonical PostgreSQL for a single bounded, read-only SELECT, or raise ValueError."""
    if not isinstance(sql, str) or len(sql) > 16_384 or "\x00" in sql:
        raise ValueError("Expected a SQL string of at most 16384 characters.")
    try:
        statements = sqlglot.parse(sql, read="postgres")
        if len(statements) != 1 or not isinstance(statements[0], exp.Select):
            raise ValueError("Only one SELECT statement is permitted.")
        root = normalize_identifiers(statements[0], dialect="postgres")
        for node in root.walk():
            if node.key not in _READ_NODES:
                raise ValueError(f"SQL construct {node.key!r} is outside the read-only grammar.")
            if isinstance(node, exp.With) and node.args.get("recursive"):
                raise ValueError("Recursive queries are outside the read-only grammar.")
            if isinstance(node, exp.DataType) and node.this.value not in _CAST_TYPES:
                raise ValueError("Only standard scalar financial data types are permitted.")
            if isinstance(node, exp.Limit):
                count = node.expression
                if not isinstance(count, exp.Literal) or not count.is_int or count.is_string:
                    raise ValueError("LIMIT must be a nonnegative integer literal.")
                value = int(count.this)
                if value < 0:
                    raise ValueError("LIMIT must be nonnegative.")
                if value > ROW_LIMIT:
                    node.set("expression", exp.Literal.number(ROW_LIMIT))
        _normalize_tables(root)
        if root.args.get("limit") is None:
            root = root.limit(ROW_LIMIT)
        return root.sql(dialect="postgres", comments=False, unsupported_level=ErrorLevel.RAISE)
    except (SqlglotError, RecursionError) as exc:
        raise ValueError("Invalid or unsupported PostgreSQL SELECT.") from exc


_TEXT_FIELDS = {
    "stock_code",
    "company_name",
    "industry_sw1",
    "industry_group",
    "credit_rating",
    "split",
    "updated_at",
    "report_period",
    "scope",
    "currency",
    "unit",
    "source_key",
    "facility_type",
    "maturity_date",
    "risk_classification",
}


def _query_fixture(safe_sql: str) -> list[dict]:
    """Build a private fixture DB per request so threads and event loops share no connection."""
    from deploy.seed_data.sample_dataset import COMPANIES, CREDIT_FACILITIES, FINANCIAL_STATEMENTS

    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("ATTACH DATABASE ':memory:' AS fin_data")
        for table, records in (
            ("companies", COMPANIES),
            ("financial_statements", FINANCIAL_STATEMENTS),
            ("credit_facilities", CREDIT_FACILITIES),
        ):
            fields = SCHEMA_CATALOG[f"fin_data.{table}"]["columns"]
            declarations = [
                f"{field} {'TEXT' if field in _TEXT_FIELDS else 'NUMERIC'}" for field in fields
            ]
            conn.execute(f"CREATE TABLE fin_data.{table} ({', '.join(declarations)})")
            columns = ", ".join(fields)
            placeholders = ", ".join("?" for _ in fields)
            conn.executemany(
                f"INSERT INTO fin_data.{table} ({columns}) VALUES ({placeholders})",
                (tuple(row.get(field) for field in fields) for row in records),
            )
        conn.commit()
        conn.execute("PRAGMA query_only = ON")
        deadline = time.monotonic() + 5
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        fixture_sql = sqlglot.transpile(
            safe_sql,
            read="postgres",
            write="sqlite",
            unsupported_level=ErrorLevel.RAISE,
        )[0]
        return [
            {
                name: str(row[name]) if isinstance(row[name], float) else row[name]
                for name in row.keys()
            }
            for row in conn.execute(fixture_sql)
        ]


def _wire_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


@mcp.tool()
async def query_financial_sql(natural_intent: str, sql: str) -> dict:
    """Execute guarded financial SQL and provide schema hints for self-repair on error or no rows."""
    hints = link_schema(natural_intent)
    try:
        safe_sql = validate_readonly_sql(sql)
    except ValueError as exc:
        return {
            "success": False,
            "ok": False,
            "error_type": "security_guard",
            "error": str(exc),
            "schema_hint": hints,
        }

    offline = get_settings().data_backend == "offline"
    source = "sqlite:synthetic_fixture" if offline else "postgres:fin_data"
    try:
        if offline:
            rows = await asyncio.to_thread(_query_fixture, safe_sql)
        else:
            pool = await database.get_readonly_pool()
            async with pool.connection() as conn:
                cursor = await conn.execute(safe_sql)
                rows = [
                    {name: _wire_value(value) for name, value in row.items()}
                    for row in await cursor.fetchall()
                ]
    except (PostgresError, PoolTimeout, sqlite3.Error, SqlglotError, OSError, ValueError) as exc:
        if isinstance(exc, PostgresError):
            detail = exc.diag.message_primary or "Read-only database unavailable."
        elif isinstance(exc, (sqlite3.Error, SqlglotError)):
            detail = str(exc)
        else:
            detail = "Read-only database unavailable."
        return {
            "success": False,
            "ok": False,
            "error_type": "db_execution",
            "error": detail,
            "executed_sql": safe_sql,
            "source": source,
            "schema_hint": hints,
        }
    return {
        "success": True,
        "ok": True,
        "rows": rows,
        "executed_sql": safe_sql,
        "source": source,
        "unit_note": _UNIT_NOTE,
        "schema_hint": [] if rows else hints,
    }


if __name__ == "__main__":
    run_server(mcp)
