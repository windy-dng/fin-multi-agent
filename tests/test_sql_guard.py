from types import SimpleNamespace

import pytest
import sqlglot

from app.mcp_servers import fin_sql_server as server


def test_select_is_qualified_and_bounded():
    query = server.validate_readonly_sql("SELECT stock_code FROM companies")
    assert "fin_data.companies" in query
    assert sqlglot.parse_one(query).args["limit"].expression.this == "200"


def test_join_and_read_only_cte_are_allowed():
    query = server.validate_readonly_sql("""
        WITH f AS (
            SELECT stock_code, MAX(report_year) AS latest FROM financial_statements GROUP BY stock_code
        )
        SELECT c.company_name, f.latest FROM fin_data.companies AS c
        JOIN f ON f.stock_code = c.stock_code ORDER BY f.latest DESC LIMIT 12
    """)
    assert "fin_data.financial_statements" in query and "fin_data.f " not in query
    assert query.endswith("LIMIT 12")


@pytest.mark.parametrize("n,expected", [(0, 0), (4, 4), (200, 200), (201, 200), (9000, 200)])
def test_limit(n, expected):
    assert server.validate_readonly_sql(f"SELECT 42 LIMIT {n}").endswith(f"LIMIT {expected}")


def test_limits_are_capped_in_nested_queries():
    assert (
        server.validate_readonly_sql(
            "SELECT * FROM (SELECT stock_code FROM companies LIMIT 999) t"
        ).count("LIMIT 200")
        == 2
    )


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "SELECT * FROM fin_data.companies; DROP TABLE fin_data.companies",
        "DELETE FROM fin_data.companies",
        "UPDATE fin_data.companies SET company_name = 'x'",
        "INSERT INTO fin_data.companies (company_name) VALUES ('x')",
        "CREATE TABLE t (a INT)",
        "DROP TABLE fin_data.financial_statements",
        "ALTER TABLE fin_data.companies ADD x INT",
        "TRUNCATE fin_data.companies",
        "WITH t AS (DELETE FROM fin_data.companies RETURNING *) SELECT * FROM t",
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM app_meta.audit_logs",
        "SELECT * FROM fin_data.unlisted",
        "SELECT * FROM other.fin_data.companies",
        "SELECT * FROM fin_data.companies FOR UPDATE",
        "SELECT * INTO other FROM companies",
        "SELECT unreviewed_function(1)",
        "SELECT stock_code FROM companies LIMIT (SELECT 500)",
        "SELECT * FROM (SELECT * FROM app_meta.audit_logs) t",
        "WITH c AS (SELECT 1) SELECT * FROM app_meta.c",
    ],
)
def test_guard_rejects_unapproved_statements(sql):
    with pytest.raises(ValueError):
        server.validate_readonly_sql(sql)


def test_semicolon_in_a_string_is_data():
    assert "a;b" in server.validate_readonly_sql("SELECT 'a;b' AS example")


@pytest.mark.parametrize(
    "intent,table",
    [
        ("五级风险分类与存量授信敞口", "credit_facilities"),
        ("合并报表经营现金流与资本开支剪刀差", "financial_statements"),
        ("企业行业分类与信用评级", "companies"),
    ],
)
def test_schema_linking_recall(intent, table):
    (hint,) = server.link_schema(intent, top_k=1)
    assert hint["table"] == f"fin_data.{table}"
    assert hint["join_keys"] and "stock_code" in hint["columns"]


@pytest.mark.asyncio
async def test_offline_query_join_and_repair(monkeypatch):
    monkeypatch.setattr(server, "get_settings", lambda: SimpleNamespace(data_backend="offline"))
    result = await server.query_financial_sql(
        "各数据集企业授信笔数",
        """
        SELECT split, COUNT(a.facility_id) AS n FROM companies c
        JOIN credit_facilities a ON c.stock_code = a.stock_code GROUP BY split ORDER BY split
    """,
    )
    assert result["success"] and result["source"] == "sqlite:synthetic_fixture"
    assert result["rows"] == [
        {"split": "blind_test_pool", "n": 10},
        {"split": "train_pool", "n": 20},
    ]
    invalid = await server.query_financial_sql("授信额度", "SELECT missing FROM credit_facilities")
    assert invalid["error_type"] == "db_execution" and invalid["schema_hint"]
    denied = await server.query_financial_sql("授信敞口", "SELECT * FROM app_meta.audit_logs")
    assert denied["error_type"] == "security_guard" and denied["schema_hint"]
    empty = await server.query_financial_sql("公司", "SELECT * FROM companies WHERE 1=0")
    assert empty["success"] and empty["rows"] == [] and empty["schema_hint"]
