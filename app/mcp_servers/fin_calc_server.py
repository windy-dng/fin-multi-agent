"""Deterministic financial arithmetic for the due-diligence toolchain."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Context, Decimal, DecimalException, localcontext
from operator import sub
from typing import Any

from app.mcp_servers.runtime import create_server, run_server

mcp = create_server("fin-calc")
PERCENT_QUANTUM = Decimal("0.01")


@dataclass(frozen=True)
class Metric:
    fields: tuple[str, ...]
    formula: str
    unit: str
    calculate: Callable[..., Decimal]
    quantum: Decimal = Decimal("0.0001")


def _ratio(numerator: Decimal, denominator: Decimal) -> Decimal:
    if denominator == 0:
        raise ValueError("Denominator must be nonzero.")
    return numerator / denominator


def _percent(numerator: Decimal, denominator: Decimal) -> Decimal:
    return _ratio(numerator * 100, denominator)


def _growth(current: Decimal, previous: Decimal) -> Decimal:
    return _percent(current - previous, abs(previous))


def _cagr(begin: Decimal, end: Decimal, years: Decimal) -> Decimal:
    if begin <= 0 or end < 0 or years <= 0:
        raise ValueError("CAGR requires begin > 0, end >= 0 and years > 0.")
    return ((end / begin) ** (1 / years) - 1) * 100


METRICS = {
    "fcf_scissors": Metric(
        ("operating_cash_flow", "capex"),
        "operating_cash_flow - capex",
        "CNY_100M（亿元，资本开支以现金流出正值输入）",
        sub,
    ),
    "cash_short_debt_ratio": Metric(
        ("cash_and_equiv", "short_term_debt"),
        "cash_and_equiv / short_term_debt",
        "倍，短债包含一年内到期的非流动负债",
        _ratio,
    ),
    "yoy_growth": Metric(
        ("current", "previous"),
        "(current - previous) / abs(previous) * 100",
        "%，同口径上年同期，负基数按绝对值计算",
        _growth,
        PERCENT_QUANTUM,
    ),
    "qoq_growth": Metric(
        ("current", "previous"),
        "(current - previous) / abs(previous) * 100",
        "%，同口径相邻单季，累计流量须先还原为单季",
        _growth,
        PERCENT_QUANTUM,
    ),
    "cagr": Metric(
        ("begin", "end", "years"),
        "((end / begin) ** (1 / years) - 1) * 100",
        "%/年，years 为两个观察点之间的年数",
        _cagr,
        PERCENT_QUANTUM,
    ),
    "debt_to_asset": Metric(
        ("total_liabilities", "total_assets"),
        "total_liabilities / total_assets * 100",
        "%，资产负债率",
        _percent,
        PERCENT_QUANTUM,
    ),
    "current_ratio": Metric(
        ("current_assets", "current_liabilities"),
        "current_assets / current_liabilities",
        "倍，流动比率",
        _ratio,
    ),
    "roe": Metric(
        ("net_profit", "average_equity"),
        "net_profit / average_equity * 100",
        "%，净利润和平均权益须匹配归属口径，报告期收益率",
        _percent,
        PERCENT_QUANTUM,
    ),
    "net_profit_margin": Metric(
        ("net_profit", "revenue"),
        "net_profit / revenue * 100",
        "%，当期净利润除以同口径营业收入",
        _percent,
        PERCENT_QUANTUM,
    ),
    "credit_utilization_rate": Metric(
        ("used_exposure", "approved_limit"),
        "used_exposure / approved_limit * 100",
        "%，授信额度使用率",
        _percent,
        PERCENT_QUANTUM,
    ),
}

_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?")


def _decimal(field: str, raw: object) -> Decimal:
    if isinstance(raw, bool) or not isinstance(raw, (str, int, Decimal)):
        raise ValueError(f"{field} requires a decimal string or integer.")
    text = str(raw).strip()
    if len(text) > 80 or not _NUMBER.fullmatch(text):
        raise ValueError(f"{field} is not a finite decimal number.")
    number = Decimal(text)
    if len(number.as_tuple().digits) > 32 or abs(number.as_tuple().exponent) > 32:
        raise ValueError(f"{field} exceeds the supported financial precision.")
    return number


@mcp.tool()
def calc_financial_ratio(metric: str, inputs: dict[str, Any]) -> dict:
    """Calculate a metric. Send fractional inputs as decimal strings in matching periods/units.

    fcf_scissors(operating_cash_flow,capex), cash_short_debt_ratio(cash_and_equiv,short_term_debt),
    yoy_growth/qoq_growth(current,previous), cagr(begin,end,years),
    debt_to_asset(total_liabilities,total_assets), current_ratio(current_assets,current_liabilities),
    roe(net_profit,average_equity), net_profit_margin(net_profit,revenue),
    credit_utilization_rate(used_exposure,approved_limit). Percentages are rounded half up to
    0.01 percentage point. Multiples and monetary results are rounded half up to 0.0001.
    """
    spec = METRICS.get(metric)
    if spec is None:
        raise ValueError(f"Unknown metric. Supported metrics: {', '.join(METRICS)}.")
    if not isinstance(inputs, dict) or set(inputs) != set(spec.fields):
        raise ValueError(f"{metric} requires exactly these inputs: {', '.join(spec.fields)}.")
    try:
        # Isolate callers' traps and retain exact subtraction across the full input range.
        with localcontext(Context(prec=128, rounding=ROUND_HALF_UP)):
            values = {name: _decimal(name, inputs[name]) for name in spec.fields}
            result = spec.calculate(*values.values())
            result = result.quantize(spec.quantum)
            if result == 0:
                result = result.copy_abs()
    except DecimalException as exc:
        raise ValueError(f"{metric} exceeds the supported financial precision.") from exc
    return {
        "success": True,
        "metric": metric,
        "value": format(result, "f"),
        "formula": spec.formula,
        "unit_note": spec.unit,
        "inputs": {name: format(value, "f") for name, value in values.items()},
        "source": "fin-calc:decimal",
    }


@mcp.tool()
def batch_calc_ratios(items: list[dict[str, Any]]) -> list[dict]:
    """Evaluate an ordered batch of {metric, inputs} requests atomically."""
    results = []
    for index, item in enumerate(items):
        if not isinstance(item, dict) or not {"metric", "inputs"} <= item.keys():
            raise ValueError(f"Item {index} requires metric and inputs.")
        if item.keys() - {"metric", "inputs"} or not isinstance(item["metric"], str):
            raise ValueError(f"Item {index} has invalid fields.")
        try:
            results.append(calc_financial_ratio(**item))
        except ValueError as exc:
            raise ValueError(f"Item {index}: {exc}") from exc
    return results


if __name__ == "__main__":
    run_server(mcp)
