from decimal import Decimal

import pytest

from app.mcp_servers.fin_calc_server import batch_calc_ratios, calc_financial_ratio


@pytest.mark.parametrize(
    "metric,inputs,value",
    [
        ("fcf_scissors", {"operating_cash_flow": "0.3", "capex": "0.2"}, "0.1000"),
        ("fcf_scissors", {"operating_cash_flow": "0", "capex": "1.23455"}, "-1.2346"),
        (
            "fcf_scissors",
            {"operating_cash_flow": "9007199254740993.0001", "capex": "1"},
            "9007199254740992.0001",
        ),
        ("cash_short_debt_ratio", {"cash_and_equiv": "1", "short_term_debt": "6"}, "0.1667"),
        ("yoy_growth", {"current": "-40", "previous": "-80"}, "50.00"),
        ("yoy_growth", {"current": "-90", "previous": "-80"}, "-12.50"),
        ("qoq_growth", {"current": "90", "previous": "100"}, "-10.00"),
        ("cagr", {"begin": 100, "end": 121, "years": 2}, "10.00"),
        ("cagr", {"begin": "100", "end": "0", "years": "3"}, "-100.00"),
        ("debt_to_asset", {"total_liabilities": "1", "total_assets": "32"}, "3.13"),
        ("current_ratio", {"current_assets": "85.2", "current_liabilities": "50"}, "1.7040"),
        ("roe", {"net_profit": "11", "average_equity": "88"}, "12.50"),
        ("net_profit_margin", {"net_profit": "-2", "revenue": "16"}, "-12.50"),
        (
            "credit_utilization_rate",
            {"used_exposure": Decimal("18"), "approved_limit": 30},
            "60.00",
        ),
    ],
)
def test_evidenced_decimal_metrics(metric, inputs, value):
    result = calc_financial_ratio(metric, inputs)
    assert result["value"] == value
    assert result["formula"] and result["unit_note"] and result["inputs"].keys() == inputs.keys()


@pytest.mark.parametrize(
    "bad", [None, False, float("nan"), 0.1, "NaN", "Infinity", "1,000", "", "1e99999"]
)
def test_malformed_inputs(bad):
    with pytest.raises(ValueError):
        calc_financial_ratio("debt_to_asset", {"total_liabilities": bad, "total_assets": "3"})


@pytest.mark.parametrize(
    "metric,inputs",
    [
        ("yoy_growth", {"current": "1", "previous": "-0.00"}),
        ("cash_short_debt_ratio", {"cash_and_equiv": 0, "short_term_debt": 0}),
        ("cagr", {"begin": -1, "end": 2, "years": 3}),
        ("cagr", {"begin": 1, "end": -2, "years": 3}),
        ("cagr", {"begin": 1, "end": 2, "years": 0}),
        ("fcf_scissors", {"capex": "1"}),
    ],
)
def test_rejects_undefined_calculations(metric, inputs):
    with pytest.raises(ValueError):
        calc_financial_ratio(metric, inputs)


def test_batch_retains_order_and_indexes_input_errors():
    items = [
        {"metric": "fcf_scissors", "inputs": {"operating_cash_flow": "1.24", "capex": "2.38"}},
        {"metric": "qoq_growth", "inputs": {"current": 40, "previous": 20}},
    ]
    assert [r["value"] for r in batch_calc_ratios(items)] == ["-1.1400", "100.00"]
    with pytest.raises(ValueError, match="Item 1"):
        batch_calc_ratios([items[0], {"metric": "unknown", "inputs": {}}])
