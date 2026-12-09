"""Refresh quote and disclosure fixtures to a separate, atomically replaced JSON file."""

import argparse
import json
import tempfile
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

SNAPSHOT_PATH = Path(__file__).with_name("market_snapshots.json")
_CST = timezone(timedelta(hours=8))


def _number(value: Any) -> Decimal | None:
    try:
        parsed = Decimal(str(value))
    except InvalidOperation:
        return None
    return parsed if parsed.is_finite() else None


def fetch_quotes(codes: set[str]) -> dict[str, dict]:
    """Fetch one Eastmoney board for all requested codes. Cap is in CNY 100M."""
    import akshare as ak

    board = ak.stock_zh_a_spot_em()
    observed = datetime.now(_CST).isoformat(timespec="seconds")
    quotes = {}
    for row in board[board["代码"].isin(codes)].to_dict("records"):
        price, cap = _number(row["最新价"]), _number(row["总市值"])
        if price is None or price <= 0 or cap is None or cap <= 0:
            continue
        pe, pb = _number(row["市盈率-动态"]), _number(row["市净率"])
        code = str(row["代码"])
        quotes[code] = {
            "stock_code": code, "company_name": row["名称"], "as_of": observed,
            "price": str(price), "pe": str(pe) if pe is not None else None,
            "pb": str(pb) if pb is not None else None,
            "market_cap_cny_100m": format(cap / Decimal("100000000"), "f"),
            "currency": "CNY", "source": "akshare:eastmoney",
        }
    return quotes


def fetch_announcements(code: str, *, end: date | None = None) -> list[dict]:
    """Load the latest 90 days of CNInfo disclosures for one issuer."""
    import akshare as ak

    end = end or datetime.now(_CST).date()
    frame = ak.stock_zh_a_disclosure_report_cninfo(
        symbol=code, start_date=(end - timedelta(days=90)).strftime("%Y%m%d"),
        end_date=end.strftime("%Y%m%d"),
    )
    notices = []
    for row in frame.sort_values("公告时间", ascending=False).to_dict("records"):
        if str(row["代码"]) != code:
            continue
        title = str(row["公告标题"])
        notices.append({
            "date": str(row["公告时间"])[:10], "title": title,
            "type": "风险提示" if "风险" in title else "公告",
            "source": "akshare:cninfo", "url": str(row["公告链接"]),
        })
    return notices


def refresh(output: Path) -> int:
    codes = set(json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8")))
    quotes = fetch_quotes(codes)
    if missing := codes - quotes.keys():
        raise ValueError(f"missing usable quotes for {sorted(missing)}")
    for code in sorted(codes):
        quotes[code]["announcements"] = fetch_announcements(code)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=output.parent, encoding="utf-8", delete=False
    ) as tmp:
        staged = Path(tmp.name)
    try:
        staged.write_text(
            json.dumps(quotes, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    return len(quotes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("market_snapshots.live.json"))
    target = parser.parse_args().output
    print(f"Wrote {refresh(target)} issuers to {target}")
