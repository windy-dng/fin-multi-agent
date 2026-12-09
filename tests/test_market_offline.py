"""Offline market snapshot, cache hit/miss, fallback and ticker validation tests."""

from __future__ import annotations

import pytest

from app.core.config import get_settings
from app.infra.redis_client import get_redis_client
from app.mcp_servers import fin_market_server as market


@pytest.fixture(autouse=True)
async def _reset_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REDIS_BACKEND", "memory")
    monkeypatch.setenv("MARKET_OFFLINE_SNAPSHOT", "true")
    get_settings.cache_clear()
    get_redis_client.cache_clear()
    yield
    await get_redis_client().close()
    get_settings.cache_clear()
    get_redis_client.cache_clear()


async def test_offline_market_snapshot_and_cache_hit() -> None:
    first = await market.get_market_snapshot("300750")
    assert first["ok"] is True
    assert first["stock_code"] == "300750"
    assert first["data_mode"] == "offline_snapshot"
    assert first["cache_hit"] is False
    assert "announcements" not in first

    second = await market.get_market_snapshot("300750")
    assert second["ok"] is True
    assert second["cache_hit"] is True
    assert second["stock_code"] == "300750"


async def test_recent_announcements_reverse_sorted_and_limited() -> None:
    res = await market.get_recent_announcements("300014", limit=2)
    assert res["ok"] is True
    assert len(res["announcements"]) <= 2
    dates = [item["date"] for item in res["announcements"]]
    assert dates == sorted(dates, reverse=True)


async def test_unknown_ticker_rejected_cleanly() -> None:
    bad_format = await market.get_market_snapshot("AAPL")
    assert bad_format["ok"] is False
    assert bad_format["error_type"] == "unknown_ticker"

    unknown_code = await market.get_market_snapshot("999999")
    assert unknown_code["ok"] is False
    assert unknown_code["error_type"] == "unknown_ticker"


async def test_invalid_announcement_limit_raises() -> None:
    with pytest.raises(ValueError, match="limit must be between 1 and 100"):
        await market.get_recent_announcements("300750", limit=0)


async def test_live_provider_failure_falls_back_to_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MARKET_OFFLINE_SNAPSHOT", "false")
    get_settings.cache_clear()
    get_redis_client.cache_clear()

    def _boom(code: str, kind: str) -> dict:
        raise TimeoutError("simulated upstream outage")

    monkeypatch.setattr(market, "_live", _boom)
    res = await market.get_market_snapshot("600519")
    assert res["ok"] is True
    assert res["data_mode"] == "snapshot_fallback"
    assert res["cache_hit"] is False
