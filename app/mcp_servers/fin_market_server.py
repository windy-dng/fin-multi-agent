"""Market quotes and disclosures with explicit observation dates and data sources."""

import asyncio
import json
import logging
import re
from functools import lru_cache

from redis.exceptions import RedisError

from app.core.config import get_settings
from app.infra.redis_client import get_redis_client
from app.mcp_servers.runtime import create_server, run_server
from deploy.seed_data.fetch_akshare import SNAPSHOT_PATH, fetch_announcements, fetch_quotes

mcp = create_server("fin-market-mcp")
logger = logging.getLogger(__name__)


@lru_cache
def _snapshots() -> dict:
    return json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))


def _live(code: str, kind: str) -> dict:
    if kind == "quote":
        return fetch_quotes({code})[code]
    return {
        "stock_code": code, "announcements": fetch_announcements(code), "source": "akshare:cninfo"
    }


async def _lookup(stock_code: str, kind: str) -> dict:
    code = stock_code.strip()
    if not re.fullmatch(r"[0-9]{6}", code) or code not in _snapshots():
        return {"ok": False, "stock_code": code, "error_type": "unknown_ticker"}
    settings = get_settings()
    offline = settings.market_offline_snapshot
    cache = get_redis_client()
    key = f"market:v1:{'frozen' if offline else 'live'}:{kind}:{code}"
    try:
        cached = await cache.get_json(key)
    except RedisError:
        cached = None
    if cached is not None:
        return {**cached, "cache_hit": True}

    ttl = settings.market_cache_ttl if kind == "quote" else settings.announcement_cache_ttl
    record = _snapshots()[code]
    if kind == "quote":
        data = {k: v for k, v in record.items() if k != "announcements"}
    else:
        data = {k: record[k] for k in ("stock_code", "as_of", "source", "announcements")}
        data["announcements"] = sorted(data["announcements"], key=lambda n: n["date"], reverse=True)
    mode = "offline_snapshot"
    if not offline:
        try:
            data = await asyncio.wait_for(
                asyncio.to_thread(_live, code, kind), timeout=settings.market_timeout_seconds
            )
            mode = "live"
        except Exception as exc:
            # Providers use a mix of requests, parse and schema errors across releases.
            logger.warning("Market provider failed for %s (%s)", code, type(exc).__name__)
            mode = "snapshot_fallback"
            ttl = min(ttl, 60)

    result = {**data, "ok": True, "data_mode": mode}
    try:
        await cache.set_json(key, result, ttl)
    except RedisError:
        logger.warning("Market cache write unavailable")
    return {**result, "cache_hit": False}


@mcp.tool()
async def get_market_snapshot(stock_code: str) -> dict:
    """Look up a six-digit A-share ticker. Price is CNY/share and market cap is CNY 100M."""
    return await _lookup(stock_code, "quote")


@mcp.tool()
async def get_recent_announcements(stock_code: str, limit: int = 5) -> dict:
    """Return dated disclosures in reverse chronological order, including risk notices."""
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    result = await _lookup(stock_code, "notices")
    if result["ok"]:
        return {**result, "announcements": result["announcements"][:limit]}
    return result


if __name__ == "__main__":
    run_server(mcp)
