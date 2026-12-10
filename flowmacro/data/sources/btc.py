"""BTC-USD daily close: yfinance first, Binance as a fallback (issue #33).

Binance answers GitHub Actions runners with HTTP 451 (region block), so from
2026-09-24 the daily job stored no BTC price at all. yfinance BTC-USD works
from Actions and matches the stored Binance BTC/USDT closes to ~0.1% (both are
UTC-day candles), so the series continues without a jump.
"""
from datetime import date, timedelta

import pandas as pd
from loguru import logger

SERIES_ID = "BTC-USD"

# Re-fetch at least this many days so a partial candle for "today" gets
# overwritten by the full close on a later run.
MIN_LOOKBACK_DAYS = 7
# A gap after an outage is filled automatically, but never further back
# than this (a fresh database is seeded by scripts/seed_phase2.py instead).
MAX_GAP_FILL_DAYS = 400


def fetch_btc_price(start: str, end: str | None = None) -> pd.Series:
    """Date-indexed BTC-USD closes named 'BTC-USD'. Raises if every source fails."""
    errors: list[str] = []
    try:
        from flowmacro.data.sources.prices import fetch_price
        s = fetch_price(SERIES_ID, start, end).dropna()
        if not s.empty:
            s.name = SERIES_ID
            return s
        errors.append("yfinance: empty")
    except Exception as exc:
        errors.append(f"yfinance: {exc}")
    logger.warning(f"BTC yfinance failed ({errors[-1]}); trying Binance")
    try:
        from flowmacro.data.sources.binance import fetch_btc_price as binance_btc
        return binance_btc(start, end)
    except Exception as exc:
        errors.append(f"binance: {exc}")
    raise RuntimeError("BTC fetch failed from every source — " + "; ".join(errors))


def fetch_start(last_stored: date | None, today: date | None = None) -> str:
    """Start date for the daily fetch: the usual short window, widened to cover
    any gap since the last stored row (capped at MAX_GAP_FILL_DAYS)."""
    today = today or date.today()
    start = today - timedelta(days=MIN_LOOKBACK_DAYS)
    if last_stored is not None:
        start = min(start, last_stored - timedelta(days=1))
    return str(max(start, today - timedelta(days=MAX_GAP_FILL_DAYS)))
