import sys
from datetime import date, timedelta
import pandas as pd
from loguru import logger
from flowmacro.data.sources.prices import fetch_prices
from flowmacro.data.store import read_series, upsert_series
from flowmacro.export import snapshot

_PRICE_TICKERS = [
    "SPY", "QQQ", "IWM", "EFA", "EEM", "FXI", "EWJ",
    "TLT", "IEF", "SHY", "HYG", "AGG",   # AGG: 60/40 benchmark (issue #12)
    "GLD", "USO", "DBC", "SLV",
    "UUP", "FXE", "FXY",
    "HG=F", "GC=F",
    "THB=X",
]

# Fetch 7 days to cover weekends/holidays — full history is already in Supabase
_START_SEED  = "2005-01-01"   # used only by scripts/seed.py
_START_DAILY = str(date.today() - timedelta(days=7))

# Derived trend indicators need far more history than the 7-day fetch window:
# spy_200ma needs 200 trading days, dxy_trend 20. Read ~400 calendar days of
# stored prices (≈ 275 trading days) so the latest value is always computable.
_DERIVED_LOOKBACK_DAYS = 400
_DERIVED_WRITE_ROWS = 10   # only rewrite the tail; older values are unchanged


def compute_trend_indicators(spy: pd.Series, uup: pd.Series) -> dict[str, pd.Series]:
    """Return {series_id: Series} for spy_200ma and dxy_trend (percent vs MA).

    Series too short for their moving average are omitted rather than
    written as partial/NaN values.
    """
    out: dict[str, pd.Series] = {}
    spy = spy.dropna().sort_index()
    uup = uup.dropna().sort_index()
    if len(spy) >= 200:
        out["spy_200ma"] = ((spy / spy.rolling(200).mean()) - 1).mul(100).dropna()
    if len(uup) >= 20:
        out["dxy_trend"] = ((uup / uup.rolling(20).mean()) - 1).mul(100).dropna()
    return out


def _history_with_fresh(series_id: str, fresh: pd.Series) -> pd.Series:
    """Stored history for series_id with freshly fetched rows overriding it."""
    start = str(date.today() - timedelta(days=_DERIVED_LOOKBACK_DAYS))
    hist = read_series(series_id, start=start)
    combined = pd.concat([hist, fresh.dropna()])
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined.sort_index()


def run() -> None:
    logger.info("Daily job: start")
    from datetime import datetime, timezone
    from flowmacro.scheduler import run_timing
    started = datetime.now(timezone.utc)

    # ── 1. Fetch prices ──────────────────────────────────────────────────────────
    prices = pd.DataFrame()
    stale: dict[str, int] = {}
    failed_tickers: list[str] = []

    try:
        prices, stale = fetch_prices(_PRICE_TICKERS, start=_START_DAILY)
        failed_tickers = [t for t, d in stale.items() if d == -1]
        if failed_tickers:
            logger.warning(f"yfinance failed for: {failed_tickers}")
        logger.info(f"Prices fetched: {prices.shape[1]} tickers, {prices.shape[0]} rows")
    except Exception as exc:
        logger.warning(f"fetch_prices failed ({exc}) — skipping price update, using cached Supabase data")
        try:
            from flowmacro.alerts.gmail import send_alert
            send_alert("yfinance Total Failure", f"fetch_prices raised: {exc}")
        except Exception:
            pass

    # ── 2. Alert on partial yfinance failure ─────────────────────────────────────
    if failed_tickers:
        try:
            from flowmacro.alerts.gmail import send_alert
            send_alert(
                "yfinance Fetch Failed (partial)",
                f"Failed tickers: {', '.join(failed_tickers)}\n"
                f"Continuing with remaining {len(_PRICE_TICKERS) - len(failed_tickers)} tickers.",
            )
        except Exception:
            pass

    # ── 3. Store prices + derived indicators ─────────────────────────────────────
    if not prices.empty:
        try:
            for ticker in _PRICE_TICKERS:
                if ticker in prices.columns and not prices[ticker].dropna().empty:
                    upsert_series(ticker, prices[ticker].dropna())

            hg = prices["HG=F"].dropna()
            gc = prices["GC=F"].dropna()
            if not hg.empty and not gc.empty:
                upsert_series("copper_gold", (hg / gc).dropna())

            spy = _history_with_fresh("SPY", prices.get("SPY", pd.Series(dtype=float)))
            uup = _history_with_fresh("UUP", prices.get("UUP", pd.Series(dtype=float)))
            derived = compute_trend_indicators(spy, uup)
            for sid in ("spy_200ma", "dxy_trend"):
                if sid in derived:
                    upsert_series(sid, derived[sid].tail(_DERIVED_WRITE_ROWS))
                else:
                    logger.warning(f"{sid}: not enough stored price history to compute")

        except Exception as exc:
            logger.error(f"Daily job failed (Supabase write): {exc}")
            try:
                from flowmacro.alerts.gmail import send_alert
                send_alert("Daily Job FAILED", f"Supabase write error: {exc}")
            except Exception:
                pass
            sys.exit(1)

    # ── 4. Staleness alert (> 3 days for market-priced tickers) ──────────────────
    stale_warn = {k: v for k, v in stale.items() if v > 3 and k in _PRICE_TICKERS[:18]}  # equities, bonds, commodities, UUP
    if stale_warn:
        try:
            from flowmacro.alerts.gmail import send_alert
            lines = "\n".join(f"  {k}: {v} days" for k, v in stale_warn.items())
            send_alert("Data Staleness Warning", f"Stale series (>3 days):\n{lines}")
        except Exception:
            pass

    # ── 5. BTC price: yfinance, Binance fallback (issue #33) ─────────────────────
    try:
        from flowmacro.data.sources import btc as btc_src
        hist = read_series(btc_src.SERIES_ID,
                           start=str(date.today() - timedelta(days=btc_src.MAX_GAP_FILL_DAYS)))
        last = hist.index.max().date() if len(hist) else None
        btc = btc_src.fetch_btc_price(start=btc_src.fetch_start(last))
        upsert_series(btc_src.SERIES_ID, btc.dropna())
        logger.info(f"BTC-USD: {len(btc)} rows upserted (last stored before run: {last})")
    except Exception as exc:
        # Was a silent warning for 2.5 months while Binance blocked Actions
        logger.warning(f"BTC fetch skipped: {exc}")
        try:
            from flowmacro.alerts.gmail import send_alert
            send_alert("BTC Price Fetch Failed", f"BTC-USD not updated: {exc}")
        except Exception:
            pass

    # ── 6. Public freshness snapshot (committed by the workflow, issue #6) ───────
    try:
        logger.info(f"Wrote {snapshot.write_from_store('daily', run=run_timing.run_info(started, datetime.now(timezone.utc)))}")
    except Exception as exc:
        logger.warning(f"Public snapshot skipped: {exc}")

    logger.info("Daily job: done")


if __name__ == "__main__":
    run()
