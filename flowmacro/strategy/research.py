"""Offline research helpers for config proposals (issue #8).

simulate() replays a StrategyConfig week by week with the same apply_config()
the live job uses and the same accounting as the ledger: weights decided on
Friday t earn the return of week t→t+1, minus 5 bps per unit of turnover.
Scores come from build_pit_scores(), i.e. point-in-time data (issue #7).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from loguru import logger

from flowmacro.broker.paper_portfolio import turnover_cost
from flowmacro.strategy.config import StrategyConfig, apply_config, regime_probs

PRICE_LOOKBACK_WEEKS = 32   # same window the live job reads for the filters
WEEKS_PER_YEAR = 52


def build_pit_scores(start: str = "2005-01-01", bt_start: str = "2010-01-01",
                     alfred_in_memory: bool = True) -> pd.DataFrame:
    """Weekly (W-FRI) growth/inflation scores from point-in-time indicators.

    alfred_in_memory: fetch ALFRED first releases directly (read-only) instead
    of relying on pit_* rows already being in Supabase.
    """
    from flowmacro.data import point_in_time as pit
    from flowmacro.data.store import read_series
    from flowmacro.regime.indicators import INDICATORS, normalize
    from flowmacro.regime.scorer import compute_scores

    overlay: dict[str, pd.Series] = {}
    if alfred_in_memory:
        from fredapi import Fred
        from flowmacro.config import settings
        fred = Fred(api_key=settings.fred_api_key)
        for sid in pit.VINTAGE_SERIES:
            v = fred.get_series_all_releases(sid)
            overlay[pit.pit_series_id(sid)] = pit.first_releases(v, sid)
            if sid == "CPIAUCSL":
                overlay[pit.pit_series_id("cpi_yoy")] = pit.first_release_yoy(v)

    def read(sid, start, end=None):
        return overlay[sid] if sid in overlay else read_series(sid, start=start)

    normalized = {}
    for ind in INDICATORS:
        raw = pit.read_point_in_time(ind.series_id, start, read=read)
        if not raw.empty:
            normalized[ind.name] = normalize(raw.resample("D").ffill(), ind, window_years=5)
    df = compute_scores(pd.DataFrame(normalized).loc[bt_start:])
    return df.resample("W-FRI").last().dropna(subset=["growth_score", "inflation_score"])


def weekly_prices(tickers: list[str], start: str = "2009-01-01") -> pd.DataFrame:
    import yfinance as yf
    px = yf.download(tickers, start=start, auto_adjust=True, progress=False)["Close"]
    return px.resample("W-FRI").last().dropna(how="all")


def simulate(cfg: StrategyConfig, scores: pd.DataFrame, prices_w: pd.DataFrame) -> pd.DataFrame:
    """Weekly net returns of cfg. Index = week end the return was earned in.

    Columns: net, gross, cost, regime (dominant regime held over that week).
    """
    dates = scores.index.intersection(prices_w.index)
    rets = prices_w.pct_change()
    held: dict[str, float] | None = None
    held_regime = None
    rows = []
    logger.disable("flowmacro.portfolio")
    warnings.simplefilter("ignore", FutureWarning)   # pct_change fill_method, as live
    try:
        for t0, t1 in zip(dates[:-1], dates[1:]):
            g, i = scores.at[t0, "growth_score"], scores.at[t0, "inflation_score"]
            probs = regime_probs(cfg, g, i)
            ph = prices_w.loc[t0 - pd.Timedelta(weeks=PRICE_LOOKBACK_WEEKS):t0]
            target = apply_config(cfg, probs, ph, held=held)
            cost = turnover_cost(held, target) if held else 0.0
            r1 = rets.loc[t1]
            gross = sum(w * float(r1.get(a, 0.0) or 0.0) for a, w in target.items()
                        if a != "Cash" and pd.notna(r1.get(a, np.nan)))
            rows.append((t1, (1 + gross) * (1 - cost) - 1, gross, cost, max(probs, key=probs.get)))
            held = target
    finally:
        logger.enable("flowmacro.portfolio")
    return pd.DataFrame(rows, columns=["date", "net", "gross", "cost", "regime"]).set_index("date")


def metrics(net: pd.Series) -> dict[str, float]:
    net = net.dropna()
    if len(net) < 2:
        return {"cagr_pct": np.nan, "sharpe": np.nan, "max_dd_pct": np.nan, "hit_rate_pct": np.nan, "weeks": len(net)}
    eq = (1 + net).cumprod()
    years = len(net) / WEEKS_PER_YEAR
    sd = net.std()
    return {
        "cagr_pct": float((eq.iloc[-1] ** (1 / years) - 1) * 100),
        "sharpe": float(net.mean() / sd * np.sqrt(WEEKS_PER_YEAR)) if sd > 0 else np.nan,
        "max_dd_pct": float((1 - eq / eq.cummax()).max() * 100),
        "hit_rate_pct": float((net > 0).mean() * 100),
        "weeks": int(len(net)),
    }
