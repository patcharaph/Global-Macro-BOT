"""The one backtest path (issues #8, #12).

simulate() replays a StrategyConfig with the same decide() the live weekly job
calls, on the same timing:

* DECISION on each Thursday's close — the weekly job runs Friday 08:00
  Bangkok, when Thursday's US close is the latest price it has. Scores are
  point-in-time (issue #7) as of that Thursday.
* EXECUTION at the close of the next trading day (normally Friday).
* The position is held until the next execution; cost is
  conventions.COST_PER_SIDE on turnover at each execution.
"""
from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from loguru import logger

from flowmacro.portfolio.conventions import BENCHMARK_6040, turnover, turnover_cost
from flowmacro.strategy.config import StrategyConfig, decide

WEEKS_PER_YEAR = 52
DECISION_FREQ = "W-THU"


def build_pit_scores(start: str = "2005-01-01", bt_start: str = "2010-01-01",
                     alfred_in_memory: bool = True) -> pd.DataFrame:
    """Weekly growth/inflation scores as known at each Thursday (point-in-time).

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
    return df.resample(DECISION_FREQ).last().dropna(subset=["growth_score", "inflation_score"])


def daily_prices(tickers: list[str], start: str = "2009-01-01") -> pd.DataFrame:
    import yfinance as yf
    px = yf.download(sorted(set(tickers)), start=start, auto_adjust=True, progress=False)["Close"]
    return px.dropna(how="all")


def _execution_dates(decisions: pd.DatetimeIndex, trading_days: pd.DatetimeIndex) -> pd.Series:
    """Map each decision date to the first trading day strictly after it."""
    pos = trading_days.searchsorted(decisions, side="right")
    ok = pos < len(trading_days)
    return pd.Series(trading_days[pos[ok]], index=decisions[ok])


def decisions(cfg: StrategyConfig, scores: pd.DataFrame, px: pd.DataFrame) -> list[tuple[pd.Timestamp, dict, str]]:
    """[(decision_date, target_weights, dominant_regime)] for every scored Thursday."""
    out = []
    held = None
    logger.disable("flowmacro.portfolio")
    warnings.simplefilter("ignore", FutureWarning)   # pct_change fill_method, as live
    try:
        for t, row in scores.iterrows():
            probs, w = decide(cfg, row["growth_score"], row["inflation_score"], px, t, held=held)
            out.append((t, w, max(probs, key=probs.get)))
            held = w
    finally:
        logger.enable("flowmacro.portfolio")
    return out


def simulate(cfg: StrategyConfig, scores: pd.DataFrame, px: pd.DataFrame) -> pd.DataFrame:
    """Net returns per holding period, indexed by the period's END execution date.

    Columns: net, gross, cost, turnover, regime (held), bench (60/40 SPY/AGG).
    """
    decs = decisions(cfg, scores, px)
    dates = pd.DatetimeIndex([d for d, _, _ in decs])
    # Execute only on US market days (BTC rows include weekends/holidays), and
    # value each asset at its latest close on or before that day — the same
    # rule paper trading's _price_on() uses. Without this, holiday weeks
    # silently earned 0%.
    market_days = px["SPY"].dropna().index if "SPY" in px.columns else px.dropna(how="all").index
    execs = _execution_dates(dates, market_days)
    px = px.ffill()
    rows = []
    prev_w = None
    for (d0, w0, reg0), (d1, _, _) in zip(decs[:-1], decs[1:]):
        if d0 not in execs.index or d1 not in execs.index:
            continue
        e0, e1 = execs[d0], execs[d1]
        r = px.loc[e1] / px.loc[e0] - 1
        gross = sum(v * float(r.get(a, np.nan)) for a, v in w0.items()
                    if a != "Cash" and pd.notna(r.get(a, np.nan)))
        to = turnover(prev_w, w0)
        cost = turnover_cost(prev_w, w0)
        bench = sum(v * float(r.get(a, 0.0)) for a, v in BENCHMARK_6040.items() if pd.notna(r.get(a, np.nan)))
        rows.append((e1, (1 + gross) * (1 - cost) - 1, gross, cost, to, reg0, bench))
        prev_w = w0
    return pd.DataFrame(rows, columns=["date", "net", "gross", "cost", "turnover", "regime", "bench"]).set_index("date")


def _sim_worker(args):
    cfg, scores, px = args
    return cfg.version, simulate(cfg, scores, px)


def run_many(configs: list[StrategyConfig], scores: pd.DataFrame, px: pd.DataFrame,
             workers: int = 8) -> dict[str, pd.DataFrame]:
    """simulate() for many configs in parallel → {version: result frame}."""
    with ProcessPoolExecutor(workers) as ex:
        return dict(ex.map(_sim_worker, [(c, scores, px) for c in configs], chunksize=4))


def metrics(net: pd.Series, periods_per_year: float = WEEKS_PER_YEAR) -> dict[str, float]:
    net = net.dropna()
    if len(net) < 2:
        return {"cagr_pct": np.nan, "sharpe": np.nan, "max_dd_pct": np.nan, "hit_rate_pct": np.nan, "weeks": len(net)}
    eq = (1 + net).cumprod()
    years = len(net) / periods_per_year
    sd = net.std()
    return {
        "cagr_pct": float((eq.iloc[-1] ** (1 / years) - 1) * 100),
        "sharpe": float(net.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else np.nan,
        "max_dd_pct": float((1 - eq / eq.cummax()).max() * 100),
        "hit_rate_pct": float((net > 0).mean() * 100),
        "weeks": int(len(net)),
    }
