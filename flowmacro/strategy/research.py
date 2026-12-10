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

import functools
import warnings
from typing import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from loguru import logger

from flowmacro.portfolio.conventions import BENCHMARK_6040, turnover, turnover_cost
from flowmacro.strategy.config import StrategyConfig, decide

WEEKS_PER_YEAR = 52
DECISION_FREQ = "W-THU"


@functools.lru_cache(maxsize=4)
def _cot_cached(start: str, ids: tuple[str, ...]) -> dict[str, pd.Series]:
    from flowmacro.data.sources.cot import fetch_cot_all
    return fetch_cot_all(start, series_ids=list(ids))


def pit_reader(in_memory: bool = True, vintage: str = "first") -> Callable[[str], pd.Series]:
    """series_id → publication-dated series, for the scorer.

    in_memory: fetch ALFRED first releases and CFTC net/OI directly
    (read-only) instead of relying on pit_* / *_netoi rows already being in
    Supabase. vintage="latest" reads today's REVISED values of the revised
    FRED series at their observation dates instead — the ex-post "truth" the
    calibration script compares the real-time probabilities with.
    """
    from flowmacro.data import point_in_time as pit
    from flowmacro.data.store import read_series
    from flowmacro.regime.scoring import SCORE_DATA_START

    overlay: dict[str, pd.Series] = {}
    if in_memory:
        from fredapi import Fred
        from flowmacro.config import settings
        from flowmacro.regime.indicators import INDICATORS
        if vintage == "first":
            fred = Fred(api_key=settings.fred_api_key)
            for sid in pit.VINTAGE_SERIES:
                v = fred.get_series_all_releases(sid)
                overlay[pit.pit_series_id(sid)] = pit.first_releases(v, sid)
                if sid == "CPIAUCSL":
                    overlay[pit.pit_series_id("cpi_yoy")] = pit.first_release_yoy(v)
        cot_ids = tuple(i.series_id for i in INDICATORS if i.source == "cot")
        overlay.update(_cot_cached(SCORE_DATA_START, cot_ids))

    def read(sid, start, end=None):
        return overlay[sid] if sid in overlay else read_series(sid, start=start)

    def reader(series_id: str) -> pd.Series:
        if vintage == "latest" and series_id in pit.VINTAGE_SERIES + ("cpi_yoy",):
            # revised values at their OBSERVATION dates: the state of the
            # economy as we now know it, not as it was known in real time
            return read_series(series_id, start=SCORE_DATA_START)
        return pit.read_point_in_time(series_id, SCORE_DATA_START, read=read)
    return reader


def build_pit_scores(start: str = "2010-01-01", alfred_in_memory: bool = True,
                     vintage: str = "first") -> pd.DataFrame:
    """Weekly growth/inflation scores as known at each Thursday (point-in-time),
    from flowmacro.regime.scoring — the same function the weekly job uses."""
    from flowmacro.regime.scoring import read_raws, weekly_scores
    return weekly_scores(read_raws(pit_reader(alfred_in_memory, vintage)), start=start)


def daily_prices(tickers: list[str], start: str = "2009-01-01") -> pd.DataFrame:
    import yfinance as yf
    px = yf.download(sorted(set(tickers)), start=start, auto_adjust=True, progress=False)["Close"]
    return px.dropna(how="all")


def _execution_dates(decisions: pd.DatetimeIndex, trading_days: pd.DatetimeIndex) -> pd.Series:
    """Map each decision date to the first trading day strictly after it."""
    pos = trading_days.searchsorted(decisions, side="right")
    ok = pos < len(trading_days)
    return pd.Series(trading_days[pos[ok]], index=decisions[ok])


def _history(scores: pd.DataFrame, t, cfg: StrategyConfig) -> pd.DataFrame | None:
    """Weekly scores strictly before t, for probability smoothing."""
    if not cfg.prob_smoothing:
        return None
    return scores.loc[: t - pd.Timedelta(days=1), ["growth_score", "inflation_score"]]


def decisions(cfg: StrategyConfig, scores: pd.DataFrame, px: pd.DataFrame) -> list[tuple[pd.Timestamp, dict, str]]:
    """[(decision_date, target_weights, dominant_regime)] for every scored Thursday."""
    out = []
    held = None
    logger.disable("flowmacro.portfolio")
    warnings.simplefilter("ignore", FutureWarning)   # pct_change fill_method, as live
    try:
        for t, row in scores.iterrows():
            probs, w = decide(cfg, row["growth_score"], row["inflation_score"], px, t, held=held,
                              score_history=_history(scores, t, cfg))
            out.append((t, w, max(probs, key=probs.get)))
            held = w
    finally:
        logger.enable("flowmacro.portfolio")
    return out


def simulate(cfg: StrategyConfig, scores: pd.DataFrame, px: pd.DataFrame, adjust_probs=None) -> pd.DataFrame:
    """Net returns per holding period, indexed by the period's END execution date.

    Columns: net, gross, cost, turnover, regime (held), bench (60/40 SPY/AGG),
    exposure (invested share held).

    Decisions are made in time order so a config with dd_steps sees only its
    own equity up to the last COMPLETED period: decision t's trade executes
    after t, so the period ending at that execution is not known yet.
    """
    # Execute only on US market days (BTC rows include weekends/holidays), and
    # value each asset at its latest close on or before that day — the same
    # rule paper trading's _price_on() uses. Without this, holiday weeks
    # silently earned 0%.
    market_days = px["SPY"].dropna().index if "SPY" in px.columns else px.dropna(how="all").index
    execs = _execution_dates(pd.DatetimeIndex(scores.index), market_days)
    pxf = px.ffill()
    rows = []
    prev_w = None          # weights held going into the last decision
    last = None            # (decision date, weights, regime) of the previous decision
    equity, peak = 1.0, 1.0
    logger.disable("flowmacro.portfolio")
    warnings.simplefilter("ignore", FutureWarning)
    try:
        for t, row in scores.iterrows():
            dd = 1 - equity / peak if cfg.dd_steps else None
            probs, w = decide(cfg, row["growth_score"], row["inflation_score"], px, t,
                              held=last[1] if last else None, drawdown=dd,
                              score_history=_history(scores, t, cfg), adjust_probs=adjust_probs)
            cur = (t, w, max(probs, key=probs.get))
            if last is not None and last[0] in execs.index and t in execs.index:
                d0, w0, reg0 = last
                e0, e1 = execs[d0], execs[t]
                r = pxf.loc[e1] / pxf.loc[e0] - 1
                gross = sum(v * float(r.get(a, np.nan)) for a, v in w0.items()
                            if a != "Cash" and pd.notna(r.get(a, np.nan)))
                to = turnover(prev_w, w0)
                cost = turnover_cost(prev_w, w0)
                net = (1 + gross) * (1 - cost) - 1
                bench = sum(v * float(r.get(a, 0.0)) for a, v in BENCHMARK_6040.items() if pd.notna(r.get(a, np.nan)))
                exposure = sum(v for a, v in w0.items() if a != "Cash")
                rows.append((e1, net, gross, cost, to, reg0, bench, exposure))
                prev_w = w0
                equity *= 1 + net
                peak = max(peak, equity)
            last = cur
    finally:
        logger.enable("flowmacro.portfolio")
    return pd.DataFrame(rows, columns=["date", "net", "gross", "cost", "turnover", "regime", "bench", "exposure"]).set_index("date")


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
