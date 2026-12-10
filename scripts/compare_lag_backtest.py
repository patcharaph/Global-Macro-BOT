"""
Issue #7 — how much does look-ahead flatter the backtest?

Runs the backtest_v3 pipeline twice on identical prices:
  OBS : indicators forward-filled from OBSERVATION date (the old behaviour)
  PIT : indicators usable only from PUBLICATION date — ALFRED first releases
        for IPMAN/UNRATE/CPI/GDP (fetched in memory, nothing written), fixed
        lags for daily FRED (+1d), claims (+5d) and COT (+3d)

Read-only: reads Supabase + FRED/ALFRED + yfinance, writes only
scripts/compare_lag_backtest.csv.

Usage: python scripts/compare_lag_backtest.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import yfinance as yf
from fredapi import Fred
from loguru import logger

import scripts.backtest_v3 as bt
from flowmacro.config import settings
from flowmacro.data import point_in_time as pit
from flowmacro.data.store import read_series
from flowmacro.regime.indicators import INDICATORS, normalize
from flowmacro.regime.scorer import compute_scores

_OUT = Path(__file__).parent / "compare_lag_backtest.csv"


def _alfred_overlay() -> dict[str, pd.Series]:
    fred = Fred(api_key=settings.fred_api_key)
    out: dict[str, pd.Series] = {}
    for sid in pit.VINTAGE_SERIES:
        v = fred.get_series_all_releases(sid)
        out[pit.pit_series_id(sid)] = pit.first_releases(v, sid)
        if sid == "CPIAUCSL":
            out[pit.pit_series_id("cpi_yoy")] = pit.first_release_yoy(v)
        logger.info(f"ALFRED {sid}: {len(out[pit.pit_series_id(sid)])} first releases")
    return out


def _scores(loader) -> pd.DataFrame:
    normalized = {}
    for ind in INDICATORS:
        raw = loader(ind.series_id)
        if raw.empty:
            continue
        normalized[ind.name] = normalize(raw.resample("D").ffill(), ind, window_years=5)
    df = compute_scores(pd.DataFrame(normalized).loc[bt._BT_START:])
    return df.resample("W-FRI").last().dropna(subset=["growth_score", "inflation_score"])


def _metrics(scores: pd.DataFrame, prices: pd.DataFrame, avail: list[str], start: str, end: str) -> dict:
    s_w, p_d = scores.loc[start:end], prices.loc[start:end]
    w = bt.build_v3_weights(s_w, p_d, avail, with_filters=True)
    r = bt._vbt_run(p_d, bt.to_daily_weights(w, avail, p_d.index))
    eq = r["equity_curve"].dropna()
    years = (eq.index[-1] - eq.index[0]).days / 365.25 if len(eq) > 1 else float("nan")
    cagr = ((eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1) * 100 if years and years > 0 else float("nan")
    return {"sharpe": r["sharpe_ratio"], "max_dd_pct": r["max_drawdown_pct"], "cagr_pct": cagr}


def main() -> None:
    cache: dict[str, pd.Series] = {}

    def raw(sid: str) -> pd.Series:
        if sid not in cache:
            cache[sid] = read_series(sid, start=bt._WARMUP_START)
        return cache[sid]

    overlay = _alfred_overlay()

    def read_with_overlay(sid, start, end=None):
        return overlay[sid] if sid in overlay else raw(sid)

    scores = {
        "OBS": _scores(raw),
        "PIT": _scores(lambda sid: pit.read_point_in_time(sid, bt._WARMUP_START, read=read_with_overlay)),
    }

    px = yf.download(bt._TICKERS, start=bt._BT_START, auto_adjust=True, progress=False)["Close"].dropna(how="all")
    avail = [t for t in bt._TICKERS if t in px.columns]
    px = px[avail]

    rows = []
    for label, s in scores.items():
        for period, (a, b) in {"IS": (bt._BT_START, bt._IS_END), "OOS": (bt._OOS_START, bt._BT_END)}.items():
            rows.append({"variant": label, "period": period, **_metrics(s, px, avail, a, b)})
        wf = bt.walk_forward(s, px, avail)
        sh = [r["v3f_sharpe"] for r in wf if not np.isnan(r.get("v3f_sharpe", np.nan))]
        rows.append({"variant": label, "period": "WF mean", "sharpe": float(np.mean(sh)) if sh else np.nan})

    both = scores["OBS"].join(scores["PIT"], lsuffix="_obs", rsuffix="_pit", how="inner")
    dom = lambda g, i: np.where(g >= 50, np.where(i >= 50, "REFL", "GOLD"), np.where(i >= 50, "STAG", "DEFL"))
    agree = (dom(both.growth_score_obs, both.inflation_score_obs) ==
             dom(both.growth_score_pit, both.inflation_score_pit)).mean()

    out = pd.DataFrame(rows)
    out.to_csv(_OUT, index=False)
    print("\n" + out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nWeekly quadrant agreement OBS vs PIT: {agree:.1%} of {len(both)} weeks")
    print(f"Saved {_OUT}")


if __name__ == "__main__":
    main()
