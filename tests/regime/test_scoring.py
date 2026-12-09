"""Issue #11: shared scorer, stale indicators, smoothing, COT net/OI, naming."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from flowmacro.regime.indicators import INDICATORS
from flowmacro.regime.scoring import read_raws, score_daily, stale_report, weekly_scores
from flowmacro.strategy import config as sc


def _raws(end="2026-12-10", stale_ipman=False):
    rng = np.random.default_rng(1)
    out = {}
    for ind in INDICATORS:
        freq = {"IPMAN": "MS", "UNRATE": "MS", "cpi_yoy": "MS", "A191RL1Q225SBEA": "QS", "ICSA": "W-THU"}.get(
            ind.series_id, "W-FRI" if ind.source == "cot" else "B")
        idx = pd.date_range("2005-01-01", end, freq=freq)
        if ind.series_id == "IPMAN" and stale_ipman:
            idx = idx[idx <= "2026-08-01"]
        out[ind.name] = pd.Series(rng.normal(2, 1, len(idx)).cumsum() / 10 + 2, index=idx)
    return out


def test_stale_indicator_is_dropped_and_reported():
    fresh, _, _ = score_daily(_raws(), end="2026-12-10")
    raws = _raws(stale_ipman=True)
    stale, norm, age = score_daily(raws, end="2026-12-10")
    assert np.isnan(norm["industrial_production"].iloc[-1])
    assert age["industrial_production"].iloc[-1] > 45
    rep = stale_report(raws, "2026-12-10")
    assert [r["name"] for r in rep] == ["industrial_production"]
    assert rep[0]["series_id"] == "IPMAN" and rep[0]["last_published"] == "2026-08-01"
    # the score is still defined from the remaining indicators
    assert not np.isnan(stale["growth_score"].iloc[-1])
    # with the stale reading dropped, the growth score differs from the full-data one
    assert stale["growth_score"].iloc[-1] != pytest.approx(fresh["growth_score"].iloc[-1])


def test_missing_indicator_is_reported():
    raws = _raws()
    raws.pop("gdp_growth")
    assert [r["name"] for r in stale_report(raws, "2026-12-10")] == ["gdp_growth"]


def test_live_score_equals_backtest_score_for_the_same_thursday():
    """Live scores `today` with score_daily; the backtest takes weekly_scores."""
    raws = _raws()
    thu = pd.Timestamp("2026-12-03")
    live, _, _ = score_daily({k: v[v.index <= thu] for k, v in raws.items()}, end=thu)
    bt = weekly_scores({k: v[v.index <= thu] for k, v in raws.items()}, end=thu)
    assert live.iloc[-1]["growth_score"] == pytest.approx(bt.loc[thu, "growth_score"])
    assert live.iloc[-1]["inflation_score"] == pytest.approx(bt.loc[thu, "inflation_score"])


def test_read_raws_skips_empty_series():
    raws = read_raws(lambda sid: pd.Series(dtype=float) if sid == "T10Y2Y" else pd.Series([1.0], index=[pd.Timestamp("2020-01-01")]))
    assert "yield_curve" not in raws and "credit_spread" in raws


# ── smoothing ─────────────────────────────────────────────────────────────────

def test_prob_smoothing_off_by_default_and_ema_when_on():
    v1 = sc.load("v1")
    hist = pd.DataFrame({"growth_score": [25.0] * 10, "inflation_score": [25.0] * 10})
    assert sc.regime_probs(v1, 80, 20, hist) == sc.regime_probs(v1, 80, 20)
    sm = replace(v1, prob_smoothing=4)
    sm.validate()
    raw = sc.regime_probs(v1, 80, 20)
    smooth = sc.regime_probs(sm, 80, 20, hist)
    # 10 weeks of deflation pull the smoothed Goldilocks probability down by 1 − α = 60%
    alpha = 2 / 5
    defl = sc.regime_probs(v1, 25, 25)
    assert smooth["GOLDILOCKS"] == pytest.approx(alpha * raw["GOLDILOCKS"] + (1 - alpha) * defl["GOLDILOCKS"])
    assert sum(smooth.values()) == pytest.approx(1.0)


def test_backtest_and_live_pass_the_same_history():
    from flowmacro.strategy.research import _history
    idx = pd.date_range("2026-01-01", periods=12, freq="W-THU")
    scores = pd.DataFrame({"growth_score": np.linspace(30, 80, 12), "inflation_score": 40.0}, index=idx)
    cfg = replace(sc.load("v1"), prob_smoothing=2)
    t = idx[-1]
    h = _history(scores, t, cfg)
    assert h.index[-1] == idx[-2]                       # strictly before the decision
    live_probs = sc.regime_probs(cfg, *scores.loc[t], scores.loc[:idx[-2]])
    assert sc.decide(cfg, *scores.loc[t], None, t, score_history=h)[0] == live_probs


# ── COT net / open interest ───────────────────────────────────────────────────

def test_cot_net_over_open_interest():
    from flowmacro.data.sources import cot
    rows = pd.DataFrame({
        "date": pd.to_datetime(["2026-12-01", "2026-12-01", "2026-11-24"]),
        cot._COL_LONG: [600.0, 100.0, 300.0], cot._COL_SHORT: [200.0, 0.0, 300.0], cot._COL_OI: [1500.0, 500.0, 1000.0],
    })
    s = cot.net_over_oi(rows)
    assert s.loc["2026-12-01"] == pytest.approx(500 / 2000)
    assert s.loc["2026-11-24"] == 0.0


def test_cot_scored_as_net_oi_dated_by_release():
    from flowmacro.data.point_in_time import lag_days
    cot_inds = [i for i in INDICATORS if i.source == "cot"]
    assert cot_inds and all(i.series_id.endswith("_netoi") for i in cot_inds)
    assert all(lag_days(i.series_id) == 3 for i in cot_inds)   # Tuesday as-of → Friday release


# ── naming ────────────────────────────────────────────────────────────────────

def test_ipman_is_named_industrial_production_with_ml_alias():
    from flowmacro.regime.ml_predictor import _feature
    names = {i.series_id: i.name for i in INDICATORS}
    assert names["IPMAN"] == "industrial_production"
    assert "ism_pmi" not in names.values()
    assert _feature({"industrial_production": 61.0}, "ism_pmi") == 61.0
