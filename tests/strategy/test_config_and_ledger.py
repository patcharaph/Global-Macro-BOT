"""Issue #8: versioned configs, live/shadow ledger."""
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from flowmacro.portfolio.allocator import compute_blended_weights
from flowmacro.portfolio.momentum_filter import apply_momentum_filter
from flowmacro.portfolio.vol_targeting import apply_vol_targeting
from flowmacro.regime.probabilities import compute_regime_probabilities
from flowmacro.strategy import config as sc
from flowmacro.strategy.ledger import build_row


def _price_history(seed=0, weeks=32):
    rng = np.random.default_rng(seed)
    tickers = ["SPY", "QQQ", "IWM", "EFA", "EEM", "BTC-USD", "GLD", "DBC", "SLV", "UUP", "TLT", "IEF", "SHY"]
    rets = rng.normal(0.0, 0.03, size=(weeks, len(tickers)))
    rets[:, 1] -= 0.02   # QQQ trending down → momentum cut
    idx = pd.date_range("2026-05-01", periods=weeks, freq="W-FRI")
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=tickers)


def test_v1_reproduces_the_pre_config_live_pipeline():
    """Switching the live job to configs must not change today's weights."""
    v1 = sc.active()
    assert v1.version == "v1"
    ph = _price_history()
    probs = compute_regime_probabilities(68.0, 41.0)
    old = apply_vol_targeting(apply_momentum_filter(compute_blended_weights(probs), ph),
                              ph.pct_change().dropna())
    new = sc.apply_config(v1, sc.regime_probs(v1, 68.0, 41.0), ph)
    assert new.keys() == old.keys()
    for k in old:
        assert new[k] == pytest.approx(old[k])


def test_rebalance_band_holds_previous_weights_on_small_moves():
    cfg = replace(sc.active(), version="t", rebalance_band=0.05)
    probs = compute_regime_probabilities(60.0, 45.0)
    held = sc.apply_config(cfg, probs, None)
    nudged = compute_regime_probabilities(61.0, 45.0)
    assert sc.apply_config(cfg, nudged, None, held=held) == held


def test_invested_fraction_scales_exposure():
    cfg = replace(sc.active(), version="t", invested_fraction=0.70)
    w = sc.apply_config(cfg, compute_regime_probabilities(70.0, 30.0), None)
    assert sum(w.values()) == pytest.approx(0.70)


def test_configs_are_validated_and_immutable(tmp_path):
    with pytest.raises(ValueError):
        replace(sc.active(), version="bad", tau=17.3).validate()
    cfg = replace(sc.active(), version="v9")
    sc.save(cfg, tmp_path)
    assert sc.load("v9", tmp_path) == cfg
    with pytest.raises(FileExistsError):
        sc.save(cfg, tmp_path)


def test_ledger_row_uses_previous_weights_cost_and_benchmarks():
    prices = {("SPY", date(2026, 12, 4)): 100.0, ("SPY", date(2026, 12, 11)): 102.0,
              ("AGG", date(2026, 12, 4)): 100.0, ("AGG", date(2026, 12, 11)): 99.0,
              ("GLD", date(2026, 12, 4)): 100.0, ("GLD", date(2026, 12, 11)): 150.0}
    price_on = lambda t, d: prices.get((t, d))
    prev = {"run_date": "2026-12-04", "weights": {"SPY": 0.5, "Cash": 0.5}, "value": 100.0}
    row = build_row("v1", "live", date(2026, 12, 11), "GOLDILOCKS", 61.0,
                    {"SPY": 0.3, "GLD": 0.2}, prev, price_on)
    # held SPY 0.5 × +2% = +1%; GLD's +50% belongs to nobody yet
    assert row["gross_return"] == pytest.approx(0.01)
    assert row["cost"] == pytest.approx(0.4 * 0.0005)
    assert row["value"] == pytest.approx(100 * 1.01 * (1 - 0.0002))
    assert row["bench_spy_return"] == pytest.approx(0.02)
    assert row["bench_6040_return"] == pytest.approx(0.6 * 0.02 + 0.4 * -0.01)


def test_first_ledger_row_starts_at_100_without_returns():
    row = build_row("v1", "shadow", date(2026, 12, 11), "REFLATION", 55.0, {"SPY": 0.5}, None,
                    lambda t, d: 1.0)
    assert row["value"] == 100.0 and row["net_return"] is None


def _daily_setup():
    days = pd.bdate_range("2026-01-01", "2026-02-27")
    px = pd.DataFrame(100.0, index=days, columns=["SPY", "TLT", "AGG"])
    thursdays = days[days.weekday == 3]
    scores = pd.DataFrame({"growth_score": 75.0, "inflation_score": 25.0}, index=thursdays)
    cfg = replace(sc.active(), version="t", momentum_threshold=None, vol_target=None)
    return px, scores, cfg


def test_simulate_executes_next_trading_day_no_lookahead():
    from flowmacro.strategy.research import simulate
    px, scores, cfg = _daily_setup()
    # Deflation (no SPY) until the Thursday 2026-01-08 decision flips to Goldilocks
    scores.loc[:"2026-01-07"] = [25.0, 25.0]
    thu = pd.Timestamp("2026-01-08")
    fri = thu + pd.Timedelta(days=1)
    px.loc[fri:, "SPY"] = 110.0                              # jump the day after the signal
    px.loc[fri + pd.Timedelta(days=7):, "SPY"] = 121.0       # jump inside the next week
    out = simulate(cfg, scores, px)
    w_spy = sc.decide(cfg, 75.0, 25.0, None, thu)[1]["SPY"]
    w_spy_old = sc.decide(cfg, 25.0, 25.0, None, thu)[1]["SPY"]   # small softmax residual
    # The Goldilocks position is entered at Friday's close, so Friday's +10%
    # is earned only by last week's (deflation) SPY weight, not the new one.
    assert out.loc[fri, "gross"] == pytest.approx(w_spy_old * 0.10)
    assert w_spy_old < w_spy / 5
    assert out.loc[fri + pd.Timedelta(days=7), "gross"] == pytest.approx(w_spy * 0.10)
    assert out.loc[fri + pd.Timedelta(days=7), "bench"] == pytest.approx(0.6 * 0.10)
    # The switch is traded at Friday's close, so its cost lands in the period it starts
    assert out.loc[fri, "cost"] == 0.0
    assert out.loc[fri + pd.Timedelta(days=7), "cost"] > 0
    assert out.loc[fri + pd.Timedelta(days=14), "cost"] == 0.0


def test_latest_backtest_week_equals_live_decision():
    """Issue #12 acceptance: the last backtest decision = what the weekly email shows."""
    from flowmacro.strategy.research import decisions
    ph = _price_history(seed=3, weeks=40)
    px = ph.resample("B").ffill()            # daily closes
    thursdays = px.index[px.index.weekday == 3][-6:]
    scores = pd.DataFrame({"growth_score": [55, 60, 66, 70, 64, 61],
                           "inflation_score": [40, 42, 47, 52, 58, 61]}, index=thursdays, dtype=float)
    cfg = replace(sc.active(), version="t", rebalance_band=0.03)
    bt = decisions(cfg, scores, px)
    # Live path: weekly.py reads each ticker's daily series, decides with last week's weights
    live_daily = pd.DataFrame({t: px[t].loc[:thursdays[-1]] for t in px.columns})
    _, live_w = sc.decide(cfg, 61.0, 61.0, live_daily, thursdays[-1], held=bt[-2][1])
    assert bt[-1][1].keys() == live_w.keys()
    for k in live_w:
        assert bt[-1][1][k] == pytest.approx(live_w[k])


def test_holiday_friday_executes_on_next_market_day():
    """BTC has weekend rows; a holiday Friday must not turn a week's return into 0."""
    from flowmacro.strategy.research import simulate
    days = pd.date_range("2026-03-26", "2026-04-17", freq="D")       # calendar days (BTC)
    px = pd.DataFrame({"SPY": 100.0, "AGG": 100.0, "BTC-USD": 100.0}, index=days)
    px.loc[px.index.weekday >= 5, ["SPY", "AGG"]] = np.nan               # weekends
    px.loc["2026-04-03", ["SPY", "AGG"]] = np.nan                        # Good Friday
    px.loc["2026-04-06":, "SPY"] = 110.0
    thursdays = days[days.weekday == 3]
    scores = pd.DataFrame({"growth_score": 75.0, "inflation_score": 25.0}, index=thursdays)
    cfg = replace(sc.active(), version="t", momentum_threshold=None, vol_target=None)
    out = simulate(cfg, scores, px)
    assert pd.Timestamp("2026-04-06") in out.index            # executed Monday, not Good Friday
    assert out["bench"].sum() == pytest.approx(0.6 * 0.10)     # the +10% week is counted once
