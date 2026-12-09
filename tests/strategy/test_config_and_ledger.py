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
              ("IEF", date(2026, 12, 4)): 100.0, ("IEF", date(2026, 12, 11)): 99.0,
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


def test_simulate_earns_next_week_return_with_decision_time_weights():
    from flowmacro.strategy.research import simulate
    idx = pd.date_range("2026-01-02", periods=4, freq="W-FRI")
    scores = pd.DataFrame({"growth_score": 75.0, "inflation_score": 25.0}, index=idx)
    px = pd.DataFrame(100.0, index=idx, columns=["SPY", "TLT"])
    px.loc[idx[1]:, "SPY"] = 110.0          # SPY jumps in week 2 only
    cfg = replace(sc.active(), version="t", momentum_threshold=None, vol_target=None)
    out = simulate(cfg, scores, px)
    w_spy = sc.apply_config(cfg, sc.regime_probs(cfg, 75.0, 25.0), None)["SPY"]
    assert list(out.index) == list(idx[1:])          # first decision earns from week 2
    assert out.loc[idx[1], "gross"] == pytest.approx(w_spy * 0.10)
    assert out.loc[idx[2], "gross"] == pytest.approx(0.0)
    assert out.loc[idx[1], "cost"] == 0.0            # entry from cash not charged
