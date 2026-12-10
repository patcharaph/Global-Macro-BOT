"""Issue #10: trend overlays, momentum off-by-one, risk-only vol targeting,
drawdown control, partial rebalance, executor cap / Cash."""
from dataclasses import replace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from flowmacro.portfolio.momentum_filter import (
    SMA_WEEKS, TSMOM_WEEKS, apply_momentum_filter, apply_trend_overlay, n_week_return,
)
from flowmacro.portfolio.vol_targeting import apply_risk_vol_targeting
from flowmacro.strategy import config as sc


def _weekly(values, col="SPY"):
    idx = pd.date_range("2024-01-07", periods=len(values), freq="W")
    return pd.DataFrame({col: values}, index=idx, dtype=float)


# ── off-by-one (review L3) ────────────────────────────────────────────────────

def test_n_week_return_spans_exactly_n_weeks():
    p = _weekly(np.arange(1, 31))["SPY"]          # 30 closes: 1..30
    assert n_week_return(p, 13) == pytest.approx(30 / 17 - 1)   # P[-1] / P[-14]
    assert n_week_return(p, 29) == pytest.approx(30 / 1 - 1)
    assert n_week_return(p, 30) is None           # needs 31 closes


def test_dual_filter_uses_full_13_and_26_week_returns():
    # Flat at 100, then −6% exactly 13 and 26 weeks before the last close.
    # A 12-/25-week return (the old bug) would see 0% and not cut.
    vals = [100.0] * 27
    vals[-14] = vals[-27] = 106.4                 # 100/106.4 − 1 = −6.0%
    w = apply_momentum_filter({"SPY": 0.5}, _weekly(vals), threshold=-0.05)
    assert w["SPY"] == pytest.approx(0.25) and w["Cash"] == pytest.approx(0.25)
    # with only 26 closes the 26-week return is unknown → no cut
    w = apply_momentum_filter({"SPY": 0.5}, _weekly(vals[1:]), threshold=-0.05)
    assert w["SPY"] == 0.5


# ── standard overlays ─────────────────────────────────────────────────────────

def test_sma10m_goes_to_cash_below_average():
    up = list(np.linspace(100, 140, SMA_WEEKS))
    assert apply_trend_overlay({"SPY": 0.4}, _weekly(up), "sma10m")["SPY"] == 0.4
    down = up[:-1] + [110.0]                      # last close under the 43-week mean
    w = apply_trend_overlay({"SPY": 0.4}, _weekly(down), "sma10m")
    assert w["SPY"] == 0 and w["Cash"] == pytest.approx(0.4)


def test_tsmom12m_uses_52_week_return():
    vals = [100.0] * (TSMOM_WEEKS + 1)
    vals[-1] = 99.0
    assert apply_trend_overlay({"GLD": 0.3}, _weekly(vals, "GLD"), "tsmom12m")["GLD"] == 0
    vals[-1] = 101.0
    assert apply_trend_overlay({"GLD": 0.3}, _weekly(vals, "GLD"), "tsmom12m")["GLD"] == 0.3
    # too little history → leave alone
    assert apply_trend_overlay({"GLD": 0.3}, _weekly(vals[2:], "GLD"), "tsmom12m")["GLD"] == 0.3


def test_overlay_switchable_in_config():
    for ov in ("dual", "sma10m", "tsmom12m"):
        replace(sc.load("v1"), trend_overlay=ov).validate()
    with pytest.raises(ValueError):
        replace(sc.load("v1"), trend_overlay="macd").validate()
    assert sc.PRICE_LOOKBACK_WEEKS >= TSMOM_WEEKS + 1


# ── vol targeting on risk assets only ─────────────────────────────────────────

def test_risk_vol_targeting_scales_only_risk_assets():
    rng = np.random.default_rng(0)
    rets = pd.DataFrame({"SPY": rng.normal(0, 0.04, 40), "IEF": rng.normal(0, 0.005, 40)})
    w = apply_risk_vol_targeting({"SPY": 0.5, "IEF": 0.3}, rets, target_vol=0.10)
    assert w["IEF"] == 0.3
    assert 0 < w["SPY"] < 0.5
    v = np.array([w["SPY"], w["IEF"]])
    vol = float(np.sqrt(v @ (rets.tail(26).cov().values * 52) @ v))
    assert vol == pytest.approx(0.10, abs=1e-4)
    assert w["Cash"] == pytest.approx(0.5 - w["SPY"])


# ── drawdown control + partial rebalance ──────────────────────────────────────

def test_drawdown_steps_cut_exposure():
    cfg = replace(sc.load("v1"), version="t", momentum_threshold=None, vol_target=None,
                  dd_steps=[[0.10, 0.75], [0.15, 0.5]])
    cfg.validate()
    probs = sc.regime_probs(cfg, 70, 30)
    full = sc.apply_config(cfg, probs, None, drawdown=0.05)
    mid = sc.apply_config(cfg, probs, None, drawdown=0.12)
    low = sc.apply_config(cfg, probs, None, drawdown=0.20)
    inv = lambda w: sum(v for a, v in w.items() if a != "Cash")
    assert inv(mid) == pytest.approx(0.75 * inv(full))
    assert inv(low) == pytest.approx(0.5 * inv(full))
    with pytest.raises(ValueError):
        replace(cfg, dd_steps=[[0.15, 0.5], [0.10, 0.75]]).validate()


def test_partial_rebalance_band_and_rate():
    cfg = replace(sc.load("v1"), version="t", asset_band=0.02, trade_rate=0.5)
    held = {"SPY": 0.40, "TLT": 0.20, "Cash": 0.40}
    target = {"SPY": 0.41, "TLT": 0.40, "GLD": 0.10, "Cash": 0.09}
    out = sc._partial_rebalance(cfg, target, held)
    assert out["SPY"] == 0.40                     # inside the 2pp band: no trade
    assert out["TLT"] == pytest.approx(0.30)      # half the gap
    assert out["GLD"] == pytest.approx(0.05)
    assert sum(out.values()) == pytest.approx(1.0)


def test_simulate_drawdown_control_uses_only_completed_periods():
    from flowmacro.strategy.research import simulate
    days = pd.bdate_range("2026-01-01", "2026-04-30")
    px = pd.DataFrame(100.0, index=days, columns=["SPY", "QQQ", "IWM", "EFA", "EEM", "BTC-USD", "AGG"])
    px.loc["2026-01-16":, ["SPY", "QQQ", "IWM", "EFA", "EEM", "BTC-USD"]] = 70.0   # −30% crash
    thursdays = days[days.weekday == 3]
    scores = pd.DataFrame({"growth_score": 90.0, "inflation_score": 10.0}, index=thursdays)
    base = replace(sc.load("v1"), version="t", momentum_threshold=None, vol_target=None)
    ddc = replace(base, dd_steps=[[0.10, 0.5]])
    a, b = simulate(base, scores, px), simulate(ddc, scores, px)
    assert (a["exposure"] == a["exposure"].iloc[0]).all()
    # the crash period itself is held at full exposure (not foreseen) …
    crash = a.index[a["gross"] < -0.1][0]
    assert b.loc[crash, "exposure"] == pytest.approx(a.loc[crash, "exposure"])
    # … and exposure is halved from the next decision on
    assert b["exposure"].iloc[-1] == pytest.approx(0.5 * a["exposure"].iloc[-1])


# ── executor ──────────────────────────────────────────────────────────────────

def test_executor_caps_at_25pct_and_never_orders_cash():
    from flowmacro.broker.base import AccountSnapshot
    from flowmacro.broker import executor
    broker = MagicMock()
    broker.get_account.return_value = AccountSnapshot(total_value=10_000.0, cash=10_000.0)
    with patch.object(executor, "check_guards"), patch.object(executor, "record_value"), \
         patch.object(executor, "_fetch_prices", return_value={"SPY": 100.0, "TLT": 50.0}):
        out = executor.execute_rebalance(broker, {"SPY": 0.60, "TLT": 0.10, "Cash": 0.30}, dry_run=True)
    assert sorted(out["order_ids"]) == ["DRY-SPY", "DRY-TLT"]
    assert executor._MAX_WEIGHT_CAP == 0.25
