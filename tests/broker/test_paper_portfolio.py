"""Tests for flowmacro.broker.paper_portfolio — paper trading P&L behavior."""
import pytest
from datetime import date
from unittest.mock import patch, MagicMock
import pandas as pd
import pytest


def _empty_series():
    return pd.Series(dtype=float)


def _series(value: float, on: date):
    return pd.Series([value], index=[pd.Timestamp(on)])


# ── Cycle 7: first run initialises at $3,000 ─────────────────────────────────

@patch("flowmacro.broker.paper_portfolio.upsert_series")
@patch("flowmacro.broker.paper_portfolio.read_series")
def test_init_run_stores_initial_cash(mock_read, mock_upsert):
    mock_read.return_value = _empty_series()  # no prior state

    from flowmacro.broker.paper_portfolio import update, _INITIAL_CASH
    summary = update("TRANSITIONING", date(2026, 6, 6))

    assert "INITIALISED" in summary
    assert f"${_INITIAL_CASH:,.2f}" in summary
    mock_upsert.assert_called_once()
    stored_value = mock_upsert.call_args[0][1].iloc[0]
    assert stored_value == _INITIAL_CASH


# ── Cycle 8: TRANSITIONING regime → 0% P&L (GLD/SHY basket, flat prices) ────

@patch("flowmacro.broker.paper_portfolio._price_on")
@patch("flowmacro.broker.paper_portfolio.upsert_series")
@patch("flowmacro.broker.paper_portfolio.read_series")
def test_transitioning_regime_earns_zero(mock_read, mock_upsert, mock_price):
    last_date = date(2026, 5, 30)
    mock_read.side_effect = [
        _series(3000.0, last_date),      # paper_total_value
        _series(0.0,    last_date),      # regime_code = 0 = TRANSITIONING
    ]
    mock_price.return_value = 100.0      # p0 = p1 = 100 → 0% return on GLD/SHY

    from flowmacro.broker.paper_portfolio import update
    summary = update("TRANSITIONING", date(2026, 6, 6))

    stored_value = mock_upsert.call_args[0][1].iloc[0]
    assert stored_value == pytest.approx(3000.0)  # flat prices → value unchanged
    assert "Week P&L" in summary


# ── Cycle 9: DEFLATION regime → P&L from TLT/IEF/UUP returns ────────────────

@patch("flowmacro.broker.paper_portfolio._price_on")
@patch("flowmacro.broker.paper_portfolio.upsert_series")
@patch("flowmacro.broker.paper_portfolio.read_series")
def test_deflation_regime_applies_ticker_returns(mock_read, mock_upsert, mock_price):
    last_date = date(2026, 5, 30)
    mock_read.side_effect = [
        _series(3000.0, last_date),   # paper_total_value
        _series(4.0,    last_date),   # regime_code = 4 = DEFLATION
    ]

    # DEFLATION weights: TLT 40%, IEF 25%, UUP 15% (of 80% investable = 32%/20%/12%)
    # All prices up 10%
    mock_price.return_value = 110.0  # p1; p0 computed from same mock → 110/110 = 0%
    # Make p0 = 100, p1 = 110 → 10% return
    call_count = {"n": 0}
    def price_side(ticker, on):
        call_count["n"] += 1
        return 100.0 if call_count["n"] % 2 == 1 else 110.0
    mock_price.side_effect = price_side

    from flowmacro.broker.paper_portfolio import update
    summary = update("DEFLATION", date(2026, 6, 6))

    stored_value = mock_upsert.call_args[0][1].iloc[0]
    # Should be > $3,000 (positive return from bond positions)
    assert stored_value > 3000.0
    assert "Week P&L" in summary
    assert "Regime held: DEFLATION" in summary


# ── Cycle 10: already updated today → returns empty string ───────────────────

@patch("flowmacro.broker.paper_portfolio.upsert_series")
@patch("flowmacro.broker.paper_portfolio.read_series")
def test_no_double_update_same_day(mock_read, mock_upsert):
    today = date(2026, 6, 6)
    mock_read.return_value = _series(3000.0, today)  # last update = today

    from flowmacro.broker.paper_portfolio import update
    summary = update("GOLDILOCKS", today)

    assert summary == ""
    mock_upsert.assert_not_called()


# ── compute_virtual_b_value ───────────────────────────────────────────────────

@patch("flowmacro.broker.paper_portfolio.upsert_series")
@patch("flowmacro.broker.paper_portfolio.read_series")
def test_virtual_b_init_returns_initial_cash(mock_read, mock_upsert):
    mock_read.return_value = _empty_series()

    from flowmacro.broker.paper_portfolio import compute_virtual_b_value, _INITIAL_CASH_B
    result = compute_virtual_b_value({"SPY": 0.5, "TLT": 0.3, "Cash": 0.2}, date(2026, 6, 6))

    assert result == _INITIAL_CASH_B
    mock_upsert.assert_called_once()
    stored = mock_upsert.call_args[0][1].iloc[0]
    assert stored == _INITIAL_CASH_B


@patch("flowmacro.broker.paper_portfolio._price_on")
@patch("flowmacro.broker.paper_portfolio.upsert_series")
@patch("flowmacro.broker.paper_portfolio.read_series")
def test_virtual_b_computes_weighted_return(mock_read, mock_upsert, mock_price):
    last_date = date(2026, 5, 30)
    mock_read.return_value = _series(3000.0, last_date)

    call_count = {"n": 0}
    def price_side(ticker, on):
        call_count["n"] += 1
        return 100.0 if call_count["n"] % 2 == 1 else 110.0  # +10% every ticker
    mock_price.side_effect = price_side

    from flowmacro.broker.paper_portfolio import compute_virtual_b_value
    weights = {"SPY": 0.40, "TLT": 0.40}
    result = compute_virtual_b_value(weights, date(2026, 6, 6))

    # total weight 0.80, each +10% → portfolio +8% → $3,000 × 1.08 = $3,240
    assert result == pytest.approx(3000.0 * 1.08)
    stored = mock_upsert.call_args[0][1].iloc[0]
    assert stored == pytest.approx(3240.0)


@patch("flowmacro.broker.paper_portfolio.upsert_series")
@patch("flowmacro.broker.paper_portfolio.read_series")
def test_virtual_b_no_double_update_same_day(mock_read, mock_upsert):
    today = date(2026, 6, 6)
    mock_read.return_value = _series(3100.0, today)

    from flowmacro.broker.paper_portfolio import compute_virtual_b_value
    result = compute_virtual_b_value({"SPY": 0.8}, today)

    assert result == 3100.0
    mock_upsert.assert_not_called()


@patch("flowmacro.broker.paper_portfolio._price_on")
@patch("flowmacro.broker.paper_portfolio.upsert_series")
@patch("flowmacro.broker.paper_portfolio.read_series")
def test_virtual_b_missing_price_treated_as_zero(mock_read, mock_upsert, mock_price):
    last_date = date(2026, 5, 30)
    mock_read.return_value = _series(3000.0, last_date)
    mock_price.return_value = None  # all prices missing

    from flowmacro.broker.paper_portfolio import compute_virtual_b_value
    result = compute_virtual_b_value({"SPY": 0.8}, date(2026, 6, 6))

    # missing prices → 0% return → value unchanged
    assert result == pytest.approx(3000.0)


# ── Issue #4: held weights, not this week's, earn the week's return ───────────

def test_turnover_cost_charges_per_unit_traded_and_ignores_cash():
    from flowmacro.broker.paper_portfolio import turnover_cost, _COST_PER_SIDE
    held = {"SPY": 0.5, "TLT": 0.3, "Cash": 0.2}
    new = {"SPY": 0.3, "TLT": 0.3, "GLD": 0.2, "Cash": 0.2}
    # |0.3-0.5| + |0.2-0| = 0.4 traded
    assert turnover_cost(held, new) == pytest.approx(0.4 * _COST_PER_SIDE)
    assert turnover_cost(None, new) == 0.0
    assert turnover_cost(held, None) == 0.0


@patch("flowmacro.broker.paper_portfolio._last_final_weights_from_supabase")
@patch("flowmacro.broker.paper_portfolio._price_on")
@patch("flowmacro.broker.paper_portfolio.upsert_series")
@patch("flowmacro.broker.paper_portfolio.read_series")
def test_update_uses_stored_final_weights_and_deducts_cost(mock_read, mock_upsert, mock_price, mock_final):
    last_date = date(2026, 5, 29)
    mock_read.side_effect = [
        _series(3000.0, last_date),   # paper_total_value
        _series(1.0,    last_date),   # regime_code (label only)
    ]
    # Stored post-filter weights differ from any softmax recomputation
    mock_final.return_value = {"SPY": 0.5}
    mock_price.side_effect = lambda t, on: 100.0 if on == last_date else 110.0

    from flowmacro.broker.paper_portfolio import update, _COST_PER_SIDE
    update("GOLDILOCKS", date(2026, 6, 5), new_weights={"SPY": 0.3, "TLT": 0.2})

    mock_final.assert_called_once_with(last_date)
    stored = mock_upsert.call_args[0][1].iloc[0]
    # SPY +10% × 0.5 = +5%; turnover |0.3-0.5| + 0.2 = 0.4
    assert stored == pytest.approx(3000.0 * 1.05 * (1 - 0.4 * _COST_PER_SIDE))


@patch("flowmacro.broker.paper_portfolio._price_on")
@patch("flowmacro.broker.paper_portfolio.upsert_series")
@patch("flowmacro.broker.paper_portfolio.read_series")
def test_virtual_b_return_comes_from_held_not_new_weights(mock_read, mock_upsert, mock_price):
    last_date = date(2026, 5, 29)
    mock_read.return_value = _series(3000.0, last_date)
    mock_price.side_effect = lambda t, on: 100.0 if (on == last_date or t != "SPY") else 120.0

    from flowmacro.broker.paper_portfolio import compute_virtual_b_value, _COST_PER_SIDE
    # Held TLT (flat) last week; this week's signal moves into SPY, which
    # already rallied 20% — B must NOT be credited with that move.
    result = compute_virtual_b_value({"TLT": 0.8}, date(2026, 6, 5), new_weights={"SPY": 0.8})

    assert result == pytest.approx(3000.0 * (1 - 1.6 * _COST_PER_SIDE))


@patch("flowmacro.broker.paper_portfolio._price_on")
@patch("flowmacro.broker.paper_portfolio.upsert_series")
@patch("flowmacro.broker.paper_portfolio.read_series")
def test_virtual_b_without_previous_weights_is_flat(mock_read, mock_upsert, mock_price):
    mock_read.return_value = _series(3000.0, date(2026, 5, 29))
    mock_price.return_value = 999.0

    from flowmacro.broker.paper_portfolio import compute_virtual_b_value
    assert compute_virtual_b_value(None, date(2026, 6, 5), new_weights={"SPY": 0.8}) == pytest.approx(3000.0)
