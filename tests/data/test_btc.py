"""Issue #33: BTC from yfinance (Binance blocks GitHub Actions), Binance as
fallback, and a gap since the last stored row is filled automatically."""
from datetime import date

import pandas as pd
import pytest

from flowmacro.data.sources import btc


def _s(vals, name="x"):
    return pd.Series(vals, index=pd.date_range("2026-12-01", periods=len(vals)), name=name)


def test_yfinance_is_primary(monkeypatch):
    monkeypatch.setattr("flowmacro.data.sources.prices.fetch_price", lambda t, s, e=None: _s([1.0, 2.0], t))
    monkeypatch.setattr("flowmacro.data.sources.binance.fetch_btc_price",
                        lambda s, e=None: pytest.fail("Binance must not be called"))
    out = btc.fetch_btc_price("2026-12-01")
    assert out.name == "BTC-USD"
    assert list(out) == [1.0, 2.0]


def test_falls_back_to_binance(monkeypatch):
    def boom(*a, **k):
        raise ValueError("yfinance down")
    monkeypatch.setattr("flowmacro.data.sources.prices.fetch_price", boom)
    monkeypatch.setattr("flowmacro.data.sources.binance.fetch_btc_price",
                        lambda s, e=None: _s([3.0], "BTC-USD"))
    assert list(btc.fetch_btc_price("2026-12-01")) == [3.0]


def test_raises_with_both_errors_when_all_fail(monkeypatch):
    def boom_yf(*a, **k):
        raise ValueError("yf err")

    def boom_bn(*a, **k):
        raise RuntimeError("451 Client Error")
    monkeypatch.setattr("flowmacro.data.sources.prices.fetch_price", boom_yf)
    monkeypatch.setattr("flowmacro.data.sources.binance.fetch_btc_price", boom_bn)
    with pytest.raises(RuntimeError, match="yf err.*451"):
        btc.fetch_btc_price("2026-12-01")


@pytest.mark.parametrize("last, expected", [
    (None, "2026-12-03"),                      # nothing stored: usual 7-day window
    (date(2026, 12, 9), "2026-12-03"),         # up to date: usual 7-day window
    (date(2026, 9, 24), "2026-09-23"),         # outage gap: start just before it
    (date(2024, 1, 1), "2025-11-05"),          # very old: capped at 400 days
])
def test_fetch_start_fills_gap(last, expected):
    assert btc.fetch_start(last, today=date(2026, 12, 10)) == expected
