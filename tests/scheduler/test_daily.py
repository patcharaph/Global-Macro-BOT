"""Issue #3: spy_200ma / dxy_trend must be computed from stored history, not
from the 7-day fetch window, so their latest date matches the latest price."""
import pandas as pd
import pytest

from flowmacro.scheduler import daily


def _prices(n: int, end: str = "2026-12-09") -> pd.Series:
    idx = pd.bdate_range(end=end, periods=n)
    return pd.Series(range(100, 100 + n), index=idx, dtype=float)


def test_compute_trend_indicators_latest_date_matches_price():
    spy, uup = _prices(260), _prices(260)
    out = daily.compute_trend_indicators(spy, uup)
    assert out["spy_200ma"].index[-1] == spy.index[-1]
    assert out["dxy_trend"].index[-1] == uup.index[-1]


def test_compute_trend_indicators_skips_short_series():
    out = daily.compute_trend_indicators(_prices(7), _prices(7))
    assert out == {}


def test_run_writes_fresh_derived_values(monkeypatch):
    history = {"SPY": _prices(300, end="2026-12-08"), "UUP": _prices(300, end="2026-12-08")}
    fresh_idx = pd.bdate_range(end="2026-12-09", periods=5)
    fresh = pd.DataFrame({t: pd.Series(500.0, index=fresh_idx) for t in daily._PRICE_TICKERS})

    monkeypatch.setattr(daily, "fetch_prices", lambda *a, **k: (fresh, {t: 1 for t in daily._PRICE_TICKERS}))
    monkeypatch.setattr(daily, "read_series", lambda sid, start, end=None: history.get(sid, pd.Series(dtype=float)))
    written: dict[str, pd.Series] = {}
    monkeypatch.setattr(daily, "upsert_series", lambda sid, s: written.__setitem__(sid, s))
    monkeypatch.setattr(daily.snapshot, "write_from_store", lambda job: "skipped")
    monkeypatch.setattr("flowmacro.data.sources.binance.fetch_btc_price",
                        lambda start: pd.Series(dtype=float), raising=False)

    daily.run()

    for sid in ("spy_200ma", "dxy_trend"):
        assert sid in written, sid
        assert written[sid].index[-1] == pd.Timestamp("2026-12-09")
        assert len(written[sid]) <= daily._DERIVED_WRITE_ROWS
        # fresh price (500) is well above the trailing MA → positive reading
        assert written[sid].iloc[-1] > 0
