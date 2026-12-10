"""Issue #7: values are usable only from their publication date."""
import pandas as pd
import pytest

from flowmacro.data.point_in_time import (
    first_release_yoy, first_releases, lag_days, read_point_in_time, shift_to_available,
)


def _s(pairs):
    return pd.Series([v for _, v in pairs], index=pd.to_datetime([d for d, _ in pairs]))


def test_fixed_lags_for_cot_claims_and_daily_fred():
    assert lag_days("cot_gold_net") == 3     # Tuesday as-of → Friday
    assert lag_days("ICSA") == 5
    assert lag_days("T10Y2Y") == 1
    assert lag_days("spy_200ma") == 0        # market prices known same day


def test_shift_moves_cot_tuesday_to_friday():
    out = shift_to_available(_s([("2026-12-01", 10.0)]), lag_days("cot_sp500_net"))
    assert out.index[0] == pd.Timestamp("2026-12-04")


def test_first_releases_uses_first_vintage_date_and_value():
    vint = pd.DataFrame({
        "date":           ["2026-07-01", "2026-07-01", "2026-10-01"],
        "realtime_start": ["2026-10-30", "2026-11-25", "2026-11-10"],
        "value":          [3.0,          3.3,          2.0],
    })
    out = first_releases(vint, "A191RL1Q225SBEA")
    # GDP Q3 (obs 2026-07-01): first printed 3.0 on 2026-10-30, revision ignored
    assert out.loc["2026-10-30"] == 3.0
    assert pd.Timestamp("2026-07-01") not in out.index
    assert pd.Timestamp("2026-11-25") not in out.index


def test_first_releases_caps_implausible_initial_vintage():
    # ALFRED's first vintage often covers decades at once; don't date a 1995
    # observation in 2005 — fall back to obs + lag.
    vint = pd.DataFrame({"date": ["1995-01-01"], "realtime_start": ["2005-06-01"], "value": [150.0]})
    out = first_releases(vint, "CPIAUCSL")
    assert out.index[0] == pd.Timestamp("1995-01-01") + pd.Timedelta(days=45)


def test_first_release_yoy_dated_at_newer_release():
    dates = pd.date_range("2025-01-01", periods=13, freq="MS")
    vint = pd.DataFrame({
        "date": dates,
        "realtime_start": dates + pd.Timedelta(days=40),
        "value": [100.0] * 12 + [103.0],
    })
    out = first_release_yoy(vint)
    assert len(out) == 1
    assert out.index[0] == pd.Timestamp("2026-01-01") + pd.Timedelta(days=40)
    assert out.iloc[0] == pytest.approx(3.0)


def test_read_prefers_stored_first_releases_and_drops_unreleased():
    stored = {
        "pit_UNRATE": _s([("2026-11-07", 4.3), ("2026-12-05", 4.4)]),
        "UNRATE": _s([("2026-10-01", 4.25), ("2026-11-01", 4.4)]),
    }
    read = lambda sid, start, end=None: stored.get(sid, pd.Series(dtype=float))
    out = read_point_in_time("UNRATE", "2026-01-01", end="2026-12-01", read=read)
    assert list(out.index) == [pd.Timestamp("2026-11-07")]   # Dec 5 release not known on Dec 1


def test_read_falls_back_to_fixed_lag_without_vintages():
    stored = {"IPMAN": _s([("2026-10-01", 100.0)])}
    read = lambda sid, start, end=None: stored.get(sid, pd.Series(dtype=float))
    out = read_point_in_time("IPMAN", "2026-01-01", end="2026-12-31", read=read)
    assert out.index[0] == pd.Timestamp("2026-10-01") + pd.Timedelta(days=48)
