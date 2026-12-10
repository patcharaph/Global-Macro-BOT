import numpy as np
import pandas as pd
import pytest
from flowmacro.regime.indicators import Indicator, compute_percentile, normalize


def _days(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2015-01-01", periods=n, freq="D")


def _series(n: int = 300) -> pd.Series:
    return pd.Series(np.arange(n, dtype=float), index=_days(n))


# ── compute_percentile ───────────────────────────────────────────────────────

def test_output_bounded_0_to_100():
    result = compute_percentile(_series(), window_years=1)
    valid = result.dropna()
    assert not valid.empty
    assert (valid >= 0).all() and (valid <= 100).all()


def test_ascending_series_ends_near_100():
    # Monotonically increasing → last value is the max → percentile ≈ 100
    result = compute_percentile(_series(), window_years=1)
    assert result.dropna().iloc[-1] > 95.0


def test_descending_series_ends_near_0():
    series = pd.Series(np.arange(300, 0, -1, dtype=float), index=_days(300))
    result = compute_percentile(series, window_years=1)
    assert result.dropna().iloc[-1] < 5.0


def test_min_periods_produces_nans_at_start():
    # window_years=1 needs half a year (182 days); 100 days → all NaN
    short = pd.Series(np.arange(100, dtype=float), index=_days(100))
    result = compute_percentile(short, window_years=1)
    assert result.isna().all()


def test_constant_series_returns_nan_or_50():
    # All values equal → rank is undefined (or 50 depending on implementation)
    series = pd.Series([5.0] * 300, index=_days(300))
    result = compute_percentile(series, window_years=1)
    valid = result.dropna()
    # Accept either all-NaN or all ≈ 50 (both are correct for constant input)
    if not valid.empty:
        assert ((valid >= 49.0) & (valid <= 51.0)).all()


# ── normalize (inverse flag) ─────────────────────────────────────────────────

def _ind(inverse: bool) -> Indicator:
    return Indicator("test", "TEST", "growth", 1, inverse, "fred")


def test_normalize_non_inverse_same_as_percentile():
    series = _series()
    raw = compute_percentile(series, window_years=1)
    normed = normalize(series, _ind(False), window_years=1)
    pd.testing.assert_series_equal(raw, normed)


def test_normalize_inverse_flips():
    # normal + inverse must sum to 100 at every valid point
    series = _series()
    normal = normalize(series, _ind(False), window_years=1).dropna()
    inverse = normalize(series, _ind(True), window_years=1).dropna()
    diff = (normal + inverse - 100).abs()
    assert (diff < 1e-9).all()


def test_normalize_inverse_ascending_ends_near_0():
    # Ascending series, inverse=True → last value ranks low
    result = normalize(_series(), _ind(True), window_years=1)
    assert result.dropna().iloc[-1] < 5.0


def test_window_is_five_calendar_years_not_1260_rows():
    """Issue #11 (M3): on calendar-daily data 5 × 252 rows was only ≈ 3.45 years."""
    n = 8 * 365
    s = pd.Series(np.zeros(n), index=_days(n))
    s.iloc[0:30] = 10.0        # a spike 8 years ago: outside any 5-year window
    s.iloc[-1700] = 10.0       # a spike ~4.65 years ago: inside 5y, outside 3.45y
    s.iloc[-1] = 5.0
    pct = compute_percentile(s, window_years=5)
    window = s.loc[s.index[-1] - pd.Timedelta(days=1826) + pd.Timedelta(days=1):]
    expected = window.rank(pct=True).iloc[-1] * 100
    assert pct.iloc[-1] == pytest.approx(expected)
    assert pct.iloc[-1] < 100      # the 4.65-year-old spike is still in the window
