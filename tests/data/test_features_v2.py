"""features_v2: never forward-fill a dead source; the live row must be populated."""
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd

from flowmacro.data import features_v2 as fv2

TODAY = pd.Timestamp(date.today())


def _daily(start="2015-01-01", end=TODAY - timedelta(days=2), seed=0):
    idx = pd.bdate_range(start, end)
    return pd.Series(np.random.default_rng(seed).normal(0, 0.05, len(idx)).cumsum() + 3, index=idx)


def _monthly(start="2015-01-01", end=TODAY - timedelta(days=40)):
    idx = pd.date_range(start, end, freq="MS")
    return pd.Series(np.linspace(1, 5, len(idx)), index=idx)


def test_discontinued_series_is_skipped_not_forward_filled():
    dead = _monthly(end="2024-01-01")
    with patch("flowmacro.data.sources.fred.fetch_series", return_value=dead):
        assert fv2._fetch_fred_weekly("BSCICP03CNM665S", start="2015-01-01").empty


def test_lagged_monthly_series_is_kept():
    with patch("flowmacro.data.sources.fred.fetch_series", return_value=_monthly()):
        assert not fv2._fetch_fred_weekly("UNRATE", start="2015-01-01").empty


def test_policy_forward_signal_is_populated_in_the_latest_week():
    fred = {"BAA10Y": _daily(seed=1), "T5YIE": _daily(seed=2), "DGS1": _daily(seed=3),
            "DFF": _daily(seed=4), "FEDFUNDS": _monthly()}

    def fake(series_id, start, end=None):
        return fred[series_id]

    with patch("flowmacro.data.sources.fred.fetch_series", side_effect=fake), \
         patch.object(fv2, "_fetch_yf_weekly", return_value=pd.Series(dtype=float)):
        df = fv2.build_macro_leading(start="2015-01-01")
    assert "china_pmi_pr" not in df
    assert pd.notna(df["policy_forward_signal_pr"].iloc[-1])
    assert df.index.max() >= TODAY - timedelta(days=7)
