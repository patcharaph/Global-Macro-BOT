"""Issue #24: the current allocation is one week's weights, never a mix of weeks."""
from unittest.mock import patch

import pandas as pd

from flowmacro.data import store

W1, W2 = pd.Timestamp("2026-11-27"), pd.Timestamp("2026-12-04")


def _reader(rows):
    def read(series_id, start, end=None):
        s = rows.get(series_id, pd.Series(dtype=float, index=pd.DatetimeIndex([])))
        return s.rename(series_id)
    return read


def test_asset_missing_from_latest_run_is_not_carried_over():
    rows = {
        "blend_weight_spy": pd.Series([0.20, 0.25], index=[W1, W2]),
        "blend_weight_eem": pd.Series([0.10], index=[W1]),          # dropped by the filter on W2
        "blend_weight_cash": pd.Series([0.30, 0.35], index=[W1, W2]),
    }
    with patch.object(store, "read_series", _reader(rows)):
        w = store.read_latest_blend_weights(["SPY", "EEM", "Cash"])
    assert w == {"SPY": 0.25, "Cash": 0.35}


def test_zero_rows_mean_not_held():
    rows = {"blend_weight_spy": pd.Series([0.2, 0.3], index=[W1, W2]),
            "blend_weight_eem": pd.Series([0.1, 0.0], index=[W1, W2])}
    with patch.object(store, "read_series", _reader(rows)):
        assert store.read_latest_blend_weights(["SPY", "EEM"]) == {"SPY": 0.3, "EEM": 0.0}


def test_nothing_stored():
    with patch.object(store, "read_series", _reader({})):
        assert store.read_latest_blend_weights(["SPY"]) == {}
