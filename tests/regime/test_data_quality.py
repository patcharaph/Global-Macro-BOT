"""Issue #23: one Data Quality rule (publication age vs MAX_AGE_DAYS), missing counted."""
from datetime import date

import pandas as pd

from flowmacro.regime import data_quality as dq
from flowmacro.regime.indicators import INDICATORS

ASOF = date(2026, 12, 10)


def _reader(overrides):
    """Every indicator published 2 days ago, unless overridden (None = no data)."""
    def read(sid):
        pub = overrides.get(sid, pd.Timestamp(ASOF) - pd.Timedelta(days=2))
        if pub is None:
            return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        return pd.Series([1.0, 2.0], index=[pub - pd.Timedelta(days=30), pub])
    return read


def test_missing_series_counts_against_completeness_not_skipped():
    rows = dq.indicator_rows(_reader({"cot_crude_netoi": None}), ASOF)
    assert len(rows) == len(INDICATORS)
    s = dq.summary(rows)
    assert s["missing"] == 1 and s["present"] == len(INDICATORS) - 1
    assert s["fresh"] == len(INDICATORS) - 1 and s["freshness_pct"] == 100.0
    assert s["in_score_pct"] < 100.0


def test_monthly_series_judged_by_publication_not_data_date():
    # IPMAN for October published 2026-11-17: data date is ~70 days old but it is current
    rows = dq.indicator_rows(_reader({"IPMAN": pd.Timestamp("2026-11-17")}), ASOF)
    ip = next(r for r in rows if r["series_id"] == "IPMAN")
    assert ip["status"] == dq.FRESH


def test_old_publication_is_stale_and_matches_the_score_rule():
    rows = dq.indicator_rows(_reader({"spy_200ma": pd.Timestamp("2026-06-05")}), ASOF)
    spy = next(r for r in rows if r["series_id"] == "spy_200ma")
    assert spy["status"] == dq.STALE
    level, text = dq.headline(dq.summary(rows))
    assert f"{len(INDICATORS) - 1}/{len(INDICATORS)}" in text and "1 เก่าเกิน" in text
    t = dq.table(rows)
    assert t.iloc[0]["Series"] == "spy_200ma"          # worst first
