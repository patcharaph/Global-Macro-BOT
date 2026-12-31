"""Issue #6: public JSON snapshot with per-source as-of dates."""
import json
from datetime import date, datetime

import pandas as pd

from flowmacro.export.snapshot import BANGKOK, build_snapshot, tracked_series, write_snapshot
from flowmacro.regime.indicators import INDICATORS, max_age_days

TODAY = date(2026, 12, 11)
RUN = pd.Timestamp("2026-12-11")


def _store(overrides: dict[str, pd.Series]):
    def read(sid, start):
        if sid in overrides:
            return overrides[sid]
        # Everything fresh by default. Two weeks of history: with a release lag,
        # an observation dated today is not published yet.
        return pd.Series([1.0, 1.0], index=[RUN - pd.Timedelta(days=7), RUN])
    return read


def _snap(overrides):
    return build_snapshot(_store(overrides), TODAY, "weekly",
                          generated_at=datetime(2026, 12, 11, 8, 30, tzinfo=BANGKOK))


def test_recommendation_uses_canonical_label_and_post_filter_weights():
    snap = _snap({
        "regime_code": pd.Series([2.0], index=[RUN]),
        "regime_confidence": pd.Series([61.1], index=[RUN]),
        "regime_v2_code": pd.Series([2.0], index=[RUN]),
        "regime_v2_distance": pd.Series([31.5], index=[RUN]),
        "blend_weight_spy": pd.Series([0.3], index=[RUN]),
        "blend_weight_gld": pd.Series([0.1], index=[RUN]),
        # stale weight from an older run must not leak into this run's weights
        "blend_weight_tlt": pd.Series([0.2], index=[pd.Timestamp("2026-12-04")]),
    })
    rec = snap["recommendation"]
    assert rec["run_date"] == "2026-12-11"
    assert rec["regime"] == "REFLATION"
    assert rec["v3_dominant_prob_pct"] == 61.1
    assert rec["v2_distance"] == 31.5
    assert "TLT" not in rec["weights_after_filters"]
    assert rec["weights_after_filters"]["SPY"] == 0.3


def test_freshness_flags_each_series_by_its_own_threshold():
    snap = _snap({
        "spy_200ma": pd.Series([1.0], index=[pd.Timestamp("2026-11-20")]),          # 21d > 7d
        "SPY": pd.Series([1.0], index=[pd.Timestamp("2026-12-07")]),                # 4d > 3d
        "UNRATE": pd.Series(dtype=float),                                           # missing
    })
    fr = snap["data_freshness"]
    assert fr["series"]["spy_200ma"] == {
        "source": "yfinance (derived)", "as_of": "2026-11-20", "published": "2026-11-20",
        "age_days": 21, "max_age_days": 7, "fresh": False,
    }
    assert fr["series"]["UNRATE"]["as_of"] is None
    assert set(fr["stale"]) == {"spy_200ma", "SPY", "UNRATE"}
    assert fr["total"] == len(tracked_series())
    assert fr["score_pct"] == round(100 * (fr["total"] - 3) / fr["total"], 1)


def _ts(day):
    return pd.Series([1.0], index=[pd.Timestamp(day)])


def test_indicator_age_counts_from_publication_not_observation():
    # Real dates from 2026-12-13: all were flagged stale by observation date.
    snap = _snap({
        "A191RL1Q225SBEA": _ts("2026-07-01"), "pit_A191RL1Q225SBEA": _ts("2026-10-29"),
        "IPMAN": _ts("2026-10-01"), "pit_IPMAN": _ts("2026-11-17"),
        "cot_gold_netoi": _ts("2026-12-01"),     # no vintages: Tuesday as-of + 3d
    })
    s = snap["data_freshness"]["series"]
    assert (s["A191RL1Q225SBEA"]["as_of"], s["A191RL1Q225SBEA"]["published"]) == ("2026-07-01", "2026-10-29")
    assert s["A191RL1Q225SBEA"]["age_days"] == 43
    assert s["IPMAN"]["age_days"] == 24
    assert s["cot_gold_netoi"]["published"] == "2026-12-04"
    assert snap["data_freshness"]["stale"] == []


def test_overdue_publication_is_still_stale():
    snap = _snap({"IPMAN": _ts("2026-09-01"), "pit_IPMAN": _ts("2026-10-16")})   # 56d > 45d
    assert snap["data_freshness"]["stale"] == ["IPMAN"]


def test_every_indicator_has_the_scoring_rule_limit():
    series = _snap({})["data_freshness"]["series"]
    for ind in INDICATORS:
        assert series[ind.series_id]["max_age_days"] == max_age_days(ind.series_id)


def test_read_errors_mark_series_missing_instead_of_failing():
    def read(sid, start):
        raise ConnectionError("dns")
    snap = build_snapshot(read, TODAY, "daily")
    assert snap["data_freshness"]["fresh"] == 0
    assert snap["recommendation"]["regime"] is None


def test_written_file_is_valid_json_without_secrets(tmp_path):
    path = write_snapshot(_snap({}), tmp_path / "public" / "latest.json")
    text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["generated_at"].startswith("2026-12-11T08:30:00+07:00")
    for banned in ("key", "token", "password", "secret"):
        assert banned not in text.lower()
