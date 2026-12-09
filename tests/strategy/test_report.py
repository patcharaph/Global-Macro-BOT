"""Issue #12: the expectation box is generated from the results file."""
from flowmacro.strategy.report import expectation_markdown, load


def _report():
    m = lambda c, s, d, w=800: {"cagr_pct": c, "sharpe": s, "max_dd_pct": d, "hit_rate_pct": 55.0, "weeks": w}
    return {
        "generated": "2026-12-10", "config": "v1",
        "conventions": {"cost": "0.1% round-trip", "benchmark": "60/40 SPY/AGG",
                        "timing": "Thu→Fri", "data": "point-in-time", "holdout_start": "2026-06-12"},
        "pre_holdout": {"start": "2010-01-15", "end": "2026-06-05", "strategy": m(5.5, 0.8, 10.9),
                        "benchmark": m(9.6, 0.96, 21.3)},
        "holdout": {"start": "2026-06-12", "end": "2026-12-04", "strategy": m(-8.65, -1.0, 9.5, 26),
                    "benchmark": m(-1.2, -0.1, 6.7, 26)},
        "yearly_windows": [{"year": 2018, "return_pct": -6.4}, {"year": 2017, "return_pct": 20.0},
                           {"year": 2019, "return_pct": 12.6}],
        "overfitting": {"deflated_sharpe": {"dsr": 0.99}, "pbo": {"pbo": 0.09}, "cumulative_trials_logged": 216},
    }


def test_box_shows_actual_numbers_range_and_worst_year():
    md = expectation_markdown(_report())
    assert "2010-01-15 → 2026-06-05" in md
    assert "5.5%/ปี" in md and "9.6%/ปี" in md
    assert "-6.4% (2018)" in md
    assert "14%" not in md                       # no hard-coded expectation left
    assert "PBO 0.09" in md


def test_missing_report_returns_none(tmp_path):
    assert load(tmp_path / "nope.json") is None
