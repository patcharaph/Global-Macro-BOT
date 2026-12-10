"""ML graduation = B (ML blend) beats A out of sample; predictions must be out-of-sample."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import evaluate_ml_blend as ev  # noqa: E402
from flowmacro.regime import ml_graduation  # noqa: E402

REGIMES = ["GOLDILOCKS", "REFLATION", "STAGFLATION", "DEFLATION"]


def _xy(n=520, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2013-01-04", periods=n, freq="W-FRI")
    X = pd.DataFrame(rng.normal(size=(n, 10)), index=idx, columns=[f"f{i}" for i in range(10)])
    y = pd.Series([REGIMES[int(a > 0) + 2 * int(b > 0)] for a, b in zip(X.f0, X.f1)], index=idx)
    return X, y


def test_predictions_are_out_of_sample():
    X, y = _xy()
    p = ev.oos_predictions(X, y, {"n_estimators": 20, "max_depth": 2, "verbosity": 0})
    assert p.index.min() >= X.index.min() + pd.DateOffset(years=5)
    # each prediction's fold starts on or before it, and is one year long
    assert (p.index.year >= p["fold"]).all()
    assert set(p["regime"]) <= set(REGIMES) and p["confidence"].between(0, 100).all()
    # learnable toy problem -> clearly better than chance, so the wiring is right
    assert (p["regime"] == y.reindex(p.index)).mean() > 0.6


def _block(sa, sb, diff, t):
    m = lambda s: {"sharpe": s, "cagr_pct": 1, "max_dd_pct": 1, "hit_rate_pct": 50, "weeks": 100}
    return {"start": "2018-01-01", "end": "2026-06-01", "A_rule": m(sa), "B_ml_blend": m(sb),
            "benchmark_6040": m(0.8), "B_minus_A": {"mean_diff_pct_per_year": diff, "t_stat": t, "weeks": 100},
            "turnover_A": 1, "turnover_B": 1}


def test_verdict_rule():
    assert ev.verdict(_block(0.7, 0.8, 1.0, 2.5), _block(0.1, 0.2, 0.5, 1)) == "PASS"
    assert ev.verdict(_block(0.7, 0.8, 1.0, 1.5), _block(0.1, 0.2, 0.5, 1)) == "FAIL"   # not significant
    assert ev.verdict(_block(0.7, 0.66, -0.3, -0.7), _block(0.1, 0.2, 1.3, 1.5)) == "FAIL"
    assert ev.verdict(_block(0.7, 0.8, 1.0, 2.5), _block(0.1, 0.0, -0.5, -1)) == "FAIL"  # holdout worse
    assert ev.verdict({}, {}) == "NOT ENOUGH DATA"


def test_loader_and_missing_report(tmp_path):
    assert ml_graduation.load(tmp_path / "none.json") is None
    assert "evaluate_ml_blend" in ml_graduation.lines(None)[0]
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"verdict": "FAIL", "generated": "2026-12-10", "rule": "x", "oos_accuracy": 0.71,
                                "pre_holdout": _block(0.70, 0.66, -0.26, -0.71), "holdout": {}}), encoding="utf-8")
    g = ml_graduation.load(path)
    assert g["verdict"] == "FAIL" and g["pre"]["diff_pct_yr"] == -0.26
    assert any("B-A -0.26%/yr" in s for s in ml_graduation.lines(g))
