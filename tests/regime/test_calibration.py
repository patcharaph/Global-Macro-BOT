"""Issue #11: calibration script maths and the calibrated tau the email uses."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "calibrate_regime", Path(__file__).resolve().parents[2] / "scripts" / "calibrate_regime.py")
cal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cal)


def test_quadrant_matches_centroids():
    assert cal.quadrant(80, 20) == "GOLDILOCKS"
    assert cal.quadrant(80, 80) == "REFLATION"
    assert cal.quadrant(20, 80) == "STAGFLATION"
    assert cal.quadrant(20, 20) == "DEFLATION"


def test_forward_truth_uses_next_weeks_only():
    idx = pd.date_range("2026-01-01", periods=6, freq="W-THU")
    ex = pd.DataFrame({"growth_score": [80, 80, 20, 20, 20, 20], "inflation_score": 20.0}, index=idx)
    y = cal.truth(ex, 2)
    assert y.loc[idx[0]] == "GOLDILOCKS"    # mean of weeks 1–2: 50 → growth ≥ 50
    assert y.loc[idx[1]] == "DEFLATION"     # weeks 2–3
    assert idx[-1] not in y.index           # no future → no label


def test_brier_bounds():
    idx = pd.date_range("2026-01-01", periods=2, freq="W-THU")
    y = pd.Series(["GOLDILOCKS", "DEFLATION"], index=idx)
    perfect = pd.DataFrame([[1, 0, 0, 0], [0, 0, 0, 1]], index=idx, columns=cal.REGIMES, dtype=float)
    flat = pd.DataFrame(0.25, index=idx, columns=cal.REGIMES)
    assert cal.evaluate(perfect, y)["brier"] == pytest.approx(0.0)
    assert cal.evaluate(flat, y)["brier"] == pytest.approx(0.75)


def test_calibrated_tau_reads_report(tmp_path):
    from flowmacro.regime.probabilities import calibrated_tau
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"chosen": {"tau": 3.5, "span": 0}}))
    assert calibrated_tau(p) == 3.5
    assert calibrated_tau(tmp_path / "missing.json") is None
