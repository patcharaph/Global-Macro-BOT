"""Issue #9: strategic core + confidence-scaled tactical tilt."""
from dataclasses import replace

import pytest

from flowmacro.portfolio.core_tilt import DEFAULT_CORE, confidence, core_tilt_weights, regime_blend
from flowmacro.regime.probabilities import compute_regime_probabilities
from flowmacro.strategy import config as sc

EQUAL = {"GOLDILOCKS": 0.25, "REFLATION": 0.25, "STAGFLATION": 0.25, "DEFLATION": 0.25}
SURE = {"GOLDILOCKS": 0.97, "REFLATION": 0.01, "STAGFLATION": 0.01, "DEFLATION": 0.01}


@pytest.mark.parametrize("method", ["margin", "entropy"])
def test_confidence_zero_when_equal_and_high_when_sure(method):
    assert confidence(EQUAL, method) == pytest.approx(0.0)
    assert confidence(SURE, method) > 0.8


@pytest.mark.parametrize("cash", [0.0, 0.10, 0.20])
def test_equal_probabilities_give_core_plus_cash_rule(cash):
    """Acceptance: equal probabilities → portfolio = core (+ cash by rule)."""
    w, info = core_tilt_weights(EQUAL, low_conf_cash=cash)
    assert info["confidence"] == pytest.approx(0.0)
    assert info["tilt"] == {}
    for a, cw in DEFAULT_CORE.items():
        assert w[a] == pytest.approx(cw * (1 - cash))
    assert sum(w.values()) == pytest.approx(0.80 * (1 - cash))


def test_tilt_moves_toward_regime_basket_within_caps():
    w, info = core_tilt_weights(SURE, tilt_scale=0.5, tilt_cap=0.07, tilt_budget=0.30, low_conf_cash=0.0)
    blend = regime_blend(SURE)
    for a, t in info["tilt"].items():
        assert abs(t) <= 0.07 + 1e-12
        # the tilt points the same way as (regime view − core)
        assert t * (blend.get(a, 0) - DEFAULT_CORE.get(a, 0)) >= 0
    assert sum(abs(t) for t in info["tilt"].values()) <= 0.30 + 1e-9
    assert w["QQQ"] > 0 and w["TLT"] < DEFAULT_CORE["TLT"]   # Goldilocks view: more growth, less duration
    assert min(w.values()) >= 0


def test_low_confidence_raises_cash():
    lo, _ = core_tilt_weights(compute_regime_probabilities(52, 50), low_conf_cash=0.2)
    hi, _ = core_tilt_weights(compute_regime_probabilities(85, 15), low_conf_cash=0.2)
    assert sum(lo.values()) < sum(hi.values())


def test_config_wiring_and_validation():
    v1 = sc.load("v1")
    assert v1.structure == "blend" and sc.explain(v1, EQUAL) is None
    v2 = replace(v1, version="t", structure="core_tilt")
    v2.validate()
    assert sc.explain(v2, EQUAL)["confidence"] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        replace(v2, tilt_scale=0.9).validate()
    # equal probs through the full apply_config (no price filters) = core + cash
    w = sc.apply_config(v2, EQUAL, None)
    assert w == pytest.approx({a: x * (1 - v2.low_conf_cash) for a, x in DEFAULT_CORE.items()})


def test_email_breakdown_lists_core_tilt_and_confidence():
    from flowmacro.portfolio.core_tilt import format_breakdown
    _, info = core_tilt_weights(SURE, low_conf_cash=0.1)
    text = format_breakdown(info, "v2", "(shadow, paper only)")
    assert "config v2 (shadow, paper only)" in text
    assert "Confidence (margin): 96%" in text
    assert "SPY" in text and "Core" in text and "Tilt" in text
