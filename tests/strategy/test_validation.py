"""Issue #12: DSR / PBO behave as the papers describe."""
import numpy as np
import pandas as pd
import pytest

from flowmacro.strategy.validation import (
    annual_turnover, deflated_sharpe, expected_max_sharpe, pbo_cscv, probabilistic_sharpe,
)


def test_expected_max_sharpe_grows_with_trials():
    assert expected_max_sharpe(0.01, 1) == 0.0
    assert expected_max_sharpe(0.01, 10) < expected_max_sharpe(0.01, 1000)


def test_more_trials_deflate_the_same_track_record():
    r = pd.Series(np.random.default_rng(0).normal(0.002, 0.01, 520))
    trials = np.random.default_rng(1).normal(0.05, 0.05, 200)
    few = deflated_sharpe(r, trials, n_trials=5)["dsr"]
    many = deflated_sharpe(r, trials, n_trials=5000)["dsr"]
    assert 0 <= many < few <= 1
    assert probabilistic_sharpe(r) > 0.9   # clearly positive drift


def test_pbo_high_for_pure_noise_low_for_real_edge():
    rng = np.random.default_rng(2)
    noise = pd.DataFrame(rng.normal(0, 0.01, (480, 30)))
    assert pbo_cscv(noise, n_blocks=8)["pbo"] > 0.3

    edge = noise.copy()
    edge[0] += 0.004          # one config genuinely better in every period
    assert pbo_cscv(edge, n_blocks=8)["pbo"] < 0.05


def test_annual_turnover_is_one_way():
    # Σ|Δw| = 0.2 every week → one-way 0.1/week → 5.2/yr
    assert annual_turnover(pd.Series([0.2] * 52)) == pytest.approx(5.2)
