"""Overfitting statistics for backtest reports (issue #12).

* deflated_sharpe — Bailey & López de Prado (2014), "The Deflated Sharpe
  Ratio": probability that the true Sharpe is > 0 after accounting for the
  number of configurations tried, their Sharpe dispersion, sample length,
  skew and kurtosis. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551
* pbo_cscv — Bailey, Borwein, López de Prado & Zhu, "The Probability of
  Backtest Overfitting", via Combinatorially Symmetric Cross-Validation:
  share of IS/OOS splits where the in-sample winner ranks below the OOS
  median. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253

All Sharpe ratios inside are per period (weekly), not annualised.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329


def expected_max_sharpe(sr_variance: float, n_trials: int) -> float:
    """E[max SR] of n_trials independent zero-skill trials (per-period units)."""
    if n_trials <= 1 or sr_variance <= 0:
        return 0.0
    n = float(n_trials)
    return math.sqrt(sr_variance) * (
        (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n) + EULER_GAMMA * norm.ppf(1 - 1 / (n * math.e))
    )


def probabilistic_sharpe(returns: pd.Series, sr_benchmark: float = 0.0) -> float:
    """P(true per-period SR > sr_benchmark) given sample length, skew and kurtosis."""
    r = pd.Series(returns).dropna()
    t = len(r)
    if t < 3 or r.std() == 0:
        return float("nan")
    sr = r.mean() / r.std()
    g3 = skew(r)
    g4 = kurtosis(r, fisher=False)  # non-excess
    denom = math.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return float(norm.cdf((sr - sr_benchmark) * math.sqrt(t - 1) / denom))


def deflated_sharpe(returns: pd.Series, trial_sharpes: list[float] | np.ndarray, n_trials: int | None = None) -> dict:
    """DSR for the chosen strategy's returns.

    trial_sharpes: per-period Sharpe of every configuration tried (for the
    variance). n_trials defaults to len(trial_sharpes); pass a larger
    cumulative count when earlier research rounds tried more.
    """
    srs = np.asarray([s for s in trial_sharpes if np.isfinite(s)], dtype=float)
    n = int(n_trials or len(srs))
    var = float(srs.var(ddof=1)) if len(srs) > 1 else 0.0
    sr0 = expected_max_sharpe(var, n)
    return {
        "dsr": probabilistic_sharpe(returns, sr0),
        "psr_vs_zero": probabilistic_sharpe(returns, 0.0),
        "sr0_per_period": sr0,
        "n_trials": n,
        "trial_sr_std_per_period": math.sqrt(var),
    }


def pbo_cscv(returns: pd.DataFrame, n_blocks: int = 16) -> dict:
    """Probability of Backtest Overfitting via CSCV.

    returns: T × N matrix (rows = periods, columns = configurations).
    Splits rows into n_blocks contiguous blocks; for every choice of half the
    blocks as in-sample, takes the IS-best column and records its OOS rank.
    """
    m = returns.dropna(how="any").to_numpy(dtype=float)
    t, n = m.shape
    if n < 2 or t < 2 * n_blocks:
        return {"pbo": float("nan"), "n_splits": 0, "n_configs": n}
    blocks = np.array_split(np.arange(t), n_blocks)
    s1 = np.stack([m[b].sum(axis=0) for b in blocks])          # per-block sums
    s2 = np.stack([(m[b] ** 2).sum(axis=0) for b in blocks])   # per-block sums of squares
    cnt = np.array([len(b) for b in blocks], dtype=float)

    def sharpe(idx):
        k = cnt[idx].sum()
        mu = s1[idx].sum(axis=0) / k
        var = s2[idx].sum(axis=0) / k - mu ** 2
        return mu / np.sqrt(np.maximum(var, 1e-18))

    logits, degr = [], []
    all_idx = set(range(n_blocks))
    for is_idx in itertools.combinations(range(n_blocks), n_blocks // 2):
        oos_idx = sorted(all_idx - set(is_idx))
        sr_is, sr_oos = sharpe(list(is_idx)), sharpe(oos_idx)
        best = int(np.argmax(sr_is))
        rank = (sr_oos < sr_oos[best]).sum() + 1          # 1 = worst … n = best
        w = rank / (n + 1)
        logits.append(math.log(w / (1 - w)))
        degr.append((sr_is[best], sr_oos[best]))
    logits = np.array(logits)
    is_best, oos_best = np.array(degr).T
    return {
        "pbo": float((logits <= 0).mean()),
        "n_splits": len(logits),
        "n_configs": n,
        "median_logit": float(np.median(logits)),
        "mean_is_best_sr_per_period": float(is_best.mean()),
        "mean_oos_of_is_best_sr_per_period": float(oos_best.mean()),
    }


def annual_turnover(turnover_per_period: pd.Series, periods_per_year: float = 52) -> float:
    """One-way turnover per year: ½ Σ|Δw| annualised."""
    t = turnover_per_period.dropna()
    return float(t.sum() / 2 / (len(t) / periods_per_year)) if len(t) else float("nan")


def annual_cost_pct(cost_per_period: pd.Series, periods_per_year: float = 52) -> float:
    c = cost_per_period.dropna()
    return float(c.sum() / (len(c) / periods_per_year) * 100) if len(c) else float("nan")
