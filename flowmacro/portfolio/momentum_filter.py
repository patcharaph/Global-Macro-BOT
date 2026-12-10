"""Per-asset trend overlays (issue #10). Freed weight goes to Cash.

* "dual"     — the original rule: cut 50% when BOTH the 13-week and 26-week
               returns are below `threshold`.
* "sma10m"   — Faber (2007): out (100% → Cash) when the weekly close is below
               its 10-month (43-week) simple moving average.
* "tsmom12m" — Moskowitz, Ooi & Pedersen (2012): out when the 12-month
               (52-week) return is negative.

price_history: weekly closes, last row = the decision week. An N-week return
is P[-1] / P[-1-N] − 1, i.e. it needs N+1 closes. (Before issue #10 the dual
rule used P[-N], a 12-/25-week return — the off-by-one in review item L3.)
"""
import pandas as pd
from loguru import logger

OVERLAYS = ("dual", "sma10m", "tsmom12m")
SMA_WEEKS = 43      # ≈ 10 months of weekly closes
TSMOM_WEEKS = 52
# weekly closes an overlay needs — config.PRICE_LOOKBACK_WEEKS must cover it
WEEKS_NEEDED = {"dual": 27, "sma10m": SMA_WEEKS, "tsmom12m": TSMOM_WEEKS + 1}


def n_week_return(prices: pd.Series, n: int) -> float | None:
    """Return over the last n weeks (needs n+1 closes), or None if too short."""
    prices = prices.dropna()
    if len(prices) < n + 1:
        return None
    return float(prices.iloc[-1] / prices.iloc[-1 - n] - 1)


def _cut(weights: dict[str, float], cuts: dict[str, float]) -> dict[str, float]:
    out = weights.copy()
    freed = 0.0
    for asset, frac in cuts.items():
        c = out[asset] * frac
        out[asset] -= c
        freed += c
    out["Cash"] = out.get("Cash", 0.0) + freed
    return out


def apply_momentum_filter(
    weights: dict[str, float],
    price_history: pd.DataFrame,
    window_fast: int = 13,
    window_slow: int = 26,
    threshold: float = -0.05,
) -> dict[str, float]:
    """Cut weight 50% when both 13W and 26W returns are below threshold."""
    cuts = {}
    for asset in weights:
        if asset == "Cash" or asset not in price_history.columns:
            continue
        fast = n_week_return(price_history[asset], window_fast)
        slow = n_week_return(price_history[asset], window_slow)
        if fast is None or slow is None:
            continue
        if fast < threshold and slow < threshold:
            cuts[asset] = 0.50
            logger.info(f"momentum_filter cut {asset}: {window_fast}W={fast:.2%} {window_slow}W={slow:.2%}")
    return _cut(weights, cuts)


def apply_trend_overlay(
    weights: dict[str, float],
    price_history: pd.DataFrame,
    method: str = "dual",
    threshold: float = -0.05,
) -> dict[str, float]:
    if method == "dual":
        return apply_momentum_filter(weights, price_history, threshold=threshold)
    if method not in OVERLAYS:
        raise ValueError(f"unknown trend overlay {method!r}")
    cuts = {}
    for asset in weights:
        if asset == "Cash" or asset not in price_history.columns:
            continue
        p = price_history[asset].dropna()
        if method == "sma10m":
            if len(p) < SMA_WEEKS:
                continue
            off = p.iloc[-1] < p.iloc[-SMA_WEEKS:].mean()
        else:
            r = n_week_return(p, TSMOM_WEEKS)
            if r is None:
                continue
            off = r < 0
        if off:
            cuts[asset] = 1.0
            logger.info(f"trend_overlay[{method}] out: {asset}")
    return _cut(weights, cuts)
