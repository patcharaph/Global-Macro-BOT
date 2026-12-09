"""Single source for the conventions every performance number uses (issue #12).

Paper trading, the ledger, the backtest, the proposal script and every
dashboard caption import these, so cost, benchmark and holdout can never
disagree between pages again.
"""
from __future__ import annotations

# Costs: 0.1% round-trip = 5 bps charged on each unit of weight bought or sold.
COST_PER_SIDE = 0.0005
COST_ROUND_TRIP = 2 * COST_PER_SIDE
COST_LABEL = "0.1% round-trip (5 bps per side) on turnover"

# One benchmark everywhere: 60/40 SPY/AGG, rebalanced at each weekly rebalance.
BENCHMARK_6040: dict[str, float] = {"SPY": 0.60, "AGG": 0.40}
BENCHMARK_LABEL = "60/40 SPY/AGG"

# V3 regime weights were fixed on 2026-06-11. Everything after that date is
# HOLDOUT: it may be used to measure, never to choose parameters.
HOLDOUT_START = "2026-06-12"


def turnover(held: dict[str, float] | None, new: dict[str, float] | None) -> float:
    """Σ|Δw| over non-cash assets (cash is the counterpart of every trade)."""
    if not held or not new:
        return 0.0
    assets = (set(held) | set(new)) - {"Cash"}
    return sum(abs(new.get(a, 0.0) - held.get(a, 0.0)) for a in assets)


def turnover_cost(held: dict[str, float] | None, new: dict[str, float] | None) -> float:
    """Fractional cost of moving from `held` to `new` weights (0 if either unknown)."""
    return COST_PER_SIDE * turnover(held, new)
