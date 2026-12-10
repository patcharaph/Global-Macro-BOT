"""Weekly results ledger: one row per (run_date, config_version) in strategy_weekly.

Each row records the target weights decided that Friday and what the PREVIOUS
row's weights earned since then (gross, turnover cost, net), the running
value, and the same period's SPY and 60/40 SPY/AGG benchmark returns.
(Column name bench_6040_return kept; it is SPY/AGG from issue #12 on.)
Live and shadow configs go through the same code, so they compare fairly.
"""
from __future__ import annotations

from datetime import date
from typing import Callable

from loguru import logger

from flowmacro.portfolio.conventions import BENCHMARK_6040, turnover_cost

TABLE = "strategy_weekly"
START_VALUE = 100.0
BENCHMARKS: dict[str, dict[str, float]] = {
    "bench_spy_return": {"SPY": 1.0},
    "bench_6040_return": BENCHMARK_6040,
}

PriceFn = Callable[[str, date], "float | None"]


def weighted_return(weights: dict[str, float], p0: date, p1: date, price_on: PriceFn) -> float:
    """Σ w_i × (P_i(p1)/P_i(p0) − 1); Cash and assets without prices earn 0."""
    total = 0.0
    for asset, w in weights.items():
        if asset == "Cash" or not w:
            continue
        a, b = price_on(asset, p0), price_on(asset, p1)
        if a and b and a > 0:
            total += w * (b / a - 1)
        else:
            logger.warning(f"ledger: missing price for {asset} {p0}→{p1} — 0% return")
    return total


def build_row(
    config_version: str,
    role: str,
    run_date: date,
    regime: str,
    regime_prob: float,
    target: dict[str, float],
    prev: dict | None,
    price_on: PriceFn,
) -> dict:
    """Pure: compute this week's ledger row from last week's row for the same config."""
    row = {
        "run_date": str(run_date),
        "config_version": config_version,
        "role": role,
        "regime": regime,
        "regime_prob": round(float(regime_prob), 2),
        "weights": {k: round(float(v), 6) for k, v in target.items()},
        "gross_return": None, "cost": None, "net_return": None,
        "bench_spy_return": None, "bench_6040_return": None,
        "value": START_VALUE,
    }
    if not prev:
        return row
    d0 = date.fromisoformat(str(prev["run_date"])[:10])
    held = prev["weights"] or {}
    gross = weighted_return(held, d0, run_date, price_on)
    cost = turnover_cost(held, target)
    net = (1 + gross) * (1 - cost) - 1
    row.update(
        gross_return=round(gross, 6), cost=round(cost, 6), net_return=round(net, 6),
        value=round(float(prev["value"]) * (1 + net), 4),
        **{k: round(weighted_return(w, d0, run_date, price_on), 6) for k, w in BENCHMARKS.items()},
    )
    return row


# ── Supabase I/O ──────────────────────────────────────────────────────────────

def read_rows(config_version: str | None = None) -> list[dict]:
    from flowmacro.data.store import _client
    q = _client().table(TABLE).select("*").order("run_date")
    if config_version:
        q = q.eq("config_version", config_version)
    return q.execute().data or []


def last_row_before(config_version: str, run_date: date) -> dict | None:
    from flowmacro.data.store import _client
    rows = (
        _client().table(TABLE).select("*")
        .eq("config_version", config_version).lt("run_date", str(run_date))
        .order("run_date", desc=True).limit(1).execute().data
    )
    return rows[0] if rows else None


def record(
    config_version: str, role: str, run_date: date, regime: str, regime_prob: float,
    target: dict[str, float], price_on: PriceFn,
) -> dict:
    from flowmacro.data.store import _client, _with_retry
    prev = last_row_before(config_version, run_date)
    row = build_row(config_version, role, run_date, regime, regime_prob, target, prev, price_on)
    _with_retry(
        lambda: _client().table(TABLE).upsert(row, on_conflict="run_date,config_version").execute(),
        label=f"Supabase {TABLE}",
    )
    return row


def drawdown_from_values(values: list[float]) -> float:
    """Drawdown of the last value from the lifetime peak (0 if no history)."""
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return 0.0
    return max(0.0, 1.0 - vals[-1] / max(vals))


def config_drawdown(config_version: str, read: Callable[[str], list[dict]] | None = None) -> float:
    """This config's drawdown from its lifetime high, from its own ledger rows (issue #10)."""
    rows = (read or read_rows)(config_version)
    return drawdown_from_values([r.get("value") for r in rows])
