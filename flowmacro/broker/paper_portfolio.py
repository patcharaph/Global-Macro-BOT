"""
Persistent paper portfolio for Phase 3 paper trading validation.

State stored in Supabase raw_series:
  paper_total_value  — weekly portfolio total value (USD)

Each weekly run:
  1. Read last stored value from Supabase
  2. Compute week-over-week return with the weights that were actually held
     over the week: last run's final (post momentum / vol-filter) weights,
     never this week's freshly computed ones — that would be look-ahead
  3. Deduct transaction costs on the turnover into this week's new weights
  4. Store updated portfolio value
  5. Return summary string for inclusion in weekly email
"""

from datetime import date, timedelta
import pandas as pd
from loguru import logger

from flowmacro.data.store import read_series, upsert_series
from flowmacro.portfolio.allocator import get_weights, REGIME_WEIGHTS, compute_blended_weights
from flowmacro.portfolio.conventions import COST_PER_SIDE, turnover_cost  # noqa: F401 (re-export)

_VALUE_SERIES   = "paper_total_value"
_VALUE_SERIES_B = "paper_total_value_b"
_INITIAL_CASH   = 3_000.0  # USD — Portfolio A
_INITIAL_CASH_B = 3_000.0  # USD — Portfolio B (same start for fair comparison)
# Costs live in flowmacro.portfolio.conventions (one definition for every page)
_COST_PER_SIDE  = COST_PER_SIDE
_REGIME_CODE  = {
    1: "GOLDILOCKS", 2: "REFLATION",
    3: "STAGFLATION", 4: "DEFLATION", 0: "TRANSITIONING",
}


def _all_regime_tickers() -> list[str]:
    tickers: set[str] = set()
    for weights in REGIME_WEIGHTS.values():
        tickers.update(weights.keys())
    return list(tickers)


def _price_on(ticker: str, on: date) -> float | None:
    """Most recent price on or before `on` from Supabase (10-day lookback)."""
    try:
        s = read_series(ticker, start=str(on - timedelta(days=10)), end=str(on))
        if s.empty:
            return None
        return float(s.dropna().iloc[-1])
    except Exception:
        return None


def _blend_weight_sid(ticker: str) -> str:
    return f"blend_weight_{ticker.lower().replace('-', '_')}"


def _last_final_weights_from_supabase(on: date) -> dict[str, float] | None:
    """Final (post-filter) Portfolio A weights the weekly job stored on `on`.

    These blend_weight_* rows are exactly what the email/dashboard showed as
    the recommendation that week. Returns None if none were stored that day.
    """
    out: dict[str, float] = {}
    try:
        for ticker in _all_regime_tickers():
            s = read_series(_blend_weight_sid(ticker), start=str(on), end=str(on)).dropna()
            if not s.empty:
                out[ticker] = float(s.iloc[-1])
    except Exception as exc:
        logger.warning(f"Paper portfolio: could not read stored weights for {on}: {exc}")
        return None
    return out or None


def _last_regime_from_supabase(on: date) -> str:
    try:
        s = read_series("regime_code", start=str(on), end=str(on))
        if s.empty:
            return "TRANSITIONING"
        return _REGIME_CODE.get(int(s.dropna().iloc[-1]), "TRANSITIONING")
    except Exception:
        return "TRANSITIONING"


def _last_probs_from_supabase(on: date) -> dict[str, float] | None:
    """Read V3 softmax probabilities stored on `on`. Returns None if unavailable."""
    _REGIME_PROB_SERIES = {
        "GOLDILOCKS": "regime_prob_goldilocks",
        "REFLATION":  "regime_prob_reflation",
        "STAGFLATION": "regime_prob_stagflation",
        "DEFLATION":  "regime_prob_deflation",
    }
    try:
        probs: dict[str, float] = {}
        window_start = str(on - timedelta(days=1))
        window_end   = str(on)
        for regime, series_id in _REGIME_PROB_SERIES.items():
            s = read_series(series_id, start=window_start, end=window_end)
            if s.empty:
                return None
            probs[regime] = float(s.dropna().iloc[-1])
        return probs if len(probs) == 4 else None
    except Exception:
        return None


def update(
    current_regime: str,
    today: date,
    new_weights: dict[str, float] | None = None,
) -> str:
    """Update the paper portfolio for today's run; return the text summary.

    See update_result() for the structured version the weekly email uses.
    """
    return format_summary(update_result(current_regime, today, new_weights))


def update_result(
    current_regime: str,
    today: date,
    new_weights: dict[str, float] | None = None,
) -> dict | None:
    """
    Update paper portfolio for today's weekly run.

    new_weights: this week's final recommended weights (what the portfolio
    rebalances into now). Used only for the turnover cost; they earn returns
    from next week on.
    Returns {"status": "initialised" | "updated" | "skipped", ...}, or None if
    the state could not be read. "updated" carries value, week/total %, cost,
    per-asset returns (None = no price, issue #13), the 60/40 and core mix
    over the same week and since start, and the max drawdown.
    """
    # ── Read last stored state ────────────────────────────────────────────────
    try:
        value_series = read_series(_VALUE_SERIES, start="2020-01-01")
    except Exception as exc:
        logger.warning(f"Paper portfolio: could not read state: {exc}")
        return None

    # ── First run: initialise ─────────────────────────────────────────────────
    if value_series.empty:
        logger.info(f"Paper portfolio: initialising at ${_INITIAL_CASH:,.0f}")
        upsert_series(_VALUE_SERIES, pd.Series(
            [_INITIAL_CASH], index=[pd.Timestamp(today)]
        ))
        return {"status": "initialised", "value": _INITIAL_CASH, "regime": current_regime}

    last_date  = value_series.last_valid_index()
    last_value = float(value_series.loc[last_date])

    if (today - last_date.date()).days < 1:
        logger.info("Paper portfolio: already updated today — skipping")
        return {"status": "skipped"}

    # ── Compute return: last week's held weights × actual price moves ────────
    last_regime = _last_regime_from_supabase(last_date.date())
    weights = _last_final_weights_from_supabase(last_date.date())
    if weights is None:
        # Pre-fix history has no stored final weights for that date: fall back
        # to recomputing from stored softmax probs, then to hard regime weights.
        last_probs = _last_probs_from_supabase(last_date.date())
        if last_probs is not None:
            weights = compute_blended_weights(last_probs)
        else:
            weights = get_weights(last_regime, _all_regime_tickers())
        logger.warning("Paper portfolio: no stored final weights for last run — using fallback weights")

    portfolio_return = 0.0
    ticker_returns: dict[str, float | None] = {}

    for ticker, w in weights.items():
        if ticker.upper() == "CASH" or not w:
            continue
        p0 = _price_on(ticker, last_date.date())
        p1 = _price_on(ticker, today)
        if p0 and p1 and p0 > 0:
            r = (p1 / p0) - 1
            portfolio_return += w * r
            ticker_returns[ticker] = round(r * 100, 2)
        else:
            ticker_returns[ticker] = None
            logger.warning(f"Paper portfolio: missing price for {ticker} — treating as 0% return")

    cost      = turnover_cost(weights, new_weights)
    new_value = last_value * (1 + portfolio_return) * (1 - cost)
    week_pct  = (new_value / last_value - 1) * 100
    total_pct = (new_value / _INITIAL_CASH - 1) * 100

    logger.info(
        f"Paper portfolio: {last_regime} → {current_regime}  "
        f"week={week_pct:+.2f}%  total={total_pct:+.2f}%  value=${new_value:,.2f}"
    )

    upsert_series(_VALUE_SERIES, pd.Series([new_value], index=[pd.Timestamp(today)]))

    values = pd.concat([value_series.dropna(), pd.Series([new_value], index=[pd.Timestamp(today)])])
    values = values[~values.index.duplicated(keep="last")].sort_index()
    start_date = values.index[0].date()
    return {
        "status": "updated",
        "value": new_value,
        "week_pnl": new_value - last_value,
        "week_pct": week_pct,
        "total_pct": total_pct,
        "cost_pct": cost * 100,
        "regime_held": last_regime,
        "regime_now": current_regime,
        "held_weights": weights,
        "asset_returns": ticker_returns,
        "since": str(start_date),
        "max_dd_pct": float((1 - values / values.cummax()).max() * 100),
        **_comparison_returns(last_date.date(), start_date, today),
    }


def _comparison_returns(last: date, start: date, today: date) -> dict[str, float | None]:
    """60/40 and the strategic core mix over this week and since the paper start
    (buy-and-hold weights over the span; None when a price is missing)."""
    from flowmacro.portfolio.conventions import BENCHMARK_6040
    from flowmacro.portfolio.core_tilt import DEFAULT_CORE

    def ret(weights: dict[str, float], d0: date, d1: date) -> float | None:
        total = 0.0
        for a, w in weights.items():
            p0, p1 = _price_on(a, d0), _price_on(a, d1)
            if not (p0 and p1 and p0 > 0):
                return None
            total += w * (p1 / p0 - 1)
        return round(total * 100, 2)

    return {
        "bench_week_pct": ret(BENCHMARK_6040, last, today),
        "bench_total_pct": ret(BENCHMARK_6040, start, today),
        "core_week_pct": ret(DEFAULT_CORE, last, today),
        "core_total_pct": ret(DEFAULT_CORE, start, today),
    }


def format_summary(res: dict | None) -> str:
    """Plain-text summary (legacy email block, logs)."""
    if not res or res["status"] == "skipped":
        return ""
    if res["status"] == "initialised":
        return (
            f"Paper Portfolio (INITIALISED)\n"
            f"  Start value:  ${_INITIAL_CASH:,.2f}\n"
            f"  Regime today: {res['regime']}\n"
            f"  P&L tracking begins next week"
        )
    pos_lines = (
        "\n".join(f"    {t}: " + ("no price" if r is None else f"{r:+.2f}%")
                  for t, r in sorted(res["asset_returns"].items()))
        or "    (100% cash — TRANSITIONING)"
    )
    return (
        f"Paper Portfolio\n"
        f"  Value:       ${res['value']:,.2f}  (total {res['total_pct']:+.2f}% since start)\n"
        f"  Week P&L:    ${res['week_pnl']:+,.2f}  ({res['week_pct']:+.2f}%, after {res['cost_pct']:.3f}% rebalance cost)\n"
        f"  Regime held: {res['regime_held']}  →  now: {res['regime_now']}\n"
        f"  Returns this week:\n{pos_lines}"
    )


def compute_virtual_b_value(
    held_weights: dict[str, float] | None,
    today: date,
    new_weights: dict[str, float] | None = None,
) -> float:
    """Compute and persist Portfolio B (ML-blend) virtual value for today.

    held_weights: Portfolio B's final weights from the PREVIOUS run — the
    positions actually held over the week. Passing this week's weights here
    would credit B with returns earned before the signal existed.
    new_weights: this week's weights, used only for the turnover cost.

    Reuses _price_on() from this module — same price source as Portfolio A.
    First run: initialise at _INITIAL_CASH_B and return that value.
    Subsequent runs: last_value × (1 + Σ held_i × return_i) × (1 − cost).
    Same-day guard: if already updated today, return current value unchanged.
    """
    try:
        value_series = read_series(_VALUE_SERIES_B, start="2020-01-01")
    except Exception as exc:
        logger.warning(f"Portfolio B: could not read state: {exc}")
        return _INITIAL_CASH_B

    if value_series.empty:
        logger.info(f"Portfolio B: initialising at ${_INITIAL_CASH_B:,.0f}")
        upsert_series(_VALUE_SERIES_B, pd.Series(
            [_INITIAL_CASH_B], index=[pd.Timestamp(today)]
        ))
        return _INITIAL_CASH_B

    last_date  = value_series.last_valid_index()
    last_value = float(value_series.loc[last_date])

    if (today - last_date.date()).days < 1:
        logger.info("Portfolio B: already updated today — skipping")
        return last_value

    if not held_weights:
        logger.warning("Portfolio B: no previous weights recorded — treating last week as cash")
        held_weights = {}

    portfolio_return = 0.0
    for ticker, w in held_weights.items():
        if ticker == "Cash":
            continue
        p0 = _price_on(ticker, last_date.date())
        p1 = _price_on(ticker, today)
        if p0 and p1 and p0 > 0:
            portfolio_return += w * ((p1 / p0) - 1)
        else:
            logger.warning(f"Portfolio B: missing price for {ticker} — treating as 0% return")

    cost       = turnover_cost(held_weights, new_weights)
    new_value  = last_value * (1 + portfolio_return) * (1 - cost)
    total_pct  = (new_value / _INITIAL_CASH_B - 1) * 100

    upsert_series(_VALUE_SERIES_B, pd.Series([new_value], index=[pd.Timestamp(today)]))
    logger.info(
        f"Portfolio B: week={portfolio_return*100:+.2f}%  "
        f"total={total_pct:+.2f}%  value=${new_value:,.2f}"
    )
    return new_value
