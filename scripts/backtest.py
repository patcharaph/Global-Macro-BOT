"""
FlowMacro official backtest (issue #12) — the ONE source of performance numbers.

* Strategy path: flowmacro.strategy.research.simulate(), which calls the same
  decide() as the live weekly job (blend → momentum → vol → band), decides on
  Thursday's close, executes at the next trading day's close, charges
  conventions.COST_PER_SIDE on turnover.
* Data: point-in-time (issue #7), ALFRED first releases fetched read-only.
* Periods: PRE-HOLDOUT (start → 2026-06-11) and HOLDOUT (2026-06-12 → today,
  never used to choose anything); non-overlapping calendar-year windows.
* Overfitting: Deflated Sharpe (cumulative trial count from
  configs/strategy/trials.json) and PBO via CSCV over the PARAM_GRID configs.
* Benchmark: conventions.BENCHMARK_6040 (60/40 SPY/AGG), same timing, no cost.

Writes reports/backtest_latest.json, reports/backtest_latest.md,
reports/backtest_weekly.csv. Read-only on Supabase.

Usage: python scripts/backtest.py [--workers 8] [--no-grid]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from flowmacro.portfolio.allocator import REGIME_WEIGHTS
from flowmacro.portfolio.conventions import (
    BENCHMARK_6040, BENCHMARK_LABEL, COST_LABEL, HOLDOUT_START,
)
from flowmacro.strategy import config as sc
from flowmacro.strategy.research import build_pit_scores, daily_prices, metrics, run_many, simulate
from flowmacro.strategy.validation import annual_cost_pct, annual_turnover, deflated_sharpe, pbo_cscv

REPORTS = Path(__file__).resolve().parents[1] / "reports"
TRIALS = sc.CONFIG_DIR / "trials.json"


def cumulative_trials() -> int:
    return int(json.loads(TRIALS.read_text(encoding="utf-8"))["total"]) if TRIALS.exists() else 0


def period_block(res: pd.DataFrame) -> dict:
    if res.empty:
        return {"start": None, "end": None}
    return {
        "start": str(res.index[0].date()), "end": str(res.index[-1].date()),
        "strategy": metrics(res["net"]), "benchmark": metrics(res["bench"]),
        "turnover_one_way_per_year": annual_turnover(res["turnover"]),
        "cost_pct_per_year": annual_cost_pct(res["cost"]),
    }


def yearly_windows(res: pd.DataFrame) -> list[dict]:
    out = []
    for y, g in res.groupby(res.index.year):
        if len(g) < 40:          # skip partial years
            continue
        m, b = metrics(g["net"]), metrics(g["bench"])
        out.append({"year": int(y), "sharpe": m["sharpe"], "return_pct": float(((1 + g["net"]).prod() - 1) * 100),
                    "max_dd_pct": m["max_dd_pct"], "bench_return_pct": float(((1 + g["bench"]).prod() - 1) * 100),
                    "bench_sharpe": b["sharpe"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-grid", action="store_true", help="skip DSR/PBO (no trial grid)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    active = sc.active()
    scores = build_pit_scores()
    tickers = sorted({a for w in REGIME_WEIGHTS.values() for a in w} | set(BENCHMARK_6040))
    px = daily_prices(tickers)

    res = simulate(active, scores, px)
    pre = res.loc[: pd.Timestamp(HOLDOUT_START) - pd.Timedelta(days=1)]
    hold = res.loc[HOLDOUT_START:]
    windows = yearly_windows(pre)

    overfit: dict = {"note": "skipped (--no-grid)"}
    if not args.no_grid:
        trials = run_many(sc.grid(active), scores, px, workers=args.workers)
        mat = pd.DataFrame({v: r["net"] for v, r in trials.items()}).loc[pre.index]
        trial_srs = (mat.mean() / mat.std()).to_numpy()
        n_cum = max(cumulative_trials(), len(trial_srs))
        overfit = {
            "deflated_sharpe": deflated_sharpe(pre["net"], trial_srs, n_trials=n_cum),
            "pbo": pbo_cscv(mat, n_blocks=16),
            "trial_grid_size": len(trial_srs),
            "cumulative_trials_logged": n_cum,
            "note": ("Trials before 2026-12 (V3 design, sweeps, lever tests) were not logged, "
                     "so the true count is higher and DSR is optimistic."),
        }

    worst = min(windows, key=lambda w: w["sharpe"]) if windows else None
    report = {
        "generated": str(date.today()),
        "config": active.version, "config_params": active.params(),
        "conventions": {"cost": COST_LABEL, "benchmark": BENCHMARK_LABEL, "holdout_start": HOLDOUT_START,
                        "timing": "decide on Thursday close, execute next trading day close",
                        "data": "point-in-time (ALFRED first releases + publication lags)"},
        "pre_holdout": period_block(pre),
        "holdout": period_block(hold),
        "yearly_windows": windows,
        "worst_year": worst,
        "overfitting": overfit,
    }

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "backtest_latest.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    weekly = res.assign(equity=(1 + res["net"]).cumprod(), bench_equity=(1 + res["bench"]).cumprod())
    weekly.round(6).to_csv(REPORTS / "backtest_weekly.csv")
    md = to_markdown(report)
    (REPORTS / "backtest_latest.md").write_text(md, encoding="utf-8")
    print(md)


def _m(m: dict) -> str:
    return (f"CAGR {m['cagr_pct']:.2f}% · Sharpe {m['sharpe']:.2f} · MaxDD {m['max_dd_pct']:.1f}% "
            f"· hit {m['hit_rate_pct']:.0f}% · {m['weeks']}w")


def to_markdown(r: dict) -> str:
    L = [f"# FlowMacro backtest — {r['config']} ({r['generated']})", "",
         f"Costs: {r['conventions']['cost']} · Benchmark: {r['conventions']['benchmark']} · "
         f"Timing: {r['conventions']['timing']} · Data: {r['conventions']['data']}", ""]
    for key, title in (("pre_holdout", "Pre-holdout"), ("holdout", f"Holdout (from {r['conventions']['holdout_start']}, never tuned on)")):
        p = r[key]
        L.append(f"## {title}: {p['start']} → {p['end']}")
        if p.get("strategy"):
            L += [f"- strategy:  {_m(p['strategy'])}",
                  f"- benchmark: {_m(p['benchmark'])}",
                  f"- turnover {p['turnover_one_way_per_year']:.2f}×/yr one-way · cost {p['cost_pct_per_year']:.2f}%/yr", ""]
    o = r["overfitting"]
    if "deflated_sharpe" in o:
        d, p = o["deflated_sharpe"], o["pbo"]
        L += ["## Overfitting",
              f"- Deflated Sharpe: **{d['dsr']:.2f}** (P[true SR > best-of-{d['n_trials']}-trials noise]); "
              f"PSR vs 0: {d['psr_vs_zero']:.2f}",
              f"- PBO (CSCV, {p['n_splits']} splits × {p['n_configs']} configs): **{p['pbo']:.2f}**",
              f"- {o['note']}", ""]
    L += ["## Calendar years (pre-holdout, non-overlapping)", "| year | return % | Sharpe | MaxDD % | 60/40 % |", "|---|---|---|---|---|"]
    L += [f"| {w['year']} | {w['return_pct']:.1f} | {w['sharpe']:.2f} | {w['max_dd_pct']:.1f} | {w['bench_return_pct']:.1f} |"
          for w in r["yearly_windows"]]
    L += ["", "_Research output, not investment advice._"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
