"""
Compare strategy configs on the official backtest path (issues #9, #12).

Runs scripts/backtest.py's simulator for each named config, plus (with
--sensitivity) every STRUCTURE_GRID variant of the first core_tilt config, so
the chosen variant can be seen against its neighbours rather than alone.
Every config evaluated is appended to configs/strategy/trials.json.

Writes reports/compare_<versions>.md and .json. Read-only on Supabase.

With --ablation, every named config is also run with ONE risk-layer knob
changed at a time (issue #10): each trend overlay and no overlay, vol target
on risk assets / off, drawdown steps, per-asset band, partial rebalance.

Usage: python scripts/compare_configs.py v1 v2 [--sensitivity] [--ablation] [--workers 8]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from flowmacro.portfolio.allocator import REGIME_WEIGHTS
from flowmacro.portfolio.conventions import BENCHMARK_6040, BENCHMARK_LABEL, COST_LABEL, HOLDOUT_START
from flowmacro.portfolio.core_tilt import DEFAULT_CORE
from flowmacro.strategy import config as sc
from flowmacro.strategy.research import build_pit_scores, daily_prices, metrics, run_many
from flowmacro.strategy.validation import annual_cost_pct, annual_turnover

REPORTS = Path(__file__).resolve().parents[1] / "reports"
TRIALS = sc.CONFIG_DIR / "trials.json"


def log_trials(n: int, note: str) -> int:
    log = json.loads(TRIALS.read_text(encoding="utf-8"))
    log["runs"].append({"date": str(date.today()), "script": "scripts/compare_configs.py", "n": n, "note": note})
    log["total"] = int(log["total"]) + n
    TRIALS.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    return log["total"]


def summary(res: pd.DataFrame) -> dict:
    pre = res.loc[: pd.Timestamp(HOLDOUT_START) - pd.Timedelta(days=1)]
    hold = res.loc[HOLDOUT_START:]
    years = {int(y): float(((1 + g["net"]).prod() - 1) * 100) for y, g in pre.groupby(pre.index.year) if len(g) >= 40}
    return {
        "pre": metrics(pre["net"]), "hold": metrics(hold["net"]),
        "bench_pre": metrics(pre["bench"]), "bench_hold": metrics(hold["bench"]),
        "turnover": annual_turnover(pre["turnover"]), "cost_pct": annual_cost_pct(pre["cost"]),
        "worst_year": min(years.items(), key=lambda kv: kv[1]) if years else None,
        "years": years,
    }


DD_STEPS = [[0.10, 0.75], [0.15, 0.5]]


def ablations(c) -> list[tuple[str, dict]]:
    """One risk knob changed at a time, relative to config c."""
    out = []
    thr = c.momentum_threshold if c.momentum_threshold is not None else -0.05
    for ov in ("dual", "sma10m", "tsmom12m"):
        if not (c.momentum_threshold is not None and c.trend_overlay == ov):
            out.append((f"overlay={ov}", {"trend_overlay": ov, "momentum_threshold": thr}))
    if c.momentum_threshold is not None:
        out.append(("overlay=off", {"momentum_threshold": None}))
    if c.vol_target is not None:
        out.append(("vol=off", {"vol_target": None}))
        other = "risk" if c.vol_scope == "portfolio" else "portfolio"
        out.append((f"vol_scope={other}", {"vol_scope": other}))
    out.append(("dd=off", {"dd_steps": []}) if c.dd_steps else ("dd=10/15", {"dd_steps": DD_STEPS}))
    out.append(("band=0", {"asset_band": 0.0}) if c.asset_band else ("band=2pp", {"asset_band": 0.02}))
    out.append(("trade_rate=1", {"trade_rate": 1.0}) if c.trade_rate < 1 else ("trade_rate=0.5", {"trade_rate": 0.5}))
    out.append(("ema=0", {"prob_smoothing": 0}) if c.prob_smoothing else ("ema=4", {"prob_smoothing": 4}))
    out.append(("tau=20", {"tau": 20.0}) if c.tau != 20.0 else ("tau=3.5", {"tau": 3.5}))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("versions", nargs="+")
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    configs = [sc.load(v) for v in args.versions]
    sens = []
    base = next((c for c in configs if c.structure == "core_tilt"), None)
    if args.sensitivity and base:
        keys = list(sc.STRUCTURE_GRID)
        for vals in itertools.product(*(sc.STRUCTURE_GRID[k] for k in keys)):
            kw = dict(zip(keys, vals))
            if all(getattr(base, k) == v for k, v in kw.items()):
                continue
            sens.append(replace(base, version=f"{base.version}~" + ",".join(f"{k}={v}" for k, v in kw.items()), **kw))

    if args.ablation:
        for c in configs:
            sens += [replace(c, version=f"{c.version}~{label}", **kw) for label, kw in ablations(c)]

    scores = build_pit_scores()
    tickers = sorted({a for w in REGIME_WEIGHTS.values() for a in w} | set(DEFAULT_CORE) | set(BENCHMARK_6040))
    px = daily_prices(tickers)
    sims = run_many(configs + sens, scores, px, workers=args.workers)
    total = log_trials(len(configs) + len(sens), f"compare {' '.join(args.versions)}"
                       + (" + structure sensitivity" if sens else ""))

    out = {c.version: {"params": c.params(), **summary(sims[c.version])} for c in configs + sens}
    stem = "compare_" + "_".join(args.versions)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"{stem}.json").write_text(json.dumps({"generated": str(date.today()), "trials_cumulative": total,
                                                      "results": out}, indent=2, default=float) + "\n", encoding="utf-8")
    md = to_markdown(out, [c.version for c in configs], [c.version for c in sens], total)
    (REPORTS / f"{stem}.md").write_text(md, encoding="utf-8")
    print(md)


def to_markdown(out: dict, main_v: list[str], sens_v: list[str], total: int) -> str:
    first = out[main_v[0]]
    L = [f"# Config comparison — {', '.join(main_v)} ({date.today()})", "",
         f"Official backtest path (scripts/backtest.py simulator) · {COST_LABEL} · point-in-time data · "
         f"holdout from {HOLDOUT_START} never used for choosing · trials logged so far: {total}", "",
         f"| | pre-holdout CAGR % | Sharpe | MaxDD % | turnover ×/yr | cost %/yr | worst year | holdout return % |",
         "|---|---|---|---|---|---|---|---|"]

    def row(name, r, pre_key="pre", hold_key="hold", extra=True):
        p, h = r[pre_key], r[hold_key]
        hold_ret = ((1 + h["cagr_pct"] / 100) ** (h["weeks"] / 52) - 1) * 100 if h["weeks"] else float("nan")
        wy = f"{r['worst_year'][1]:+.1f}% ({r['worst_year'][0]})" if extra and r.get("worst_year") else "—"
        to = f"{r['turnover']:.2f}" if extra else "—"
        co = f"{r['cost_pct']:.2f}" if extra else "—"
        return f"| {name} | {p['cagr_pct']:.2f} | {p['sharpe']:.2f} | {p['max_dd_pct']:.1f} | {to} | {co} | {wy} | {hold_ret:+.1f} |"

    L += [row(f"**{v}**", out[v]) for v in main_v]
    L.append(row(BENCHMARK_LABEL, first, "bench_pre", "bench_hold", extra=False))
    if sens_v:
        L += ["", "## Variants (one knob changed from the named config; not used to choose)", "",
              "| config | change | pre CAGR % | Sharpe | MaxDD % | turnover ×/yr | cost %/yr | holdout return % |",
              "|---|---|---|---|---|---|---|---|"]
        for v in sens_v:
            r = out[v]
            h = r["hold"]
            hr = ((1 + h["cagr_pct"] / 100) ** (h["weeks"] / 52) - 1) * 100
            base_v, change = v.split("~", 1)
            L.append(f"| {base_v} | {change} | {r['pre']['cagr_pct']:.2f} | {r['pre']['sharpe']:.2f} | "
                     f"{r['pre']['max_dd_pct']:.1f} | {r['turnover']:.2f} | {r['cost_pct']:.2f} | {hr:+.1f} |")
    years = sorted(set().union(*(out[v]["years"] for v in main_v)))
    L += ["", "## Calendar years (pre-holdout, return %)", "",
          "| year | " + " | ".join(main_v) + " |", "|---|" + "---|" * len(main_v)]
    L += [f"| {y} | " + " | ".join(f"{out[v]['years'].get(y, float('nan')):+.1f}" for v in main_v) + " |" for y in years]
    L += ["", "_Research output, not investment advice._"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
