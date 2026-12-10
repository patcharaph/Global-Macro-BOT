"""
Propose a new strategy config (issue #8) — report only, never switches live.

Anti-overfitting rules enforced here:
  * Only the knobs and values in flowmacro.strategy.config.PARAM_GRID.
  * HOLDOUT = everything from conventions.HOLDOUT_START (2026-06-12, after the
    V3 weights were fixed) is never used to choose anything; it only scores
    the finished proposal against the active config.
  * Same simulator as scripts/backtest.py and the live job (issue #12).
  * Every run appends its trial count to configs/strategy/trials.json, which
    the Deflated Sharpe in scripts/backtest.py uses.
  * Selection is checked by walk-forward on the pre-holdout period
    (train 5Y → pick best → test next 1Y, rolling), so the reported OOS is the
    out-of-sample result of the selection *procedure*, not of one lucky config.
  * A candidate must beat active on holdout AND walk-forward Sharpe after
    costs, without raising holdout max drawdown by more than --max-dd-slack.
  * At most one proposal per --min-days (default 28) unless --force.
  * Writes configs/strategy/<candidate>.json + a report under
    configs/strategy/proposals/. Never edits "active" in registry.json;
    --add-shadow only adds the candidate to the "shadow" list for paper tracking.

Usage:
  python scripts/propose_config.py [--add-shadow] [--force]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from flowmacro.portfolio.allocator import REGIME_WEIGHTS
from flowmacro.strategy import config as sc
from flowmacro.portfolio.conventions import BENCHMARK_6040, HOLDOUT_START
from flowmacro.strategy.research import build_pit_scores, daily_prices, metrics, run_many

PROPOSALS = sc.CONFIG_DIR / "proposals"
TRAIN_WEEKS, TEST_WEEKS = 5 * 52, 52

TRIALS = sc.CONFIG_DIR / "trials.json"


def log_trials(n: int, stamp: str) -> int:
    log = json.loads(TRIALS.read_text(encoding="utf-8")) if TRIALS.exists() else {"total": 0, "runs": []}
    log["runs"].append({"date": stamp, "script": "scripts/propose_config.py", "n": n})
    log["total"] = int(log["total"]) + n
    TRIALS.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    return log["total"]


def _sharpe(r: pd.Series) -> float:
    return metrics(r)["sharpe"]


def pick_best(returns: dict[str, pd.Series], start, end, dd_cap: float) -> str:
    """Highest Sharpe in [start, end] among configs with max DD ≤ dd_cap."""
    best, best_s = None, -np.inf
    for v, r in returns.items():
        m = metrics(r.loc[start:end])
        if m["max_dd_pct"] <= dd_cap and m["sharpe"] > best_s:
            best, best_s = v, m["sharpe"]
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-dd-slack", type=float, default=2.0, help="pp of extra max DD allowed")
    ap.add_argument("--min-days", type=int, default=28)
    ap.add_argument("--add-shadow", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # Windows consoles default to a legacy codepage

    today = date.today()
    PROPOSALS.mkdir(parents=True, exist_ok=True)
    previous = sorted(PROPOSALS.glob("*.json"))
    if previous and not args.force:
        last = date.fromisoformat(previous[-1].stem[:10])
        if (today - last).days < args.min_days:
            sys.exit(f"Last proposal {last} is < {args.min_days} days old — rerun with --force to override")

    active = sc.active()
    print(f"Active config: {active.version} {active.params()}")
    scores = build_pit_scores()
    tickers = sorted({a for w in REGIME_WEIGHTS.values() for a in w} | set(BENCHMARK_6040))
    prices = daily_prices(tickers)

    configs = sc.grid(active)
    by_version = {c.version: c for c in configs}
    print(f"Simulating {len(configs)} configs (+ active) on {len(scores)} weeks ...")
    sims = run_many(configs + [active], scores, prices, workers=args.workers)
    returns = {v: r["net"] for v, r in sims.items()}
    active_r = returns.pop(active.version)
    total_trials = log_trials(len(configs), str(today))

    idx = active_r.index
    holdout_start = pd.Timestamp(HOLDOUT_START)
    pre = idx[idx < holdout_start]

    # Walk-forward on pre-holdout: choose on train window, score next year
    wf_rows, wf_sel, wf_act = [], [], []
    for k in range(TRAIN_WEEKS, len(pre) - TEST_WEEKS + 1, TEST_WEEKS):
        tr0, tr1 = pre[k - TRAIN_WEEKS], pre[k - 1]
        te0, te1 = pre[k], pre[min(k + TEST_WEEKS, len(pre)) - 1]
        dd_cap = metrics(active_r.loc[tr0:tr1])["max_dd_pct"] + args.max_dd_slack
        v = pick_best(returns, tr0, tr1, dd_cap)
        wf_sel.append(returns[v].loc[te0:te1])
        wf_act.append(active_r.loc[te0:te1])
        wf_rows.append({"train": f"{tr0.date()}→{tr1.date()}", "test": f"{te0.date()}→{te1.date()}",
                        "picked": v, "picked_oos_sharpe": _sharpe(returns[v].loc[te0:te1]),
                        "active_oos_sharpe": _sharpe(active_r.loc[te0:te1])})
    wf_sel_m = metrics(pd.concat(wf_sel)) if wf_sel else {}
    wf_act_m = metrics(pd.concat(wf_act)) if wf_act else {}

    # Proposal = best on the most recent train window before the holdout
    tr0, tr1 = pre[-TRAIN_WEEKS], pre[-1]
    dd_cap = metrics(active_r.loc[tr0:tr1])["max_dd_pct"] + args.max_dd_slack
    best = pick_best(returns, tr0, tr1, dd_cap)
    cand_r = returns[best]
    hold_c, hold_a = metrics(cand_r.loc[holdout_start:]), metrics(active_r.loc[holdout_start:])
    full_c, full_a = metrics(cand_r), metrics(active_r)

    same_as_active = by_version[best].params() == active.params()
    gates = {
        "differs_from_active": not same_as_active,
        "holdout_sharpe_beats_active": hold_c["sharpe"] > hold_a["sharpe"],
        "holdout_dd_within_slack": hold_c["max_dd_pct"] <= hold_a["max_dd_pct"] + args.max_dd_slack,
        "walk_forward_sharpe_beats_active": wf_sel_m.get("sharpe", -np.inf) >= wf_act_m.get("sharpe", np.inf),
    }
    passed = all(gates.values())

    stamp = today.isoformat()
    cand = replace(by_version[best], version=f"cand-{stamp.replace('-', '')}", created=stamp,
                   notes=f"Proposed by scripts/propose_config.py on {stamp}; "
                         f"{'PASSED' if passed else 'FAILED'} gates. Not active until approved.")
    report = {
        "date": stamp, "active": active.version, "active_params": active.params(),
        "candidate": cand.version, "candidate_params": cand.params(), "passed": passed, "gates": gates,
        "holdout_start": str(holdout_start.date()),
        "trials_this_run": len(configs), "trials_cumulative": total_trials,
        "metrics": {
            "holdout": {"candidate": hold_c, "active": hold_a},
            "walk_forward_oos": {"selection_procedure": wf_sel_m, "active": wf_act_m},
            "full_period": {"candidate": full_c, "active": full_a},
        },
        "walk_forward_windows": wf_rows,
        "backtest_weekly": {
            active.version: {str(k.date()): v for k, v in active_r.round(6).items()},
            cand.version: {str(k.date()): v for k, v in cand_r.round(6).items()},
        },
    }
    if passed:
        sc.save(cand)
        if args.add_shadow:
            reg = sc.registry()
            if cand.version not in reg["shadow"]:
                reg["shadow"].append(cand.version)
                sc.REGISTRY.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
                print(f"Added {cand.version} to shadow list (paper only).")

    out_json = PROPOSALS / f"{stamp}.json"
    out_json.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    (PROPOSALS / f"{stamp}.md").write_text(_markdown(report), encoding="utf-8")
    print(_markdown(report))
    print(f"Saved {out_json}")


def _fmt(m: dict) -> str:
    return (f"Sharpe {m.get('sharpe', np.nan):.2f} · CAGR {m.get('cagr_pct', np.nan):.2f}% · "
            f"MaxDD {m.get('max_dd_pct', np.nan):.1f}% · hit {m.get('hit_rate_pct', np.nan):.0f}% "
            f"· {m.get('weeks', 0)}w")


def _markdown(r: dict) -> str:
    m = r["metrics"]
    lines = [
        f"# Config proposal {r['date']}",
        "",
        f"**Result: {'PASSED — awaiting owner approval' if r['passed'] else 'NOT PROPOSED — gates failed'}**  ",
        ("Nothing has been switched. To trial it: add the candidate to `shadow` in "
         "`configs/strategy/registry.json` (or rerun with `--add-shadow`). To go live: "
         "the owner edits `active` after the shadow run."
         if r["passed"] else
         f"The best grid config did not beat {r['active']}; no candidate file was saved and "
         f"{r['active']} stays active. The table shows the rejected config for reference."),
        "",
        f"| | {r['active']} (active) | {r['candidate']} |",
        "|---|---|---|",
        *[f"| {k} | {r['active_params'][k]} | {r['candidate_params'][k]} |" for k in r["active_params"]],
        "",
        f"## Holdout (from {r['holdout_start']}, never used for selection)",
        f"- candidate: {_fmt(m['holdout']['candidate'])}",
        f"- active:    {_fmt(m['holdout']['active'])}",
        "",
        "## Walk-forward OOS of the selection procedure (pre-holdout)",
        f"- selected each window: {_fmt(m['walk_forward_oos']['selection_procedure'])}",
        f"- active:               {_fmt(m['walk_forward_oos']['active'])}",
        "",
        "## Gates",
        *[f"- [{'x' if v else ' '}] {k}" for k, v in r["gates"].items()],
        "",
        "## Walk-forward windows",
        "| train | test | picked | picked OOS Sharpe | active OOS Sharpe |",
        "|---|---|---|---|---|",
        *[f"| {w['train']} | {w['test']} | {w['picked']} | {w['picked_oos_sharpe']:.2f} | {w['active_oos_sharpe']:.2f} |"
          for w in r["walk_forward_windows"]],
        "",
        "_Point-in-time data (issue #7), 5 bps/side turnover cost. Research output, not investment advice._",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
