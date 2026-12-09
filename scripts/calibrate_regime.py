"""
Calibrate the regime probabilities (issue #11).

The email says "REFLATION 51%". This checks whether 51% means 51%: how often
the regime we now know happened matches the probability shown at the time.

* Forecast: weekly probabilities from point-in-time scores (first releases,
  publication dates) — exactly what the live job showed or would have shown.
* Truth: the regime quadrant from REVISED data at observation dates
  (latest vintage), scored with the same scorer. Two horizons:
    h=0   the regime at that week (nowcast — what the email claims)
    h=13  the average position over the next 13 weeks
* Score: multi-class Brier (Σ_k (p_k − y_k)², 0 = perfect, 0.75 = always
  25/25/25/25), log loss, top-label hit rate, reliability table.

tau (softmax temperature) and the EMA span are chosen on PRE-HOLDOUT weeks by
the h=0 Brier score — calibration, not backtest returns: the least extreme
setting (largest tau, shortest EMA) within 1% of the lowest Brier. The holdout (from
conventions.HOLDOUT_START) is reported, not used.

Writes reports/calibration.{md,json} and reports/regime_probs_weekly.csv.
Read-only on Supabase/FRED/CFTC.

Usage: python scripts/calibrate_regime.py
"""
from __future__ import annotations

import itertools
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from flowmacro.portfolio.conventions import HOLDOUT_START
from flowmacro.regime.probabilities import REGIMES, compute_regime_probabilities
from flowmacro.strategy.research import build_pit_scores

REPORTS = Path(__file__).resolve().parents[1] / "reports"
TAUS = (2.5, 3.5, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0)
SPANS = (0, 2, 4, 8)
HORIZONS = (0, 13)
CURRENT = (20.0, 0)
BRIER_TOLERANCE = 0.01


def quadrant(g: float, i: float) -> str:
    if g >= 50:
        return "REFLATION" if i >= 50 else "GOLDILOCKS"
    return "STAGFLATION" if i >= 50 else "DEFLATION"


def truth(expost: pd.DataFrame, h: int) -> pd.Series:
    if h == 0:
        s = expost
    else:   # mean over the NEXT h weeks (t+1 … t+h)
        s = expost[::-1].rolling(h, min_periods=h).mean()[::-1].shift(-1)
    return s.dropna().apply(lambda r: quadrant(r["growth_score"], r["inflation_score"]), axis=1)


def prob_frame(scores: pd.DataFrame, tau: float, span: int) -> pd.DataFrame:
    p = pd.DataFrame([compute_regime_probabilities(g, i, tau=tau)
                      for g, i in zip(scores["growth_score"], scores["inflation_score"])], index=scores.index)[REGIMES]
    if span:
        p = p.ewm(span=span, adjust=False).mean()   # = config.regime_probs EMA over full history
        p = p.div(p.sum(axis=1), axis=0)
    return p


def evaluate(p: pd.DataFrame, y: pd.Series) -> dict:
    idx = p.index.intersection(y.index)
    if not len(idx):
        return {"weeks": 0}
    p, y = p.loc[idx], y.loc[idx]
    onehot = pd.get_dummies(y).reindex(columns=REGIMES, fill_value=0).astype(float)
    brier = float(((p - onehot) ** 2).sum(axis=1).mean())
    ll = float(-np.log(np.clip((p * onehot).sum(axis=1), 1e-9, 1)).mean())
    hit = float((p.idxmax(axis=1) == y).mean())
    return {"weeks": int(len(idx)), "brier": brier, "log_loss": ll, "hit_rate": hit,
            "mean_top_p": float(p.max(axis=1).mean())}


def reliability(p: pd.DataFrame, y: pd.Series, bins=(0, .1, .2, .3, .4, .5, .6, .7, .8, 1.0001)) -> list[dict]:
    idx = p.index.intersection(y.index)
    p, y = p.loc[idx], y.loc[idx]
    onehot = pd.get_dummies(y).reindex(columns=REGIMES, fill_value=0).astype(float)
    flat_p, flat_y = p.values.ravel(), onehot.values.ravel()
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (flat_p >= lo) & (flat_p < hi)
        if m.sum():
            out.append({"bin": f"{lo:.0%}–{min(hi, 1):.0%}", "n": int(m.sum()),
                        "mean_p": float(flat_p[m].mean()), "observed": float(flat_y[m].mean())})
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rt = build_pit_scores(vintage="first")
    ex = build_pit_scores(vintage="latest")
    ys = {h: truth(ex, h) for h in HORIZONS}
    pre_end = pd.Timestamp(HOLDOUT_START) - pd.Timedelta(days=1)

    grid = []
    for tau, span in itertools.product(TAUS, SPANS):
        p = prob_frame(rt, tau, span)
        row = {"tau": tau, "span": span}
        for h in HORIZONS:
            row[f"pre_h{h}"] = evaluate(p.loc[:pre_end], ys[h])
            row[f"hold_h{h}"] = evaluate(p.loc[HOLDOUT_START:], ys[h])
        grid.append(row)
    # Selection rule (fixed before looking at which tau wins): among settings
    # within BRIER_TOLERANCE of the lowest pre-holdout h=0 Brier, take the
    # least extreme one — largest tau, then shortest EMA. Below the optimum
    # the Brier curve is flat, so this avoids picking an edge value on noise.
    floor = min(r["pre_h0"]["brier"] for r in grid)
    near = [r for r in grid if r["pre_h0"]["brier"] <= floor * (1 + BRIER_TOLERANCE)]
    best = max(near, key=lambda r: (r["tau"], -r["span"]))
    cur = next(r for r in grid if (r["tau"], r["span"]) == CURRENT)
    best_by_tau = {t: min((r for r in grid if r["tau"] == t), key=lambda r: r["pre_h0"]["brier"]) for t in TAUS}

    p_cur, p_best = prob_frame(rt, *CURRENT), prob_frame(rt, best["tau"], best["span"])
    rel = {"current": reliability(p_cur.loc[:pre_end], ys[0]), "chosen": reliability(p_best.loc[:pre_end], ys[0])}

    REPORTS.mkdir(exist_ok=True)
    table = pd.concat([rt.add_prefix("rt_"), ex.add_prefix("expost_"),
                       p_cur.add_prefix(f"p_tau{CURRENT[0]:g}_"),
                       p_best.add_prefix(f"p_tau{best['tau']:g}_span{best['span']}_"),
                       ys[0].rename("truth_h0"), ys[13].rename("truth_h13")], axis=1).loc[rt.index]
    table.round(4).to_csv(REPORTS / "regime_probs_weekly.csv", index_label="date")
    out = {"generated": str(date.today()), "holdout_start": HOLDOUT_START,
           "agreement_rt_vs_expost_quadrant": float((rt.apply(lambda r: quadrant(*r[["growth_score", "inflation_score"]]), axis=1)
                                                     .reindex(ys[0].index) == ys[0]).mean()),
           "current": cur, "chosen": best, "grid": grid, "reliability": rel}
    (REPORTS / "calibration.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    md = to_markdown(out, best_by_tau)
    (REPORTS / "calibration.md").write_text(md, encoding="utf-8")
    print(md)


def to_markdown(out: dict, best_by_tau: dict) -> str:
    cur, best = out["current"], out["chosen"]
    f = lambda r, k: f"{r[k]['brier']:.3f}" if r[k].get("weeks") else "—"
    L = [f"# Regime probability calibration ({out['generated']})", "",
         "Forecast = point-in-time probabilities (what the email showed). Truth = quadrant of the same "
         "scores rebuilt from REVISED data at observation dates. Brier: 0 perfect, 0.75 = always 25% each. "
         f"Chosen on pre-holdout h=0 Brier only (least extreme setting within 1% of the lowest); holdout from {out['holdout_start']} reported, not used.", "",
         f"Real-time vs ex-post quadrant agree on {out['agreement_rt_vs_expost_quadrant']:.0%} of weeks "
         "(the ceiling for any tau).", "",
         "| setting | pre Brier h=0 | pre log loss | top-label hit | mean top p | holdout Brier h=0 | pre Brier h=13 |",
         "|---|---|---|---|---|---|---|"]
    for name, r in (("current (tau 20, no smoothing)", cur), (f"**chosen (tau {best['tau']:g}, EMA {best['span']}w)**", best)):
        L.append(f"| {name} | {f(r, 'pre_h0')} | {r['pre_h0']['log_loss']:.3f} | {r['pre_h0']['hit_rate']:.0%} | "
                 f"{r['pre_h0']['mean_top_p']:.0%} | {f(r, 'hold_h0')} | {f(r, 'pre_h13')} |")
    L += ["", "## Best EMA span per tau (pre-holdout, h=0)", "",
          "| tau | best span | Brier h=0 | hit | mean top p | Brier h=13 |", "|---|---|---|---|---|---|"]
    for t, r in best_by_tau.items():
        L.append(f"| {t:g} | {r['span']} | {r['pre_h0']['brier']:.3f} | {r['pre_h0']['hit_rate']:.0%} | "
                 f"{r['pre_h0']['mean_top_p']:.0%} | {r['pre_h13']['brier']:.3f} |")
    for key, title in (("current", "current"), ("chosen", "chosen")):
        L += ["", f"## Reliability — {title} (pre-holdout, h=0; all four regimes pooled)", "",
              "| stated p | n | mean stated | observed frequency |", "|---|---|---|---|"]
        L += [f"| {b['bin']} | {b['n']} | {b['mean_p']:.0%} | {b['observed']:.0%} |" for b in out["reliability"][key]]
    L += ["", "_Research output, not investment advice._"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
