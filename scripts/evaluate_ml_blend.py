"""ML graduation test: does the ML blend (Portfolio B) beat the rule-based
portfolio (A) out of sample, after costs, on the same path as live?

Replaces "agreement >= 70% with rule-based" as the graduation criterion: a
model that agrees with the rules adds nothing; what matters is whether
blending its view in changes the portfolio for the better.

Method
- XGBoost v2 features (old indicator scores + features_v2, no SHAP pruning:
  pruning on the full sample would leak the future into the feature choice).
- Expanding-window, one-year folds: each year's predictions come from a model
  trained only on weeks before that year -> every ML prediction is
  out-of-sample. Missing values filled with the training fold's medians.
- Decision on Thursday t uses the latest prediction dated on or before t.
- A = active config through strategy.research.simulate() (decide() as live).
  B = the same, with probabilities blended 70/30 with the ML view exactly as
  live Portfolio B does (compute_ml_blended_probs, ml_weight 0.30 - fixed
  in advance, not tuned here).
- Compared over the weeks where ML predictions exist; pre-holdout and holdout
  (from conventions.HOLDOUT_START) reported separately.

Writes reports/ml_blend_eval.md and .json. Touches no stored model.

Usage: python scripts/evaluate_ml_blend.py
"""
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from loguru import logger

from flowmacro.portfolio.allocator import REGIME_WEIGHTS
from flowmacro.portfolio.conventions import BENCHMARK_6040, HOLDOUT_START
from flowmacro.regime.probabilities import compute_ml_blended_probs
from flowmacro.strategy import config as sc
from flowmacro.strategy.research import build_pit_scores, daily_prices, metrics, simulate

ML_WEIGHT = 0.30            # live Portfolio B setting
REPORTS = Path(__file__).resolve().parents[1] / "reports"


def oos_predictions(X: pd.DataFrame, y: pd.Series, params: dict, initial_years: int = 5) -> pd.DataFrame:
    """One out-of-sample prediction per week of X: columns regime, confidence (0-100), fold."""
    from xgboost import XGBClassifier
    from train_regime_xgb import REGIME_DECODE, REGIME_ENCODE

    min_features = max(8, X.shape[1] - 4)
    labelled = X.join(y.map(REGIME_ENCODE).rename("label"), how="inner").dropna(subset=["label"])
    labelled = labelled.dropna(thresh=min_features + 1)
    start, end = labelled.index.min(), X.index.max()
    train_end = start + pd.DateOffset(years=initial_years)
    rows = []
    while train_end <= end:
        test_end = train_end + pd.DateOffset(years=1)
        train = labelled[labelled.index < train_end]
        test = X[(X.index >= train_end) & (X.index < test_end)]
        test = test[test.notna().sum(axis=1) >= min_features]
        if len(train) >= 40 and len(test):
            med = train.drop(columns="label").median()
            model = XGBClassifier(**params)
            model.fit(train.drop(columns="label").fillna(med), train["label"].astype(int))
            proba = model.predict_proba(test.fillna(med)[med.index])
            for ts, p in zip(test.index, proba):
                top = np.sort(p)[::-1]
                rows.append((ts, REGIME_DECODE[int(p.argmax())], float((top[0] - top[1]) * 100),
                             train_end.year))
        train_end = test_end
    return pd.DataFrame(rows, columns=["date", "regime", "confidence", "fold"]).set_index("date")


def blend_hook(preds: pd.DataFrame):
    idx = preds.index

    def adjust(t: pd.Timestamp, probs: dict) -> dict:
        i = idx.searchsorted(t, side="right") - 1
        if i < 0:
            return probs
        row = preds.iloc[i]
        return compute_ml_blended_probs(probs, row["regime"], row["confidence"], ML_WEIGHT).blended
    return adjust


def paired(a: pd.Series, b: pd.Series) -> dict:
    d = (b - a).dropna()
    if len(d) < 2 or d.std() == 0:
        return {"weeks": len(d)}
    t = d.mean() / d.std() * np.sqrt(len(d))
    return {"weeks": int(len(d)), "mean_diff_pct_per_year": float(d.mean() * 52 * 100),
            "t_stat": float(t), "b_better_weeks_pct": float((d > 0).mean() * 100)}


def block(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    if a.empty:
        return {}
    return {"start": str(a.index[0].date()), "end": str(a.index[-1].date()),
            "A_rule": metrics(a["net"]), "B_ml_blend": metrics(b["net"]),
            "benchmark_6040": metrics(a["bench"]), "B_minus_A": paired(a["net"], b["net"]),
            "turnover_A": float(a["turnover"].sum()), "turnover_B": float(b["turnover"].sum())}


def verdict(pre: dict, hold: dict) -> str:
    """Graduation rule, fixed before looking at the result:
    B's Sharpe higher than A's pre-holdout AND B - A > 0 with t >= 2 pre-holdout,
    AND B not worse than A on the holdout (B - A mean >= 0)."""
    try:
        ok_pre = (pre["B_ml_blend"]["sharpe"] > pre["A_rule"]["sharpe"]
                  and pre["B_minus_A"]["mean_diff_pct_per_year"] > 0 and pre["B_minus_A"]["t_stat"] >= 2)
        ok_hold = hold.get("B_minus_A", {}).get("mean_diff_pct_per_year", -1) >= 0
    except (KeyError, TypeError):
        return "NOT ENOUGH DATA"
    return "PASS" if ok_pre and ok_hold else "FAIL"


def _m(m: dict) -> str:
    return f"CAGR {m['cagr_pct']:.2f}% | Sharpe {m['sharpe']:.2f} | MaxDD {m['max_dd_pct']:.1f}% | {m['weeks']}w"


def to_markdown(r: dict) -> str:
    L = [f"# ML blend graduation test ({r['generated']})", "",
         f"Config {r['config']}, ML weight {ML_WEIGHT:.0%} (live Portfolio B), "
         f"{r['n_features']} features, out-of-sample predictions from {r['oos_start']}.", "",
         f"**Verdict: {r['verdict']}**  ({r['rule']})", "",
         f"OOS label accuracy (agreement with rule-based labels): {r['oos_accuracy']:.1%} "
         "- reported only; not a graduation criterion.", ""]
    for name in ("pre_holdout", "holdout"):
        b = r[name]
        if not b:
            continue
        d = b["B_minus_A"]
        L += [f"## {name.replace('_', '-')} ({b['start']} to {b['end']})", "",
              f"- A rule-based: {_m(b['A_rule'])}",
              f"- B ML blend:   {_m(b['B_ml_blend'])}",
              f"- 60/40:        {_m(b['benchmark_6040'])}",
              f"- B - A: {d.get('mean_diff_pct_per_year', float('nan')):+.2f}%/yr, t = {d.get('t_stat', float('nan')):.2f}, "
              f"B better in {d.get('b_better_weeks_pct', float('nan')):.0f}% of {d['weeks']} weeks",
              f"- Turnover (one-way, total): A {b['turnover_A']:.1f}x, B {b['turnover_B']:.1f}x", ""]
    L += ["Costs: 5 bps per side on turnover (conventions). Decide Thursday close, execute next market day."]
    return "\n".join(L) + "\n"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    from train_regime_xgb import get_labels
    from train_regime_xgb_v2 import _XGB_PARAMS_V2, build_combined_features

    X, _ = build_combined_features(prune_threshold=0.0, use_shap=False)
    y = get_labels()
    preds = oos_predictions(X, y, _XGB_PARAMS_V2)
    lab = y.reindex(preds.index).dropna()
    acc = float((preds.loc[lab.index, "regime"] == lab).mean())
    logger.info(f"OOS predictions {len(preds)} weeks from {preds.index.min().date()}, label accuracy {acc:.1%}")

    active = sc.active()
    scores = build_pit_scores()
    tickers = sorted({a for w in REGIME_WEIGHTS.values() for a in w} | set(BENCHMARK_6040))
    px = daily_prices(tickers)
    A = simulate(active, scores, px)
    B = simulate(active, scores, px, adjust_probs=blend_hook(preds))

    first = preds.index.min() + pd.Timedelta(days=14)
    A, B = A.loc[first:], B.loc[first:]
    cut = pd.Timestamp(HOLDOUT_START)
    pre = block(A.loc[: cut - pd.Timedelta(days=1)], B.loc[: cut - pd.Timedelta(days=1)])
    hold = block(A.loc[cut:], B.loc[cut:])
    report = {"generated": str(date.today()), "config": active.version, "ml_weight": ML_WEIGHT,
              "n_features": X.shape[1], "oos_start": str(preds.index.min().date()), "oos_accuracy": acc,
              "pre_holdout": pre, "holdout": hold,
              "rule": "B Sharpe > A and B-A > 0 with t >= 2 pre-holdout, and B-A >= 0 on holdout",
              "verdict": verdict(pre, hold)}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "ml_blend_eval.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    md = to_markdown(report)
    (REPORTS / "ml_blend_eval.md").write_text(md, encoding="utf-8")
    preds.to_csv(REPORTS / "ml_oos_predictions.csv")
    print(md)


if __name__ == "__main__":
    main()
