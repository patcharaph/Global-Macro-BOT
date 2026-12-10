"""ML graduation status, from scripts/evaluate_ml_blend.py's report.

Graduation = the ML blend (Portfolio B) beats the rule-based portfolio (A)
out of sample after costs on the live decision path: B Sharpe > A and
B - A > 0 with t >= 2 before the holdout, and B - A >= 0 on the holdout.
Agreement with the rule-based regime is NOT a criterion (a model that only
agrees with the rules adds nothing).
"""
import json
from pathlib import Path

REPORT = Path(__file__).resolve().parents[2] / "reports" / "ml_blend_eval.json"


def load(path: Path = REPORT) -> dict | None:
    """{verdict, generated, rule, pre: {...}, holdout: {...}} or None if not run yet."""
    try:
        r = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

    def side(b: dict) -> dict:
        if not b:
            return {}
        d = b.get("B_minus_A", {})
        return {"start": b["start"], "end": b["end"],
                "sharpe_a": b["A_rule"]["sharpe"], "sharpe_b": b["B_ml_blend"]["sharpe"],
                "diff_pct_yr": d.get("mean_diff_pct_per_year"), "t": d.get("t_stat"), "weeks": d.get("weeks")}

    return {"verdict": r["verdict"], "generated": r["generated"], "rule": r["rule"],
            "oos_accuracy": r.get("oos_accuracy"),
            "pre": side(r.get("pre_holdout", {})), "holdout": side(r.get("holdout", {}))}


def lines(g: dict | None) -> list[str]:
    """Plain-text rows for the dashboard."""
    if not g:
        return ["ยังไม่ได้ประเมิน: รัน python scripts/evaluate_ml_blend.py"]
    out = [f"Verdict: {g['verdict']} ({g['generated']})"]
    for name, b in (("ก่อน holdout", g["pre"]), ("holdout", g["holdout"])):
        if b and b.get("diff_pct_yr") is not None:
            out.append(f"{name} {b['start']}..{b['end']}: B-A {b['diff_pct_yr']:+.2f}%/yr (t {b['t']:.2f}), "
                       f"Sharpe A {b['sharpe_a']:.2f} / B {b['sharpe_b']:.2f}")
    return out
