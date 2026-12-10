"""Read reports/backtest_latest.json (written by scripts/backtest.py) for the
dashboard, so every "expected" figure and caption comes from one results file
with its date range (issue #12)."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import median

REPORT = Path(__file__).resolve().parents[2] / "reports" / "backtest_latest.json"


def load(path: Path = REPORT) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def expectation_markdown(r: dict) -> str:
    """Thai summary for the Paper Trading "expected return" box."""
    pre, hold = r["pre_holdout"], r["holdout"]
    s, b = pre["strategy"], pre["benchmark"]
    years = r.get("yearly_windows", [])
    rets = [w["return_pct"] for w in years]
    worst = min(years, key=lambda w: w["return_pct"]) if years else None
    best = max(years, key=lambda w: w["return_pct"]) if years else None
    conv = r["conventions"]
    lines = [
        f"**ผลจาก backtest จริง** ({r['config']}, {pre['start']} → {pre['end']}, "
        f"สร้าง {r['generated']} ด้วย `scripts/backtest.py`)",
        "",
        f"| | กลยุทธ์ | {conv['benchmark']} |",
        "|:--|:--:|:--:|",
        f"| CAGR | {s['cagr_pct']:.1f}%/ปี | {b['cagr_pct']:.1f}%/ปี |",
        f"| Sharpe | {s['sharpe']:.2f} | {b['sharpe']:.2f} |",
        f"| Max drawdown | {s['max_dd_pct']:.1f}% | {b['max_dd_pct']:.1f}% |",
    ]
    if years:
        lines += [
            f"| ปีแย่สุด | {worst['return_pct']:+.1f}% ({worst['year']}) | |",
            f"| ปีกลาง (median) | {median(rets):+.1f}% | |",
            f"| ปีดีสุด | {best['return_pct']:+.1f}% ({best['year']}) | |",
        ]
    if hold.get("strategy"):
        hs, hb = hold["strategy"], hold["benchmark"]
        lines += ["", f"Holdout {hold['start']} → {hold['end']} ({hs['weeks']} สัปดาห์, ไม่ได้ใช้จูน): "
                      f"กลยุทธ์ {_period_ret(hs):+.1f}% · {conv['benchmark']} {_period_ret(hb):+.1f}%"]
    o = r.get("overfitting", {})
    if "deflated_sharpe" in o:
        lines += [f"Deflated Sharpe {o['deflated_sharpe']['dsr']:.2f} · PBO {o['pbo']['pbo']:.2f} "
                  f"· trials ที่บันทึก {o['cumulative_trials_logged']} (ก่อน ธ.ค. 2026 ไม่ได้บันทึก)"]
    lines += ["", f"ต้นทุน {conv['cost']} · {conv['timing']} · ข้อมูล {conv['data']} · "
                  "ผลในอดีตไม่รับประกันอนาคต"]
    return "\n".join(lines)


def _period_ret(m: dict) -> float:
    """Total % return over the period, from CAGR and length in weeks."""
    return ((1 + m["cagr_pct"] / 100) ** (m["weeks"] / 52) - 1) * 100
