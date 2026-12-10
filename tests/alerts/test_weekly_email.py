"""Issue #13: weekly email format — snapshot + acceptance checks.

Regenerate the snapshot after an intended format change:
    UPDATE_SNAPSHOTS=1 python -m pytest tests/alerts/test_weekly_email.py
"""
import os
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from flowmacro.alerts.weekly_email import WeeklyEmailData, action_line, consistency_warnings, render

SNAPSHOT = Path(__file__).parent / "snapshots" / "weekly_email.txt"


def _data(**kw) -> WeeklyEmailData:
    base = WeeklyEmailData(
        run_date=date(2026, 12, 11),
        config_version="v1",
        regime="REFLATION",
        probs={"REFLATION": 0.514, "GOLDILOCKS": 0.313, "STAGFLATION": 0.096, "DEFLATION": 0.077},
        growth=74.6,
        inflation=55.0,
        weights={"SPY": 0.18, "EEM": 0.10, "DBC": 0.16, "GLD": 0.08, "QQQ": 0.05, "BTC-USD": 0.022, "Cash": 0.408},
        prev_regime="REFLATION",
        prev_probs={"REFLATION": 0.452, "GOLDILOCKS": 0.351, "STAGFLATION": 0.110, "DEFLATION": 0.087},
        prev_weights={"SPY": 0.17, "EEM": 0.12, "DBC": 0.15, "GLD": 0.08, "SLV": 0.02, "BTC-USD": 0.022, "Cash": 0.438},
        asset_returns={"SPY": 0.85, "EEM": -1.20, "DBC": 0.40, "GLD": 1.10, "SLV": 2.05, "BTC-USD": None},
        filter_effects=[{"stage": "trend overlay (dual)", "asset": "EEM", "before": 0.20, "after": 0.10},
                        {"stage": "trend overlay (dual)", "asset": "QQQ", "before": 0.10, "after": 0.05}],
        turnover=0.08,
        cost=0.0004,
        cost_label="0.1% round-trip (5 bps per side) on turnover",
        price_asof=date(2026, 12, 10),
        data_asof=[
            {"name": "yield_curve", "series_id": "T10Y2Y", "observed": date(2026, 12, 9),
             "published": date(2026, 12, 10), "age_days": 1, "stale": False},
            {"name": "industrial_production", "series_id": "IPMAN", "observed": date(2026, 10, 1),
             "published": date(2026, 11, 17), "age_days": 24, "stale": False},
            {"name": "cot_gold", "series_id": "cot_gold_netoi", "observed": date(2026, 12, 2),
             "published": date(2026, 12, 5), "age_days": 6, "stale": False},
            {"name": "spy_200ma", "series_id": "spy_200ma", "observed": date(2026, 6, 5),
             "published": date(2026, 6, 5), "age_days": 189, "stale": True},
        ],
        n_indicators_used=3,
        paper={"value": 2953.12, "week_pct": -0.42, "total_pct": -1.56, "cost_pct": 0.04, "max_dd_pct": 6.3,
               "since": "2026-06-12", "bench_week_pct": 0.31, "bench_total_pct": 2.10,
               "core_week_pct": 0.12, "core_total_pct": 1.05},
        thesis={"conviction": 3, "recommendation": "ไม่ควร position aggressively",
                "reasoning": "growth แข็งแต่เงินเฟ้อใกล้ 50", "risks": "regime อาจกลับเป็น GOLDILOCKS"},
        calibrated={"tau": 3.5, "p": 0.97},
        alert=False,
        alert_reason="routine weekly update — no regime change, confidence normal",
        technical=["V2 classifier: REFLATION (distance from centre 30.0 / 100)"],
    )
    return replace(base, **kw)


def test_snapshot():
    subject, body = render(_data())
    text = f"SUBJECT: {subject}\n\n{body}"
    if os.getenv("UPDATE_SNAPSHOTS") or not SNAPSHOT.exists():
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(text, encoding="utf-8")
    assert text == SNAPSHOT.read_text(encoding="utf-8")


def test_one_confidence_definition_in_subject_and_body():
    subject, body = render(_data())
    assert "REFLATION (p=51%, up 6pp from 45%)" in subject
    assert "สัญญาณ: กลาง" in subject
    assert "REFLATION 51.4% | ห่างจากอันดับ 2 (GOLDILOCKS 31.3%) 20.1pp" in body
    # the V2 distance figure only appears among the technical details, labelled
    assert body.index("V2 classifier") > body.index("Technical details")
    assert "30%" not in subject


def test_sections_present_in_order():
    _, body = render(_data())
    heads = ["1) ACTION", "2) ความเชื่อมั่น", "3) เปลี่ยนอะไรจากสัปดาห์ก่อน", "4) สัดส่วนสุดท้าย",
             "5) Data as-of", "6) อะไรจะทำให้เปลี่ยนมุมมอง", "7) ผลงานหลังหักต้นทุน", "8) AI thesis",
             "Technical details"]
    pos = [body.index(h) for h in heads]
    assert pos == sorted(pos)


def test_paper_returns_match_allocation_rows_and_missing_price_is_shown():
    _, body = render(_data())
    alloc = body[body.index("4) สัดส่วนสุดท้าย"):body.index("5) Data as-of")]
    assert "BTC  Bitcoin" in alloc and "ไม่มีข้อมูล" in alloc     # held, no price → shown, not dropped
    assert "SLV  Silver" in alloc and "+2.05%" in alloc            # held last week, sold now → still listed
    assert "QQQ  Nasdaq 100" in alloc                             # new this week → no return ("-")


def test_as_of_lists_data_and_publication_dates_and_stale():
    _, body = render(_data())
    asof = body[body.index("5) Data as-of"):body.index("6) ")]
    assert "Prices: close of 2026-12-10" in asof
    assert "IPMAN" in asof and "2026-10-01" in asof and "2026-11-17" in asof
    assert "cot_gold_netoi" in asof and "2026-12-02" in asof and "2026-12-05" in asof
    assert "STALE - not scored" in asof
    assert "Data quality: 3/4 indicators" in asof


def test_benchmark_and_core_in_performance():
    _, body = render(_data())
    perf = body[body.index("7) "):body.index("8) ")]
    assert "60/40 SPY/AGG" in perf and "+0.31%" in perf and "+2.10%" in perf
    assert "Core mix" in perf and "max drawdown 6.3%" in perf


def test_what_would_change_names_thresholds():
    _, body = render(_data())
    sec = body[body.index("6) "):body.index("7) ")]
    assert "Growth 74.6: ต่ำกว่า 50 (-24.6) -> STAGFLATION" in sec
    assert "Inflation 55.0: ต่ำกว่า 50 (-5.0) -> GOLDILOCKS" in sec


def test_low_conviction_thesis_vs_moderate_signal_warns():
    d = _data()
    assert consistency_warnings(d)          # conviction 3 but signal กลาง
    _, body = render(d)
    assert body.count("! AI thesis มั่นใจต่ำ (3/10)") == 2    # in section 2 and with the thesis
    weak = _data(probs={"REFLATION": 0.36, "GOLDILOCKS": 0.33, "STAGFLATION": 0.16, "DEFLATION": 0.15})
    assert not consistency_warnings(weak)
    assert action_line(weak).startswith("สัญญาณอ่อน")


def test_action_keep_when_turnover_small():
    assert action_line(_data(turnover=0.01)).startswith("คงพอร์ตเดิม")
    assert "เพิ่ม" in action_line(_data())


def test_weekly_email_file_round_trip(tmp_path):
    from flowmacro.export.snapshot import write_weekly_email
    subject, body = render(_data())
    path = write_weekly_email(subject, body, tmp_path / "public" / "weekly_email.txt")
    assert path.read_text(encoding="utf-8") == f"{subject}\n\n{body}\n"
