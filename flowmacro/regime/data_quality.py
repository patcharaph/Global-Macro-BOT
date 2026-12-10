"""Data Quality for the 15 regime indicators (issue #23).

One rule everywhere: an indicator is "fresh" when its latest PUBLICATION is
within MAX_AGE_DAYS (the rule that keeps it in the growth/inflation score,
regime.scoring.data_asof), "stale" otherwise, "missing" when nothing is
stored. The dashboard's Data Quality tab, the Health page and the email's
"Data quality x/15" therefore always agree.

Ages count from publication, not from the observation date stored in
raw_series: a monthly series is normally 1-2 months behind its data date
(IPMAN for October is published mid-November), which the old observation-date
check flagged as stale.

Two numbers instead of one:
  completeness = indicators with any data / 15
  freshness    = fresh / indicators with data
  in_score     = fresh / 15  (what the regime score actually used)
"""
from datetime import date, timedelta

import pandas as pd

from flowmacro.regime.indicators import INDICATORS

FRESH, STALE, MISSING = "fresh", "stale", "missing"
_LOOKBACK_DAYS = 400   # enough to find the latest publication of a quarterly series


def indicator_rows(read=None, asof: date | None = None) -> list[dict]:
    """[{name, series_id, observed, published, age_days, status}] for every indicator."""
    from flowmacro.regime.scoring import data_asof, read_raws
    asof = asof or date.today()
    if read is None:
        from flowmacro.data.point_in_time import read_point_in_time
        start = str(asof - timedelta(days=_LOOKBACK_DAYS))
        read = lambda sid: read_point_in_time(sid, start=start, end=str(asof))  # noqa: E731
    rows = data_asof(read_raws(read), pd.Timestamp(asof))
    for r in rows:
        r["status"] = MISSING if r["published"] is None else (STALE if r["stale"] else FRESH)
    return rows


def summary(rows: list[dict]) -> dict:
    total = len(rows)
    present = sum(r["status"] != MISSING for r in rows)
    fresh = sum(r["status"] == FRESH for r in rows)
    return {"total": total, "present": present, "fresh": fresh,
            "missing": total - present, "stale": present - fresh,
            "completeness_pct": present / total * 100 if total else 0.0,
            "freshness_pct": fresh / present * 100 if present else 0.0,
            "in_score_pct": fresh / total * 100 if total else 0.0}


_LABEL = {FRESH: "✅ ใช้ในคะแนน", STALE: "🔴 เก่าเกิน - ไม่ใช้", MISSING: "⚫ ไม่มีข้อมูล"}


def table(rows: list[dict]) -> pd.DataFrame:
    """Display table, worst first."""
    order = {MISSING: 0, STALE: 1, FRESH: 2}
    rows = sorted(rows, key=lambda r: (order[r["status"]], -(r["age_days"] or 0)))
    return pd.DataFrame([{"Indicator": r["name"], "Series": r["series_id"],
                          "Data date": str(r["observed"] or "-"), "Published": str(r["published"] or "-"),
                          "Age (d)": r["age_days"], "Status": _LABEL[r["status"]]} for r in rows])


def headline(s: dict) -> tuple[str, str]:
    """(level, text): level is success / warning / error."""
    text = (f"Data Quality: {s['fresh']}/{s['total']} indicators ในคะแนน · "
            f"ความครบ {s['completeness_pct']:.0f}% ({s['missing']} ไม่มีข้อมูล) · "
            f"ความสด {s['freshness_pct']:.0f}% ({s['stale']} เก่าเกิน)")
    level = "success" if s["in_score_pct"] >= 90 else ("warning" if s["in_score_pct"] >= 70 else "error")
    return level, text
