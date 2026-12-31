"""Public JSON snapshot: what the latest recommendation is and how fresh its data is.

The Streamlit app sits behind a login, so nothing outside can check which data
a week's recommendation was built on (issue #6). The daily and weekly jobs call
write_from_store(); the GitHub Actions workflows commit public/latest.json, so
anyone can read it at

    https://raw.githubusercontent.com/patcharaph/Global-Macro-BOT/main/public/latest.json

Everything is read back from Supabase (the same source the dashboard uses), so
the file never shows numbers the stored history does not. No keys or
credentials are written.
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pandas as pd

from flowmacro.data.point_in_time import read_point_in_time
from flowmacro.regime.indicators import MAX_AGE_DAYS, STALE_THRESHOLD_DAYS, stale_threshold

BANGKOK = ZoneInfo("Asia/Bangkok")
SCHEMA_VERSION = 1
PUBLIC_JSON = Path(__file__).resolve().parents[2] / "public" / "latest.json"
WEEKLY_EMAIL_TXT = PUBLIC_JSON.parent / "weekly_email.txt"


def write_weekly_email(subject: str, body: str, path: Path = WEEKLY_EMAIL_TXT) -> Path:
    """The last weekly email, committed by the workflow and shown on the dashboard (issue #13)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{subject}\n\n{body}\n", encoding="utf-8")
    return path

_REGIME_NAME = {1: "GOLDILOCKS", 2: "REFLATION", 3: "STAGFLATION", 4: "DEFLATION", 0: "TRANSITIONING"}
_PROB_SERIES = {
    "GOLDILOCKS": "regime_prob_goldilocks",
    "REFLATION": "regime_prob_reflation",
    "STAGFLATION": "regime_prob_stagflation",
    "DEFLATION": "regime_prob_deflation",
}
_LOOKBACK_DAYS = 400  # covers quarterly GDP (threshold 110d) with room to spare

ReadFn = Callable[[str, str], pd.Series]


def _source_of(series_id: str) -> str:
    if series_id.startswith("cot_"):
        return "cftc"
    if series_id in {"regime_code", "regime_confidence", "growth_score", "inflation_score"}:
        return "pipeline"
    if series_id in {"copper_gold", "spy_200ma", "dxy_trend"}:
        return "yfinance (derived)"
    if series_id == "BTC-USD":
        return "yfinance"   # Binance fallback only (issue #33)
    if series_id in _price_tickers():
        return "yfinance"
    return "fred"


def _price_tickers() -> list[str]:
    from flowmacro.portfolio.allocator import REGIME_WEIGHTS
    return sorted({t for w in REGIME_WEIGHTS.values() for t in w})


def tracked_series() -> list[str]:
    """Indicator inputs, pipeline outputs and every allocatable asset's price."""
    return sorted(set(MAX_AGE_DAYS) | set(STALE_THRESHOLD_DAYS) | set(_price_tickers()))


def _last(read: ReadFn, sid: str, start: str) -> tuple[date | None, float | None]:
    try:
        s = read(sid, start).dropna()
    except Exception:
        return None, None
    if s.empty:
        return None, None
    return s.index[-1].date(), float(s.iloc[-1])


def _published(read: ReadFn, sid: str, start: str, today: date) -> date | None:
    """Latest publication date known on `today` (same source as the regime score)."""
    try:
        s = read_point_in_time(sid, start=start, end=str(today), read=read).dropna()
    except Exception:
        return None
    return s.index[-1].date() if not s.empty else None


def build_snapshot(read: ReadFn, today: date, job: str, generated_at: datetime | None = None) -> dict[str, Any]:
    """Assemble the snapshot dict. `read(series_id, start)` returns a dated Series."""
    start = str(today - timedelta(days=_LOOKBACK_DAYS))
    generated_at = generated_at or datetime.now(BANGKOK)

    series: dict[str, dict[str, Any]] = {}
    for sid in tracked_series():
        as_of, _ = _last(read, sid, start)
        if sid in MAX_AGE_DAYS:
            # Indicators: age since publication, the rule the score uses (issue #23).
            # By observation date GDP and IPMAN were "stale" on their release day.
            max_age = MAX_AGE_DAYS[sid]
            published = _published(read, sid, start, today) if as_of else None
        else:
            max_age = stale_threshold(sid)
            published = as_of
        age = (today - published).days if published else None
        series[sid] = {
            "source": _source_of(sid),
            "as_of": as_of.isoformat() if as_of else None,
            "published": published.isoformat() if published else None,
            "age_days": age,
            "max_age_days": max_age,
            "fresh": age is not None and age <= max_age,
        }
    n_fresh = sum(1 for v in series.values() if v["fresh"])

    run_date, code = _last(read, "regime_code", start)
    _, conf = _last(read, "regime_confidence", start)
    _, v2_code = _last(read, "regime_v2_code", start)
    _, v2_dist = _last(read, "regime_v2_distance", start)

    def _on_run_date(sid: str) -> float | None:
        d, v = _last(read, sid, start)
        return v if (d is not None and d == run_date) else None

    probs = {r: _on_run_date(sid) for r, sid in _PROB_SERIES.items()}
    weights = {
        t: w for t in _price_tickers()
        if (w := _on_run_date(f"blend_weight_{t.lower().replace('-', '_')}")) is not None and w > 0.0005
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at.astimezone(BANGKOK).isoformat(timespec="seconds"),
        "job": job,
        "recommendation": {
            "run_date": run_date.isoformat() if run_date else None,
            "regime": _REGIME_NAME.get(int(code)) if code is not None else None,
            "v3_dominant_prob_pct": round(conf, 1) if conf is not None else None,
            "v2_classifier": _REGIME_NAME.get(int(v2_code)) if v2_code is not None else None,
            "v2_distance": round(v2_dist, 1) if v2_dist is not None else None,
            "regime_probabilities": {r: round(p, 4) for r, p in probs.items() if p is not None},
            "weights_after_filters": {t: round(w, 4) for t, w in sorted(weights.items())},
            "cash": round(1.0 - sum(weights.values()), 4) if weights else None,
        },
        "data_freshness": {
            "score_pct": round(100.0 * n_fresh / len(series), 1) if series else None,
            "fresh": n_fresh,
            "total": len(series),
            "stale": sorted(k for k, v in series.items() if not v["fresh"]),
            "series": series,
        },
        "labels": {
            "regime": "V3 dominant regime (highest softmax probability) — drives the allocation",
            "v3_dominant_prob_pct": "Probability of that regime, 0–100",
            "v2_distance": "V2 classifier |growth-50| + |inflation-50|, 0–100 (secondary)",
            "as_of": "Date of the latest stored observation (not its release date)",
            "published": "Date the latest value became available; age_days counts from here",
        },
        "disclaimer": "Research output, not investment advice.",
    }


def write_snapshot(data: dict[str, Any], path: Path = PUBLIC_JSON) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def write_from_store(job: str, today: date | None = None, path: Path = PUBLIC_JSON,
                     run: dict | None = None) -> Path:
    """Build from Supabase and write. Called at the end of the daily/weekly jobs."""
    from flowmacro.data.store import read_series
    today = today or datetime.now(BANGKOK).date()
    data = build_snapshot(lambda sid, start: read_series(sid, start=start), today, job)
    if data["data_freshness"]["fresh"] == 0 and data["recommendation"]["run_date"] is None:
        # Every read failed (e.g. Supabase DNS outage): keep the last good file.
        raise RuntimeError("snapshot: no series readable — not overwriting public/latest.json")
    if run:
        data["run"] = run      # scheduled vs actual start (issue #25)
    return write_snapshot(data, path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Write public/latest.json from Supabase")
    ap.add_argument("--job", default="manual")
    ap.add_argument("--out", type=Path, default=PUBLIC_JSON)
    args = ap.parse_args()
    print(write_from_store(args.job, path=args.out))
