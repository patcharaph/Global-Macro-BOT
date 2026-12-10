"""When a job should have run, when it did, and which prices it may use (issue #25).

GitHub Actions starts scheduled workflows late, and late more and more often
(weekly job: 1-3 h in August, 12.5 h on 2026-12-04; some daily runs were
dropped). Two consequences handled here:

1. A late weekly run can start after the US open. Its latest stored bar is
   then an intraday price for Friday, while the backtest decides on the
   Thursday close. last_closed_session() gives the last COMPLETED US session,
   and the weekly job cuts its prices there, so a late run decides on the
   same close an on-time run would have.
2. The delay is recorded (latest.json "run", email technical details), so it
   is visible instead of inferred from Actions logs.
"""
from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

NEW_YORK = ZoneInfo("America/New_York")
_CLOSE_SETTLED = time(16, 30)   # closing prints are in by 16:30 ET


def last_closed_session(now: datetime | None = None) -> pd.Timestamp:
    """Date of the most recent US weekday whose close has happened (holidays are
    simply days without a bar, so prices.loc[:date] still works)."""
    ny = (now or datetime.now(timezone.utc)).astimezone(NEW_YORK)
    d = ny.date()
    if ny.weekday() >= 5 or ny.time() < _CLOSE_SETTLED:
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return pd.Timestamp(d)


def decision_week(session: pd.Timestamp) -> pd.Timestamp:
    """Monday of the ISO week of a decision session: the key the weekly job's
    duplicate guard uses (issue #30). A Thursday-close run and a run that
    slipped past Friday's close fall in the same week, so the second is
    recognised as a duplicate; next Thursday's close starts a new week."""
    d = pd.Timestamp(session).normalize()
    return d - pd.Timedelta(days=d.weekday())


def scheduled_for(cron: str, now: datetime) -> datetime | None:
    """Latest time <= now matching a GitHub cron "M H * * D" (UTC; D may be *).
    None for anything fancier (ranges, lists, steps)."""
    try:
        minute, hour, dom, month, dow = cron.split()
        m, h = int(minute), int(hour)
    except (ValueError, AttributeError):
        return None
    if dom != "*" or month != "*" or not (dow == "*" or dow.isdigit()):
        return None
    now = now.astimezone(timezone.utc)
    for back in range(8):
        day = (now - timedelta(days=back)).date()
        t = datetime(day.year, day.month, day.day, h, m, tzinfo=timezone.utc)
        cron_dow = (t.weekday() + 1) % 7        # cron: 0 = Sunday
        if t <= now and (dow == "*" or int(dow) == cron_dow):
            return t
    return None


def run_info(started: datetime, finished: datetime | None = None, *,
             trigger: str | None = None, cron: str | None = None) -> dict:
    """Recorded in latest.json and the email. Times in UTC ISO format."""
    import os
    trigger = trigger if trigger is not None else os.getenv("FLOWMACRO_TRIGGER") or "manual"
    cron = cron if cron is not None else os.getenv("FLOWMACRO_SCHEDULE") or None
    sched = scheduled_for(cron, started) if (cron and trigger == "schedule") else None
    iso = lambda t: t.astimezone(timezone.utc).isoformat(timespec="seconds") if t else None  # noqa: E731
    return {"trigger": trigger, "cron": cron, "scheduled_for": iso(sched),
            "started_at": iso(started), "finished_at": iso(finished),
            "delay_minutes": round((started - sched).total_seconds() / 60) if sched else None}


def describe(info: dict) -> str:
    if info.get("delay_minutes") is None:
        return f"Run: {info['trigger']}, started {info['started_at']}"
    h, m = divmod(info["delay_minutes"], 60)
    return f"Run: scheduled {info['scheduled_for']}, started {info['started_at']} ({h}h{m:02d}m late)"
