"""Issue #25: late GitHub runs — record the delay; never decide on an intraday bar."""
from datetime import datetime, timezone

import pandas as pd

from flowmacro.scheduler import run_timing as rt

UTC = timezone.utc


def test_last_closed_session_on_friday():
    # 08:07 Bangkok Fri = 01:07 UTC Fri = Thu 21:07 ET -> Thursday close
    assert rt.last_closed_session(datetime(2026, 12, 11, 1, 7, tzinfo=UTC)) == pd.Timestamp("2026-12-10")
    # 12.5 h late: 13:37 UTC Fri = 08:37 ET, before the open -> still Thursday
    assert rt.last_closed_session(datetime(2026, 12, 11, 13, 37, tzinfo=UTC)) == pd.Timestamp("2026-12-10")
    # after the open, before the close -> Thursday, never Friday's intraday bar
    assert rt.last_closed_session(datetime(2026, 12, 11, 16, 0, tzinfo=UTC)) == pd.Timestamp("2026-12-10")
    # after Friday's close settles -> Friday
    assert rt.last_closed_session(datetime(2026, 12, 11, 21, 45, tzinfo=UTC)) == pd.Timestamp("2026-12-11")


def test_last_closed_session_weekend_and_monday_morning():
    assert rt.last_closed_session(datetime(2026, 12, 13, 12, 0, tzinfo=UTC)) == pd.Timestamp("2026-12-11")  # Sun
    assert rt.last_closed_session(datetime(2026, 12, 14, 10, 0, tzinfo=UTC)) == pd.Timestamp("2026-12-11")  # Mon pre-open


def test_scheduled_for_and_delay():
    started = datetime(2026, 12, 4, 13, 29, 25, tzinfo=UTC)          # the real 2026-12-04 run
    assert rt.scheduled_for("0 1 * * 5", started) == datetime(2026, 12, 4, 1, 0, tzinfo=UTC)
    assert rt.scheduled_for("7 1 * * *", datetime(2026, 12, 9, 0, 30, tzinfo=UTC)) == datetime(2026, 12, 8, 1, 7, tzinfo=UTC)
    assert rt.scheduled_for("*/5 * * * *", started) is None
    info = rt.run_info(started, trigger="schedule", cron="0 1 * * 5")
    assert info["delay_minutes"] == 749
    assert "12h29m late" in rt.describe(info)


def test_manual_run_has_no_delay():
    info = rt.run_info(datetime(2026, 12, 10, 3, 0, tzinfo=UTC), trigger="workflow_dispatch", cron="")
    assert info["delay_minutes"] is None and info["scheduled_for"] is None
    assert rt.describe(info).startswith("Run: workflow_dispatch")


def test_decision_week_groups_thursday_and_friday_sessions():
    """Issue #30: duplicate guard key."""
    import pandas as pd
    from flowmacro.scheduler.run_timing import decision_week
    thu, fri = pd.Timestamp("2026-12-10"), pd.Timestamp("2026-12-11")
    assert decision_week(thu) == decision_week(fri) == pd.Timestamp("2026-12-07")
    assert decision_week(pd.Timestamp("2026-12-17")) == pd.Timestamp("2026-12-14")


def test_guard_read_error_means_run(monkeypatch):
    import pandas as pd
    from flowmacro.scheduler import weekly

    def boom(*a, **k):
        raise ConnectionError("supabase down")
    monkeypatch.setattr(weekly, "read_series", boom)
    assert weekly.already_done(pd.Timestamp("2026-12-07")) is False
