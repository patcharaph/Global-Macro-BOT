"""Point-in-time views of indicator series (issue #7).

Every stored series is indexed by OBSERVATION date (FRED GDP for 2026-07-01,
COT as-of Tuesday, ...). Forward-filling that index lets a backtest "know" a
number weeks before it was published, and FRED's latest vintage also carries
revisions nobody had at the time.

read_point_in_time() re-indexes a series by the date it became AVAILABLE:

* Revised monthly/quarterly FRED series use ALFRED first-release vintages,
  stored by the weekly job as `pit_<series_id>` (index = release date,
  value = first published value). Without that, a conservative fixed lag.
* Everything else gets a fixed publication lag (daily FRED +1 day, jobless
  claims +5, COT Tuesday as-of → Friday release +3, prices 0).

The live weekly job and the backtests both read through here, so a backtest
sees each value on the same day the live system would have.
"""
from __future__ import annotations

from datetime import date
from typing import Callable

import pandas as pd
from loguru import logger

# Revised FRED series: use ALFRED first releases (exact dates + unrevised values)
VINTAGE_SERIES: tuple[str, ...] = ("IPMAN", "UNRATE", "CPIAUCSL", "A191RL1Q225SBEA")

# Conservative observation→availability lags (calendar days) used when no
# vintage data is stored, and as a sanity cap for ALFRED's earliest vintages.
FALLBACK_LAG_DAYS: dict[str, int] = {
    "IPMAN": 48,               # ~mid-month+1 (Fed G.17)
    "UNRATE": 38,              # first Friday of month+1 (BLS)
    "CPIAUCSL": 45,            # ~10th–15th of month+1 (BLS)
    "cpi_yoy": 45,
    "A191RL1Q225SBEA": 120,    # advance estimate ~30d after quarter end (obs = quarter start)
}
FIXED_LAG_DAYS: dict[str, int] = {
    "T10Y2Y": 1, "BAA10Y": 1, "T5YIE": 1,   # daily FRED, posted next business day
    "ICSA": 5,                                # week ending Saturday → Thursday release
    "cot_sp500_net": 3, "cot_treasury10y_net": 3,
    "cot_gold_net": 3, "cot_crude_net": 3,    # Tuesday as-of → Friday release
    "cot_sp500_netoi": 3, "cot_treasury10y_netoi": 3,
    "cot_gold_netoi": 3, "cot_crude_netoi": 3,
}

ReadFn = Callable[..., pd.Series]


def pit_series_id(series_id: str) -> str:
    return f"pit_{series_id}"


def lag_days(series_id: str) -> int:
    return FIXED_LAG_DAYS.get(series_id, FALLBACK_LAG_DAYS.get(series_id, 0))


def shift_to_available(raw: pd.Series, days: int) -> pd.Series:
    """Re-index observations to observation date + `days`."""
    if raw.empty or days == 0:
        return raw
    out = raw.copy()
    out.index = out.index + pd.Timedelta(days=days)
    return out


def first_releases(vintages: pd.DataFrame, series_id: str) -> pd.Series:
    """ALFRED all-releases frame → first published value, indexed by release date.

    vintages: columns realtime_start, date, value (fredapi get_series_all_releases).
    Observations whose first vintage is implausibly late (ALFRED's earliest
    vintage covers decades at once) are dated obs + fallback lag instead.
    """
    df = vintages.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["realtime_start"] = pd.to_datetime(df["realtime_start"])
    df = df.dropna(subset=["value"]).sort_values("realtime_start")
    first = df.groupby("date", as_index=True).first()
    fallback = pd.Timedelta(days=FALLBACK_LAG_DAYS.get(series_id, 45))
    released = first["realtime_start"].where(
        first["realtime_start"] - first.index <= 2 * fallback, first.index + fallback
    )
    out = pd.Series(first["value"].astype(float).values, index=pd.DatetimeIndex(released.values))
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out.rename(pit_series_id(series_id))


def first_release_yoy(vintages: pd.DataFrame, series_id: str = "CPIAUCSL") -> pd.Series:
    """YoY % from first-release levels, dated at the release of the newer month."""
    df = vintages.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["realtime_start"] = pd.to_datetime(df["realtime_start"])
    first = df.dropna(subset=["value"]).sort_values("realtime_start").groupby("date").first()
    yoy = (first["value"].astype(float).pct_change(12) * 100).dropna()
    fallback = pd.Timedelta(days=FALLBACK_LAG_DAYS["cpi_yoy"])
    rel = first.loc[yoy.index, "realtime_start"]
    rel = rel.where(rel - yoy.index <= 2 * fallback, yoy.index + fallback)
    out = pd.Series(yoy.values, index=pd.DatetimeIndex(rel.values))
    return out[~out.index.duplicated(keep="last")].sort_index().rename(pit_series_id("cpi_yoy"))


def read_point_in_time(
    series_id: str,
    start: str,
    end: str | None = None,
    read: ReadFn | None = None,
) -> pd.Series:
    """Series indexed by the date each value became available.

    Values dated after `end` (or after today) are dropped: they were not yet
    known. `read(series_id, start=..., end=...)` defaults to store.read_series.
    """
    if read is None:
        from flowmacro.data.store import read_series as read
    cutoff = pd.Timestamp(end) if end else pd.Timestamp(date.today())

    if series_id in VINTAGE_SERIES or series_id == "cpi_yoy":
        try:
            pit = read(pit_series_id(series_id), start=start)
        except Exception as exc:
            logger.warning(f"point-in-time: {pit_series_id(series_id)} unreadable ({exc}) — fixed lag")
            pit = pd.Series(dtype=float)
        if not pit.empty:
            return pit[pit.index <= cutoff].rename(series_id)

    raw = read(series_id, start=start)
    if raw.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]), name=series_id)
    out = shift_to_available(raw, lag_days(series_id))
    return out[out.index <= cutoff].rename(series_id)


def fetch_and_store_vintages(start: str = "2004-01-01") -> dict[str, int]:
    """Weekly job: refresh pit_* series from ALFRED. Returns rows written per id."""
    from fredapi import Fred
    from flowmacro.config import settings
    from flowmacro.data.store import upsert_series

    fred = Fred(api_key=settings.fred_api_key)
    written: dict[str, int] = {}
    for sid in VINTAGE_SERIES:
        try:
            vintages = fred.get_series_all_releases(sid)
            vintages = vintages[pd.to_datetime(vintages["date"]) >= pd.Timestamp(start)]
            written[pit_series_id(sid)] = upsert_series(pit_series_id(sid), first_releases(vintages, sid))
            if sid == "CPIAUCSL":
                written[pit_series_id("cpi_yoy")] = upsert_series(
                    pit_series_id("cpi_yoy"), first_release_yoy(vintages)
                )
        except Exception as exc:
            logger.warning(f"ALFRED {sid} skipped: {exc}")
    return written
