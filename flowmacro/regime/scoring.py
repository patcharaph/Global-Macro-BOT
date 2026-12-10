"""Growth / inflation scores — ONE function for live and backtest (issue #11).

    raw (point-in-time, publication-dated) → calendar-daily ffill
      → normalise (5-year percentile or absolute scale)
      → drop indicators whose last publication is older than MAX_AGE_DAYS
      → tier-weighted growth_score / inflation_score

The weekly job scores today with this; scripts/backtest.py and the calibration
script score every Thursday with it, from the same data start, so a given date
gets the same score in both.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

from flowmacro.regime.indicators import INDICATORS, max_age_days, normalize
from flowmacro.regime.scorer import compute_scores

SCORE_DATA_START = "2005-01-01"   # same for live and backtest → same percentiles
DECISION_FREQ = "W-THU"

ReadFn = Callable[[str], pd.Series]   # series_id → publication-dated values


def read_raws(read: ReadFn) -> dict[str, pd.Series]:
    """{indicator name: publication-dated series} for every indicator with data."""
    out = {}
    for ind in INDICATORS:
        s = read(ind.series_id)
        if s is not None and not s.empty:
            out[ind.name] = s.dropna().sort_index()
    return out


def _daily(raw: pd.Series, end: pd.Timestamp | None) -> pd.Series:
    raw = raw[~raw.index.duplicated(keep="last")]
    idx = pd.date_range(raw.index[0], max(raw.index[-1], end) if end is not None else raw.index[-1], freq="D")
    return raw.reindex(raw.index.union(idx)).ffill().reindex(idx)


def _age_days(raw: pd.Series, idx: pd.DatetimeIndex) -> pd.Series:
    """Days since the latest publication on or before each date."""
    pub = pd.Series(raw.index, index=raw.index)
    pub = pub[~pub.index.duplicated(keep="last")]
    last = pub.reindex(pub.index.union(idx)).ffill().reindex(idx)
    return (idx.to_series() - last).dt.days


def score_daily(raws: dict[str, pd.Series], end=None, drop_stale: bool = True
                ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(scores, normalised, age) on a calendar-daily index up to `end`.

    scores: growth_score, inflation_score. Stale indicators are NaN in the
    normalised frame used for scoring (when drop_stale) and in `age` their
    value is the age in days.
    """
    end = pd.Timestamp(end) if end is not None else None
    by_name = {i.name: i for i in INDICATORS}
    normed, ages = {}, {}
    for name, raw in raws.items():
        ind = by_name[name]
        daily = _daily(raw, end)
        n = normalize(daily, ind, window_years=5)
        age = _age_days(raw, n.index)
        if drop_stale:
            n = n.where(age <= max_age_days(ind.series_id))
        normed[name], ages[name] = n, age
    norm = pd.DataFrame(normed)
    if end is not None:
        norm = norm.loc[:end]
    return compute_scores(norm), norm, pd.DataFrame(ages).reindex(norm.index)


def weekly_scores(raws: dict[str, pd.Series], start: str = "2010-01-01", end=None) -> pd.DataFrame:
    """Scores as known on each decision Thursday (the backtest/calibration input)."""
    scores, _, _ = score_daily(raws, end=end)
    return (scores.loc[start:].resample(DECISION_FREQ).last()
            .dropna(subset=["growth_score", "inflation_score"]))


def stale_report(raws: dict[str, pd.Series], asof) -> list[dict]:
    """Indicators left out of today's score: name, series, last publication, age."""
    asof = pd.Timestamp(asof)
    by_name = {i.name: i for i in INDICATORS}
    out = []
    for name, raw in raws.items():
        last = raw.index[raw.index <= asof]
        if not len(last):
            continue
        age = (asof - last[-1]).days
        lim = max_age_days(by_name[name].series_id)
        if age > lim:
            out.append({"name": name, "series_id": by_name[name].series_id,
                        "last_published": str(last[-1].date()), "age_days": age, "max_age_days": lim})
    missing = [i.name for i in INDICATORS if i.name not in raws]
    out += [{"name": m, "series_id": by_name[m].series_id, "last_published": None,
             "age_days": None, "max_age_days": max_age_days(by_name[m].series_id)} for m in missing]
    return out


def data_asof(raws: dict[str, pd.Series], asof, observed: dict[str, pd.Timestamp] | None = None) -> list[dict]:
    """One row per indicator: data (observation) date, publication date, age, stale.

    Publication dates come from the point-in-time series. Observation dates:
    `observed[series_id]` when given (the weekly job passes the latest stored
    observation for revised monthly/quarterly series), else publication date
    minus the series' fixed release lag.
    """
    from flowmacro.data.point_in_time import lag_days
    asof = pd.Timestamp(asof)
    observed = observed or {}
    rows = []
    for ind in INDICATORS:
        raw = raws.get(ind.name)
        pubs = raw.index[raw.index <= asof] if raw is not None else []
        if not len(pubs):
            rows.append({"name": ind.name, "series_id": ind.series_id, "observed": None,
                         "published": None, "age_days": None, "stale": True})
            continue
        pub = pubs[-1]
        obs = observed.get(ind.series_id)
        obs = pd.Timestamp(obs) if obs is not None else pub - pd.Timedelta(days=lag_days(ind.series_id))
        age = (asof - pub).days
        rows.append({"name": ind.name, "series_id": ind.series_id, "observed": obs.date(),
                     "published": pub.date(), "age_days": age, "stale": age > max_age_days(ind.series_id)})
    return rows
