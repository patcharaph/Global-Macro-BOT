"""End-to-end smoke test of the weekly job (issues #11, #13).

Runs flowmacro.scheduler.weekly.run() against an in-memory store and synthetic
data, with every network call mocked, and checks the email it sends. Catches
wiring errors in the ~600-line run() that unit tests of the parts cannot
(e.g. a name used before it is assigned, a renamed key).
"""
import zlib
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from flowmacro.portfolio.allocator import REGIME_WEIGHTS
from flowmacro.regime.indicators import INDICATORS

TODAY = date.today()
LAST_RUN = TODAY - timedelta(days=7)


class FakeStore:
    def __init__(self):
        rng = np.random.default_rng(7)
        self.data: dict[str, pd.Series] = {}
        days = pd.bdate_range("2023-01-02", TODAY - timedelta(days=1))
        tickers = sorted({a for w in REGIME_WEIGHTS.values() for a in w} | {"SPY", "AGG", "IEF", "EFA"})
        for t in tickers:
            self.data[t] = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(days)))), index=days)
        prev = {"SPY": 0.20, "QQQ": 0.10, "DBC": 0.15, "GLD": 0.10, "BTC-USD": 0.02}
        for a, w in prev.items():
            self.data[f"blend_weight_{a.lower().replace('-', '_')}"] = pd.Series([w], index=[pd.Timestamp(LAST_RUN)])
        self.data["paper_total_value"] = pd.Series([3000.0, 3010.0],
                                                       index=pd.to_datetime([LAST_RUN - timedelta(days=7), LAST_RUN]))
        self.data["regime_code"] = pd.Series([2.0], index=[pd.Timestamp(LAST_RUN)])
        for r, p in {"goldilocks": 0.30, "reflation": 0.45, "stagflation": 0.15, "deflation": 0.10}.items():
            self.data[f"regime_prob_{r}"] = pd.Series([p], index=[pd.Timestamp(LAST_RUN)])

    def read_series(self, series_id, start, end=None):
        s = self.data.get(series_id, pd.Series(dtype=float, index=pd.DatetimeIndex([])))
        s = s[s.index >= pd.Timestamp(start)]
        if end:
            s = s[s.index <= pd.Timestamp(end)]
        return s.rename(series_id)

    def upsert_series(self, series_id, data):
        old = self.data.get(series_id, pd.Series(dtype=float, index=pd.DatetimeIndex([])))
        new = pd.concat([old, data.astype(float)])
        self.data[series_id] = new[~new.index.duplicated(keep="last")].sort_index()
        return len(data)


def _pit(series_id, start, end=None, read=None):
    rng = np.random.default_rng(zlib.crc32(series_id.encode()))
    ind = next(i for i in INDICATORS if i.series_id == series_id)
    freq = {"IPMAN": "MS", "UNRATE": "MS", "cpi_yoy": "MS", "A191RL1Q225SBEA": "QS", "ICSA": "W-THU"}.get(
        series_id, "W-FRI" if ind.source == "cot" else "B")
    idx = pd.date_range("2005-01-01", TODAY - timedelta(days=1), freq=freq)
    return pd.Series(rng.normal(0, 1, len(idx)).cumsum() / 10 + 2, index=idx, name=series_id)


@pytest.fixture
def run_weekly():
    from flowmacro.scheduler import weekly
    from flowmacro.data import store
    from flowmacro.broker import paper_portfolio
    from flowmacro.thesis.generator import ThesisResult

    fake = FakeStore()
    sent = {}
    thesis = ThesisResult(TODAY, "REFLATION", 50.0, 60.0, 55.0, "ถือตามสัดส่วน", 3, "เหตุผล", "ความเสี่ยง")
    patches = [
        patch("flowmacro.scheduler.daily.run"),
        patch.object(weekly, "fetch_series", side_effect=RuntimeError("offline")),
        patch.object(weekly, "upsert_series", fake.upsert_series),
        patch.object(weekly, "read_series", fake.read_series),
        patch.object(weekly, "read_point_in_time", _pit),
        patch.object(weekly, "fetch_and_store_vintages", return_value=0),
        patch("flowmacro.data.sources.cot.fetch_cot_all", return_value={}),
        patch.object(store, "read_series", fake.read_series),
        patch.object(store, "upsert_series", fake.upsert_series),
        patch.object(store, "_client", MagicMock()),
        patch.object(paper_portfolio, "read_series", fake.read_series),
        patch.object(paper_portfolio, "upsert_series", fake.upsert_series),
        patch("flowmacro.strategy.ledger.record", side_effect=lambda *a, **k: {"net_return": None, "cost": None}),
        patch("flowmacro.strategy.ledger.last_row_before", return_value=None),
        patch("flowmacro.strategy.ledger.config_drawdown", return_value=0.0),
        patch("flowmacro.regime.ml_predictor.predict_ml", return_value=("REFLATION", 40.0)),
        patch("flowmacro.data.features_v2.build_features_v2", return_value=pd.DataFrame()),
        patch("flowmacro.thesis.generator.generate_thesis", return_value=thesis),
        patch("flowmacro.thesis.generator.save_thesis"),
        patch("flowmacro.alerts.gmail.send_alert", side_effect=lambda s, b: sent.update(subject=s, body=b)),
        patch("flowmacro.alerts.line.send_line"),
        patch("flowmacro.export.snapshot.write_from_store", return_value="public/latest.json"),
        patch("flowmacro.export.snapshot.write_weekly_email",
              side_effect=lambda s, b: sent.update(file=f"{s}\n\n{b}\n")),
    ]
    for name in dir(store):
        if name.startswith("upsert_") and name != "upsert_series":
            patches.append(patch.object(store, name, MagicMock()))
    for p in patches:
        p.start()
    try:
        yield lambda: (weekly.run(), sent)[1]
    finally:
        for p in reversed(patches):
            p.stop()


def test_weekly_run_sends_the_new_email(run_weekly):
    try:
        sent = run_weekly()
    except SystemExit as exc:   # run() exits 1 on any error and logs it
        pytest.fail(f"weekly.run() failed (exit {exc.code}) — see captured log")
    assert sent, "no email sent"
    subject, body = sent["subject"], sent["body"]
    assert subject.startswith("[FlowMacro")
    assert "สัญญาณ:" in subject and "เปลี่ยนพอร์ต" in subject
    for head in ("1) ACTION", "2) ความเชื่อมั่น", "3) เปลี่ยนอะไรจากสัปดาห์ก่อน", "4) สัดส่วนสุดท้าย",
                 "5) Data as-of", "6) อะไรจะทำให้เปลี่ยนมุมมอง", "7) ผลงานหลังหักต้นทุน", "8) AI thesis"):
        assert head in body
    # paper was updated from last week's weights, with a benchmark line
    # the dashboard copy is the same text
    assert sent["file"] == f"{subject}\n\n{body}\n"
    # prices cut at the last completed US session; the run is described (issue #25)
    assert "Prices: close of " in body and "Run: " in body
    assert "Paper (after costs)" in body and "60/40 SPY/AGG" in body
    # every indicator is listed with dates; data quality counted
    assert f"/{len(INDICATORS)} indicators in the score" in body
    # previous week's probabilities were found (seeded: GOLD 30 / REFL 45 / STAG 15 / DEFL 10)
    seeded = {"GOLDILOCKS": 30, "REFLATION": 45, "STAGFLATION": 15, "DEFLATION": 10}
    regime = subject.split(" | ")[1].split(" ")[0]
    assert f"from {seeded[regime]}%" in subject
    assert "no previous week" not in body


@pytest.mark.parametrize("enabled", [False, True])
def test_ml_shadow_and_portfolio_b_follow_the_switch(run_weekly, enabled):
    from flowmacro.scheduler import weekly
    from flowmacro.data import store
    with patch.object(weekly, "ML_SHADOW", enabled), \
         patch("flowmacro.regime.ml_predictor.predict_ml", return_value=("REFLATION", 40.0)) as ml:
        sent = run_weekly()
    assert ml.called is enabled
    assert store.upsert_paper_portfolio_ml.called is enabled     # Portfolio B row
    assert ("ML shadow:" in sent["body"]) is enabled


def test_second_run_same_week_is_skipped(run_weekly, monkeypatch):
    """Issue #30: two Friday crons; the run that finishes second sends nothing."""
    from flowmacro.scheduler import weekly
    monkeypatch.delenv(weekly.FORCE_ENV, raising=False)
    sent = run_weekly()
    assert sent.get("subject"), "first run should email"
    sent.clear()
    run_weekly()
    assert not sent, "second run in the same week must not email again"


def test_force_runs_again(run_weekly, monkeypatch):
    from flowmacro.scheduler import weekly
    sent = run_weekly()
    sent.clear()
    monkeypatch.setenv(weekly.FORCE_ENV, "true")
    assert run_weekly().get("subject"), "forced run should email again"


def test_failed_run_does_not_mark_the_week(run_weekly, monkeypatch):
    """A run that dies before the email leaves the week open for the backup cron."""
    from flowmacro.scheduler import weekly
    monkeypatch.delenv(weekly.FORCE_ENV, raising=False)
    with patch("flowmacro.alerts.line.send_line", side_effect=RuntimeError("LINE down")):
        with pytest.raises(SystemExit):
            run_weekly()
    marked = []
    monkeypatch.setattr(weekly, "mark_done", lambda w: marked.append(w))
    assert run_weekly().get("subject")
    assert marked, "the retry should complete and mark the week"
