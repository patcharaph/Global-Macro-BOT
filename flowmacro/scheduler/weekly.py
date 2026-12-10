import os
import sys
from datetime import date, timedelta
import pandas as pd
from loguru import logger
from flowmacro.data.sources.fred import fetch_series
from flowmacro.data.store import upsert_series, read_series
from flowmacro.data.point_in_time import fetch_and_store_vintages, read_point_in_time
from flowmacro.regime.scoring import SCORE_DATA_START, read_raws, score_daily, stale_report
from flowmacro.regime.classifier import classify
from flowmacro.regime.probabilities import compute_regime_probabilities, dominant_regime
from flowmacro.portfolio.allocator import REGIME_WEIGHTS, compute_blended_weights
from flowmacro.portfolio.momentum_filter import apply_momentum_filter
from flowmacro.portfolio.vol_targeting import apply_vol_targeting
from flowmacro.portfolio.rebalance import needs_rebalance, compute_trades
from flowmacro.strategy import config as strategy_config

_FRED_SERIES = [
    "T10Y2Y", "BAA10Y", "T5YIE", "ICSA",
    "IPMAN", "UNRATE", "A191RL1Q225SBEA", "CPIAUCSL",
]
_COT_SERIES = [
    "cot_sp500_net", "cot_treasury10y_net",
    "cot_gold_net",  "cot_crude_net",
    # net / open interest — what the regime score uses (issue #11)
    "cot_sp500_netoi", "cot_treasury10y_netoi",
    "cot_gold_netoi",  "cot_crude_netoi",
]

_START_FETCH = "2005-01-01"
_START_COT = str(date.today().year - 1) + "-01-01"  # previous + current year

_REGIME_CODE = {
    "GOLDILOCKS": 1, "REFLATION": 2,
    "STAGFLATION": 3, "DEFLATION": 4, "TRANSITIONING": 0,
}
_REGIME_NAME = {v: k for k, v in _REGIME_CODE.items()}

# Applies to the V3 dominant probability (%), the canonical confidence since
# issue #5. 40% is where the dashboard's signal strength turns WEAK
# ((p - 25) / 75 < 20%), so email, LINE and dashboard agree on "low".
# (The old 25.0 threshold was for the V2 distance-from-centre figure.)
_LOW_CONFIDENCE_THRESHOLD = 40.0
_USE_ML_V2 = False   # flip to True after graduation + promote_model_v2.py
# ML v1 shadow + Portfolio B (ML blend). Off since 2026-12-10: the blend did not
# beat the rule-based portfolio out of sample (scripts/evaluate_ml_blend.py).
# features_v2 keep being collected for future research.
ML_SHADOW = os.getenv("FLOWMACRO_ML_SHADOW", "false").lower() == "true"

# Live trading gate — set FLOWMACRO_LIVE_TRADING=true in GitHub Actions secrets to enable
# Requires: IB Gateway running + IBKR_HOST/IBKR_PORT/IBKR_CLIENT_ID env vars
import os as _os
_LIVE_TRADING   = _os.getenv("FLOWMACRO_LIVE_TRADING", "").lower() == "true"
_LIVE_DRY_RUN   = _os.getenv("FLOWMACRO_DRY_RUN", "").lower() == "true"  # connect but don't submit



def _config_drawdown(cfg) -> float | None:
    """Ledger drawdown for configs with drawdown control. Fail-closed: if the
    ledger cannot be read, assume the deepest step applies (issue #10)."""
    if not cfg.dd_steps:
        return None
    try:
        from flowmacro.strategy import ledger
        return ledger.config_drawdown(cfg.version)
    except Exception as exc:
        logger.warning(f"drawdown control: ledger unreadable for {cfg.version} ({exc}) — using deepest step")
        return 1.0

def _previous_regime() -> str | None:
    """Read last stored regime from Supabase. Returns regime name or None."""
    try:
        yesterday = str(date.today() - timedelta(days=1))
        series = read_series("regime_code", start="2019-01-01", end=yesterday)
        if series.empty:
            return None
        last_val = series.dropna().iloc[-1]
        return _REGIME_NAME.get(int(last_val))
    except Exception as exc:
        logger.warning(f"Could not read previous regime: {exc}")
        return "UNKNOWN"


def _should_alert(regime: str, confidence: float, previous: str | None) -> tuple[bool, str]:
    """Return (should_send, reason).

    should_send only controls the [ALERT] vs [Update] subject tag — the weekly
    job sends an email every Friday regardless (see run(), step 6). Every branch
    returns a reason that is true on its own terms; never assert "no regime
    change" / "confidence normal" when that genuinely isn't known (UNKNOWN
    previous-regime read failure, NaN confidence).
    """
    if previous == "UNKNOWN":
        return True, "previous regime unknown — Supabase read failed, cannot verify if it changed"
    if previous is None:
        return True, "first run — no previous regime recorded"
    if pd.isna(confidence):
        return True, "confidence is NaN — growth/inflation score unavailable this week"
    if regime != previous:
        return True, f"regime changed: {previous} → {regime}"
    if confidence < _LOW_CONFIDENCE_THRESHOLD:
        return True, f"low confidence: {confidence:.1f}%"
    return False, "routine weekly update — no regime change, confidence normal"


# Duplicate guard (issue #30): the workflow has two Friday crons because
# GitHub drops or delays scheduled runs; whichever completes first marks the
# decision week done and the other exits without emailing or trading again.
DONE_SERIES = "weekly_run_done"
FORCE_ENV = "FLOWMACRO_FORCE_WEEKLY"


def already_done(week: pd.Timestamp) -> bool:
    """True if a weekly run already completed for this decision week. A read
    error counts as not done: a duplicate email beats a missed week."""
    try:
        done = read_series(DONE_SERIES, start=str(week.date()))
        return bool(len(done)) and week in done.index
    except Exception as exc:
        logger.warning(f"Duplicate guard: could not read {DONE_SERIES} ({exc}); running")
        return False


def mark_done(week: pd.Timestamp) -> None:
    try:
        upsert_series(DONE_SERIES, pd.Series([1.0], index=[week]))
    except Exception as exc:
        logger.warning(f"Duplicate guard: could not mark week {week.date()} done ({exc})")


def run() -> None:
    logger.info("Weekly job: start")
    from datetime import datetime as _dt, timezone as _tz
    from flowmacro.scheduler import run_timing
    _started = _dt.now(_tz.utc)
    _week = run_timing.decision_week(run_timing.last_closed_session(_started))
    if os.getenv(FORCE_ENV, "").lower() == "true":
        logger.info(f"{FORCE_ENV}=true: running even if week {_week.date()} is done")
    elif already_done(_week):
        logger.info(f"Weekly job: week of {_week.date()} already done by an earlier run; "
                    f"nothing to do (set {FORCE_ENV}=true to run again)")
        return
    try:
        # 1. Run daily job first (update prices + derived indicators)
        from flowmacro.scheduler.daily import run as daily_run
        daily_run()

        # 2. Fetch and store FRED indicators
        for series_id in _FRED_SERIES:
            try:
                data = fetch_series(series_id, start=_START_FETCH)
                upsert_series(series_id, data.dropna())
            except Exception as exc:
                logger.warning(f"FRED {series_id} skipped: {exc}")

        # 2b. Fetch and store COT indicators
        #     One download per year for all series. The first run after #11
        #     backfills the net/OI series from SCORE_DATA_START (≈ 20 files).
        from flowmacro.data.sources.cot import fetch_cot_all
        try:
            _have = read_series("cot_sp500_netoi", start=SCORE_DATA_START)
            _cot_start = _START_COT if len(_have) > 52 * 15 else SCORE_DATA_START
            for cot_id, cot_data in fetch_cot_all(_cot_start, series_ids=_COT_SERIES).items():
                upsert_series(cot_id, cot_data)
        except Exception as exc:
            logger.warning(f"COT skipped: {exc}")

        # 2c. ALFRED first releases (pit_* series) for revised monthly/quarterly
        #     FRED data, so values are dated by publication, not observation (#7)
        try:
            logger.info(f"ALFRED vintages stored: {fetch_and_store_vintages()}")
        except Exception as exc:
            logger.warning(f"ALFRED vintages skipped: {exc}")

        # Compute CPI YoY (% change from 12 months ago)
        cpi_raw = read_series("CPIAUCSL", start="2004-01-01")
        if not cpi_raw.empty:
            cpi_yoy = cpi_raw.pct_change(12) * 100
            upsert_series("cpi_yoy", cpi_yoy.dropna())

        # 3. Read indicators point-in-time (indexed by publication date, same as
        #    the backtests), resample to daily, compute current percentile
        #    Same scorer as scripts/backtest.py (flowmacro.regime.scoring, issue
        #    #11): 5-calendar-year percentiles from the same data start, and
        #    indicators whose last publication is too old are left out.
        _today = pd.Timestamp(date.today())
        _raws = read_raws(lambda sid: read_point_in_time(sid, start=SCORE_DATA_START))
        _scores_d, _norm_d, _ = score_daily(_raws, end=_today)
        normalized_latest: dict[str, float] = {
            k: float(v) for k, v in _norm_d.iloc[-1].dropna().items()
        }
        stale_indicators = stale_report(_raws, _today)
        if stale_indicators:
            logger.warning(f"Stale indicators left out of the score: {stale_indicators}")

        if len(normalized_latest) < 5:
            raise ValueError(f"Only {len(normalized_latest)} indicators available — aborting")

        logger.info(f"Normalized indicators: {normalized_latest}")

        # 4. Score and classify
        growth    = float(_scores_d["growth_score"].iloc[-1])
        inflation = float(_scores_d["inflation_score"].iloc[-1])
        # Weekly scores BEFORE this decision (Thursday close = yesterday in
        # Bangkok) for probability smoothing — what the backtest passes too
        _decision_thu = _today - pd.Timedelta(days=(_today.weekday() - 3) % 7)
        score_history = (_scores_d.resample("W-THU").last()
                         .dropna(subset=["growth_score", "inflation_score"])
                         .loc[: _decision_thu - pd.Timedelta(days=1)])
        # V2 hard classifier: secondary diagnostic only (and ML shadow comparison)
        result    = classify(growth, inflation)

        # Active strategy config (versioned, issue #8) sets every tunable knob
        _cfg = strategy_config.active()
        logger.info(f"Strategy config: {_cfg.version} {_cfg.params()}")

        # V3 Step 2: Softmax regime probabilities → canonical label (issue #5)
        regime_probs = strategy_config.regime_probs(_cfg, growth, inflation, score_history)
        regime, regime_conf = dominant_regime(regime_probs)
        # Calibrated reading of the same scores (issue #11): with tau 20, a
        # stated 40–50% came true ~90% of the time. Shown, not traded on.
        from flowmacro.regime.probabilities import calibrated_tau
        _cal_tau = calibrated_tau()
        _cal_line = ""
        if _cal_tau and _cal_tau != _cfg.tau:
            _cp = compute_regime_probabilities(growth, inflation, tau=_cal_tau)
            _cal_line = (f"Calibrated:      {regime} {_cp[regime]*100:.0f}% "
                         f"(tau {_cal_tau:g} from reports/calibration.md — how often this reading "
                         f"has matched the regime later confirmed by revised data)\n")

        logger.info(
            f"Regime={regime} (V3 dominant {regime_conf:.1f}%) "
            f"V2={result.regime} distance={result.confidence:.1f} "
            f"growth={growth:.1f} inflation={inflation:.1f} | "
            + " ".join(f"{r[:4]}={p:.2%}" for r, p in regime_probs.items())
        )

        # V3 Step 3: Blended allocation
        blended_weights = compute_blended_weights(regime_probs)
        logger.info(f"Blended weights (pre-filter): {blended_weights}")

        # V3 Steps 4–5: daily closes for the momentum / vol filters
        _lookback_start = str(date.today() - timedelta(weeks=strategy_config.PRICE_LOOKBACK_WEEKS))
        _all_blend_tickers = list(blended_weights.keys())
        _daily_frames: dict[str, pd.Series] = {}
        for _ticker in _all_blend_tickers:
            try:
                _raw = read_series(_ticker, start=_lookback_start)
                if not _raw.empty:
                    _daily_frames[_ticker] = _raw
            except Exception as _exc:
                logger.warning(f"Price history for {_ticker} skipped: {_exc}")
        daily_prices = pd.DataFrame(_daily_frames) if _daily_frames else None
        # Decide on the last COMPLETED US close, like the backtest (Thursday
        # close). A run that GitHub starts late, after the US open, would
        # otherwise use Friday's intraday bar (issue #25).
        _px_asof = run_timing.last_closed_session(_started)
        if daily_prices is not None:
            daily_prices = daily_prices.loc[:_px_asof]
            logger.info(f"Prices cut at the last completed US session: {_px_asof.date()}")

        # Last week's final weights. end=yesterday excludes any row already
        # written by an earlier run today (e.g. a manual re-run) — mirrors the
        # guard read_last_portfolio_b_weights() applies for Portfolio B.
        _prev_weights: dict[str, float] = {}
        try:
            _prev_weights_end = str(date.today() - timedelta(days=1))
            for _asset in _all_blend_tickers:
                _s = read_series(
                    f"blend_weight_{_asset.lower().replace('-', '_')}",
                    start=str(date.today() - timedelta(days=8)),
                    end=_prev_weights_end,
                )
                if not _s.empty:
                    _prev_weights[_asset] = float(_s.dropna().iloc[-1])
        except Exception:
            pass

        # The same decide() scripts/backtest.py replays week by week (issue #12):
        # momentum filter, vol targeting, cash scale and rebalance band per config
        _price_frames = daily_prices is not None
        price_history = (
            strategy_config.weekly_price_history(daily_prices, pd.Timestamp(date.today()))
            if _price_frames else None
        )
        if price_history is not None:
            returns_df = price_history.pct_change().dropna()
        else:
            logger.warning("No price history available — skipping momentum filter and vol targeting")
        _dd_live = _config_drawdown(_cfg)
        _, _live_stages = strategy_config.decide_stages(
            _cfg, growth, inflation, daily_prices, pd.Timestamp(date.today()),
            held=_prev_weights or None, drawdown=_dd_live, score_history=score_history,
        )
        blended_weights = _live_stages[-1][1]
        _filter_effects = strategy_config.filter_effects(_live_stages)
        from flowmacro.portfolio.conventions import COST_LABEL, turnover as _turnover, turnover_cost as _tcost
        _live_turnover = _turnover(_prev_weights or None, blended_weights)
        _live_cost = _tcost(_prev_weights or None, blended_weights)
        logger.info(f"Final blended weights (post-filter): {blended_weights}")

        # V3 Step 6: Rebalance band check (informational for paper trading)

        if _prev_weights:
            _should_rebal = needs_rebalance(_prev_weights, blended_weights)
            _trades = compute_trades(_prev_weights, blended_weights, 100_000.0) if _should_rebal else []
            logger.info(f"Rebalance needed: {_should_rebal} | {len(_trades)} trades")

        # V3 Step 6B: Live IBKR execution (only when FLOWMACRO_LIVE_TRADING=true)
        _exec_summary: dict = {}
        if _LIVE_TRADING or _LIVE_DRY_RUN:
            try:
                from flowmacro.broker.ibkr import IBKRBroker
                from flowmacro.broker.executor import execute_rebalance
                from flowmacro.broker.risk_guards import RiskGuardTripped
                _broker = IBKRBroker.connect()
                try:
                    _exec_summary = execute_rebalance(
                        broker         = _broker,
                        target_weights = blended_weights,
                        dry_run        = _LIVE_DRY_RUN,
                    )
                    logger.info(
                        f"IBKR execution: {_exec_summary['orders']} orders  "
                        f"portfolio=${_exec_summary['portfolio_value']:,.0f}  "
                        f"dry_run={_exec_summary['dry_run']}"
                    )
                    if _exec_summary["errors"]:
                        logger.error(f"IBKR order errors: {_exec_summary['errors']}")
                except RiskGuardTripped as rg:
                    logger.error(f"RISK GUARD TRIPPED — trading halted this week: {rg}")
                    try:
                        from flowmacro.alerts.gmail import send_alert
                        send_alert(
                            "[ALERT] FlowMacro RISK GUARD TRIPPED — trading halted",
                            f"Risk guard fired at {date.today()}:\n\n{rg}\n\n"
                            "No orders were submitted. Manual review required before next Friday.",
                        )
                    except Exception:
                        pass
                finally:
                    _broker.disconnect()
            except RiskGuardTripped:
                pass  # already handled above
            except Exception as exc:
                logger.error(f"IBKR execution failed: {exc}")
                try:
                    from flowmacro.alerts.gmail import send_alert
                    send_alert("FlowMacro IBKR Execution FAILED", str(exc))
                except Exception:
                    pass
        else:
            logger.info("Live trading disabled (FLOWMACRO_LIVE_TRADING != true) — paper only")

        # 5. Store regime data
        today_ts = pd.Timestamp(date.today())
        # regime_code / regime_confidence = V3 dominant label + probability %
        # from 2026-12 (issue #5); earlier rows hold the V2 classifier values.
        upsert_series("regime_code",       pd.Series([float(_REGIME_CODE[regime])], index=[today_ts]))
        upsert_series("regime_confidence", pd.Series([regime_conf], index=[today_ts]))
        upsert_series("regime_v2_code",    pd.Series([float(_REGIME_CODE[result.regime])], index=[today_ts]))
        upsert_series("regime_v2_distance", pd.Series([result.confidence], index=[today_ts]))
        upsert_series("growth_score",      pd.Series([growth], index=[today_ts]))
        upsert_series("inflation_score",   pd.Series([inflation], index=[today_ts]))

        # V3: Store regime probabilities and blended weights
        for _regime, _prob in regime_probs.items():
            upsert_series(
                f"regime_prob_{_regime.lower()}",
                pd.Series([_prob], index=[today_ts]),
            )
        # Every asset in the universe gets a row (0 if not held), so a week's
        # weights are always one complete set (issue #24).
        _universe = {a for w in REGIME_WEIGHTS.values() for a in w} | {"Cash"}
        for _asset in sorted(_universe | set(blended_weights)):
            _sid = f"blend_weight_{_asset.lower().replace('-', '_')}"
            upsert_series(_sid, pd.Series([float(blended_weights.get(_asset, 0.0))], index=[today_ts]))

        # 5c. Write to regime_history (queryable history table, one row per week)
        from flowmacro.data.store import upsert_regime_history
        upsert_regime_history(
            str(date.today()), regime, regime_conf, growth, inflation
        )

        # 5d. Shadow ML prediction (retired 2026-12: failed graduation, see reports/ml_blend_eval.md;
        #     FLOWMACRO_ML_SHADOW=true turns it, and Portfolio B, back on)
        ml_regime = None
        ml_confidence = None
        if ML_SHADOW:
            try:
                from flowmacro.regime.ml_predictor import predict_ml
                from flowmacro.data.store import upsert_ml_regime_history
                ml_features = {**normalized_latest, "growth_score": growth, "inflation_score": inflation}
                ml_regime, ml_confidence = predict_ml(ml_features)
                # ML graduation tracks agreement with the V2 rule-based classifier
                # it was benchmarked against; unchanged by issue #5.
                agrees = ml_regime == result.regime
                upsert_ml_regime_history(str(date.today()), ml_regime, ml_confidence, result.regime)
                logger.info(
                    f"ML shadow: regime={ml_regime} confidence={ml_confidence:.1f} "
                    f"agrees_with_rb={agrees}"
                )
            except Exception as exc:
                logger.error(f"ML shadow failed: {exc}")
                try:
                    from flowmacro.alerts.gmail import send_alert
                    send_alert("FlowMacro ML Shadow FAILED", str(exc))
                except Exception:
                    pass

        # 5b. Paper trading — update persistent virtual portfolio
        paper_summary = ""
        _paper: dict | None = None
        try:
            from flowmacro.broker.paper_portfolio import format_summary, update_result
            _paper = update_result(regime, date.today(), new_weights=blended_weights)
            paper_summary = format_summary(_paper)
            if paper_summary:
                logger.info(f"Paper portfolio updated:\n{paper_summary}")
        except Exception as exc:
            logger.warning(f"Paper portfolio update skipped: {exc}")

        # 5g. Strategy ledger (issue #8): live config + every shadow config,
        #     same return/cost/benchmark accounting, one row each per week
        _shadow_lines: list[str] = []
        # Core vs tilt breakdown (issue #9): active config if core_tilt,
        # otherwise each core_tilt shadow, clearly marked paper-only
        from flowmacro.portfolio.core_tilt import format_breakdown
        _core_tilt_sections: list[str] = []
        _act_expl = strategy_config.explain(_cfg, regime_probs)
        if _act_expl:
            _core_tilt_sections.append(format_breakdown(_act_expl, _cfg.version, "(live)"))
        try:
            from flowmacro.strategy import ledger
            from flowmacro.broker.paper_portfolio import _price_on
            ledger.record(_cfg.version, "live", date.today(), regime, regime_conf,
                          blended_weights, _price_on)
            for _sc in strategy_config.shadows():
                _sp = strategy_config.regime_probs(_sc, growth, inflation, score_history)
                _sr, _sconf = dominant_regime(_sp)
                _sx = strategy_config.explain(_sc, _sp)
                if _sx:
                    _core_tilt_sections.append(format_breakdown(_sx, _sc.version, "(shadow, paper only)"))
                _sprev = ledger.last_row_before(_sc.version, date.today())
                _, _sw = strategy_config.decide(
                    _sc, growth, inflation, daily_prices, pd.Timestamp(date.today()),
                    held=(_sprev or {}).get("weights"), drawdown=_config_drawdown(_sc),
                    score_history=score_history,
                )
                _row = ledger.record(_sc.version, "shadow", date.today(), _sr, _sconf, _sw, _price_on)
                _net = _row["net_return"]
                _shadow_lines.append(
                    f"  {_sc.version}: {_sr} {_sconf:.0f}%  week "
                    + (f"{_net*100:+.2f}%" if _net is not None else "(first week)")
                    + (f"  turnover {_turnover((_sprev or {}).get('weights'), _sw)*100:.1f}%"
                       f" cost {_row['cost']*100:.2f}%" if _row.get("cost") is not None else "")
                )
        except Exception as exc:
            logger.warning(f"Strategy ledger skipped: {exc}")

        # Step 6B: Portfolio B (ML-assisted) — virtual only, no live trades
        _pb_weights_final: dict[str, float] | None = None
        _prev_b_weights: dict[str, float] | None = None
        if ml_regime is not None:
            try:
                from flowmacro.regime.probabilities import compute_ml_blended_probs
                from flowmacro.broker.paper_portfolio import compute_virtual_b_value
                from flowmacro.data.store import upsert_paper_portfolio_ml, read_last_portfolio_b_weights

                _prev_b_weights = read_last_portfolio_b_weights(str(date.today()))

                blend_result = compute_ml_blended_probs(
                    rule_probs=regime_probs,
                    ml_regime=ml_regime,
                    ml_confidence=ml_confidence,
                    ml_weight=0.30,
                )
                _pb_weights = compute_blended_weights(blend_result.blended)
                if _price_frames:
                    _pb_weights = apply_momentum_filter(_pb_weights, price_history)
                    _pb_weights = apply_vol_targeting(_pb_weights, returns_df)

                _pb_prev_series = read_series(
                    "paper_total_value_b",
                    start=str(date.today() - timedelta(days=10)),
                )
                _pb_prev = (
                    float(_pb_prev_series.dropna().iloc[-1])
                    if not _pb_prev_series.empty else 3_000.0
                )

                # Return over the past week is earned by LAST week's B weights;
                # this week's weights only set the rebalance cost (issue #4).
                _pb_value = compute_virtual_b_value(
                    _prev_b_weights, date.today(), new_weights=_pb_weights,
                )
                _pb_return = (_pb_value - _pb_prev) / _pb_prev if _pb_prev > 0 else 0.0

                upsert_paper_portfolio_ml(
                    run_date=str(date.today()),
                    ml_blend_probs=blend_result.blended,
                    ml_raw_probs=blend_result.ml_raw,
                    rule_probs=blend_result.rule,
                    blend_weights=_pb_weights,
                    portfolio_value=_pb_value,
                    period_return=_pb_return,
                    ml_regime=ml_regime,
                    ml_confidence=ml_confidence,
                )
                logger.info(
                    f"Portfolio B: ml={ml_regime} conf={ml_confidence:.1f} "
                    f"week={_pb_return*100:+.2f}% value=${_pb_value:,.2f}"
                )
                _pb_weights_final = _pb_weights
            except Exception as exc:
                logger.warning(f"Portfolio B Step 6B failed: {exc}")

        # 5e. Features v2 — fetch latest values for macro_features_v2 table
        # Collects leading indicator data weekly; NOT used for model training until Dec 2026
        _v2_feat_dict: dict[str, float] = {}   # shared with step 5f below
        try:
            from flowmacro.data.features_v2 import build_features_v2
            from flowmacro.data.store import upsert_features_v2, read_features_v2

            # Need 260W window + max 52W return period + buffer
            _fv2_start = str(date.today() - timedelta(weeks=325))
            _fv2_df    = build_features_v2(start=_fv2_start)

            if not _fv2_df.empty:
                _fv2_latest = _fv2_df.iloc[-1]

                # Fallback: if latest row is all-NaN, use last stored value
                if _fv2_latest.isna().all():
                    _fv2_stored = read_features_v2(
                        start=str(date.today() - timedelta(days=14))
                    )
                    if not _fv2_stored.empty:
                        _fv2_latest = _fv2_stored.iloc[-1]
                        logger.warning("features_v2: all-NaN latest row — using last stored values as fallback")

                _v2_feat_dict = {col: float(val) for col, val in _fv2_latest.items() if pd.notna(val)}
                upsert_features_v2(str(date.today()), _v2_feat_dict)
                logger.info(f"features_v2 stored: {len(_v2_feat_dict)} features for {date.today()}")
            else:
                logger.warning("features_v2: build returned empty DataFrame — skipped")
        except Exception as exc:
            logger.warning(f"features_v2 weekly update skipped: {exc}")

        # 5f. ML v2 shadow (gated — set _USE_ML_V2 = True after promote_model_v2.py)
        # Combines old indicator scores + new features_v2 → predict_ml_v2
        if _USE_ML_V2:
            try:
                from flowmacro.regime.ml_predictor import predict_ml_v2
                # Merge old features + new features_v2 into one dict
                _v2_combined = {
                    **normalized_latest,
                    "growth_score":    growth,
                    "inflation_score": inflation,
                    **_v2_feat_dict,
                }
                _ml_v2_regime, _ml_v2_conf = predict_ml_v2(_v2_combined)
                logger.info(
                    f"ML v2 shadow: regime={_ml_v2_regime} confidence={_ml_v2_conf:.1f} "
                    f"(v1={ml_regime}  agrees={_ml_v2_regime == ml_regime})"
                )
            except Exception as exc:
                logger.warning(f"ML v2 shadow failed: {exc}")

        # 6. Determine urgency — but ALWAYS send a weekly update (job only runs Fridays).
        #    should_send=True (regime changed / low confidence / first run) -> tagged ALERT.
        #    should_send=False (routine, no change)                          -> tagged Update.
        previous = _previous_regime()
        should_send, reason = _should_alert(regime, regime_conf, previous)

        # 7. Weekly email (issue #13): one data object → flowmacro.alerts.weekly_email
        from flowmacro.alerts.weekly_email import WeeklyEmailData, render, weight_moves
        from flowmacro.regime.probabilities import signal_level
        from flowmacro.regime.scoring import data_asof as _data_asof

        # last week's stored probabilities (latest row in the 8 days before today)
        _prev_probs = None
        try:
            _pp_vals = {}
            for _r in regime_probs:
                _s = read_series(f"regime_prob_{_r.lower()}", start=str(date.today() - timedelta(days=8)),
                                 end=str(date.today() - timedelta(days=1))).dropna()
                if not _s.empty:
                    _pp_vals[_r] = float(_s.iloc[-1])
            _prev_probs = _pp_vals if len(_pp_vals) == len(regime_probs) else None
        except Exception as exc:
            logger.warning(f"Previous probabilities unavailable: {exc}")

        # data dates: latest stored observation for revised monthly/quarterly series
        _observed: dict = {}
        from flowmacro.data.point_in_time import VINTAGE_SERIES
        for _sid in (*VINTAGE_SERIES, "cpi_yoy"):
            try:
                _obs = read_series(_sid, start=str(date.today() - timedelta(days=400))).dropna()
                if not _obs.empty:
                    _observed[_sid] = _obs.index[-1]
            except Exception:
                pass
        _asof_rows = _data_asof(_raws, _today, _observed)
        _price_asof = None
        if daily_prices is not None and "SPY" in daily_prices.columns and daily_prices["SPY"].notna().any():
            _price_asof = daily_prices["SPY"].dropna().index[-1].date()

        _email = WeeklyEmailData(
            run_date=date.today(),
            config_version=_cfg.version,
            regime=regime,
            probs=regime_probs,
            growth=growth,
            inflation=inflation,
            weights=blended_weights,
            prev_regime=previous,
            prev_probs=_prev_probs,
            prev_weights=_prev_weights or None,
            asset_returns=(_paper or {}).get("asset_returns", {}),
            filter_effects=_filter_effects,
            core_tilt=strategy_config.explain(_cfg, regime_probs),
            turnover=_live_turnover,
            cost=_live_cost,
            cost_label=COST_LABEL,
            price_asof=_price_asof,
            data_asof=_asof_rows,
            n_indicators_used=len(normalized_latest),
            paper=_paper if (_paper or {}).get("status") == "updated" else None,
            calibrated={"tau": _cal_tau, "p": _cp[regime]} if _cal_line else None,
            smoothing_weeks=_cfg.prob_smoothing,
            alert=should_send,
            alert_reason=reason,
        )

        # AI thesis: explains the model's allocation, gets everything above
        try:
            from flowmacro.thesis.generator import generate_thesis, save_thesis, thesis_context
            _sig = signal_level(regime_probs)
            _ctx = thesis_context(
                regime_probs, f"{_sig['level']} ({_sig['level_th']})", blended_weights,
                ", ".join(f"{a} {(n - o) * 100:+.1f}pp" for a, o, n in weight_moves(_email)),
                [r["name"] for r in _asof_rows if r["stale"]],
                {k: v for k, v in normalized_latest.items() if k.startswith("cot_")},
            )
            thesis = generate_thesis(regime, regime_conf, growth, inflation, context=_ctx)
            save_thesis(thesis)
            _email.thesis = {"conviction": thesis.conviction, "recommendation": thesis.recommendation,
                             "reasoning": thesis.reasoning, "risks": thesis.risks}
            logger.info(f"Thesis generated: conviction={thesis.conviction}/10")
        except Exception as exc:
            logger.warning(f"Thesis generation skipped: {exc}")

        # Technical details, after the eight sections
        _tech = [f"V2 classifier: {result.regime} (distance from centre {result.confidence:.1f} / 100)",
                 f"Strategy config {_cfg.version}: {_cfg.params()}"]
        if _cfg.dd_steps:
            _tech.append(f"Drawdown control: {_dd_live*100:.1f}% below lifetime high -> exposure x"
                         f"{strategy_config.drawdown_exposure(_cfg, _dd_live):.2f}")
        if ml_regime is not None:
            _tech.append(f"ML shadow: {ml_regime} (confidence {ml_confidence:.1f})")
        if _pb_weights_final:
            _tech.append("Portfolio B (ML blend, virtual): " + ", ".join(
                f"{a} {w*100:.1f}%" for a, w in sorted(_pb_weights_final.items(), key=lambda kv: -kv[1])
                if a.upper() != "CASH" and w >= 0.005))
        if _shadow_lines:
            _tech += ["Shadow configs (paper only):"] + [s.strip() for s in _shadow_lines]
        for _sc in strategy_config.shadows():
            _sx = strategy_config.explain(_sc, strategy_config.regime_probs(_sc, growth, inflation, score_history))
            if _sx:
                _big = sorted(_sx["tilt"].items(), key=lambda kv: -abs(kv[1]))[:4]
                _tech.append(f"Core vs tilt {_sc.version} (shadow): confidence {_sx['confidence']*100:.0f}%, "
                             f"core {sum(_sx['core'].values())*100:.0f}%, largest tilts "
                             + ", ".join(f"{a} {t*100:+.1f}pp" for a, t in _big))
        if _exec_summary:
            _mode = "DRY-RUN" if _exec_summary.get("dry_run") else "LIVE"
            _tech.append(f"IBKR execution [{_mode}]: {_exec_summary['orders']} orders, "
                         f"portfolio ${_exec_summary['portfolio_value']:,.2f}"
                         + (f", ERRORS: {'; '.join(_exec_summary['errors'])}" if _exec_summary["errors"] else ""))
        _tech.append(run_timing.describe(run_timing.run_info(_started)))
        _email.technical = _tech

        _subject, body = render(_email)
        from flowmacro.alerts.gmail import send_alert
        send_alert(_subject, body)
        logger.info(f"Weekly email sent [{'ALERT' if should_send else 'Update'}]: {reason}")

        from flowmacro.alerts.line import send_line
        send_line(f"{_subject}\n\n{body}")
        mark_done(_week)   # after the email: a run that fails earlier is retried

        try:
            from flowmacro.export.snapshot import write_weekly_email
            write_weekly_email(_subject, body)
        except Exception as exc:
            logger.warning(f"weekly_email.txt not written: {exc}")

        # Public freshness snapshot (committed by the workflow, issue #6)
        try:
            from flowmacro.export.snapshot import write_from_store
            logger.info(f"Wrote {write_from_store('weekly', run=run_timing.run_info(_started, _dt.now(_tz.utc)))}")
        except Exception as exc:
            logger.warning(f"Public snapshot skipped: {exc}")

        logger.info("Weekly job: done")

    except Exception as exc:
        logger.error(f"Weekly job failed: {exc}")
        try:
            from flowmacro.alerts.gmail import send_alert
            send_alert("Weekly Job FAILED", str(exc))
        except Exception:
            pass
        sys.exit(1)


if __name__ == "__main__":
    run()
