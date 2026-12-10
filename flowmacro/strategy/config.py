"""Versioned strategy configs (issue #8).

A config is the full set of tunable knobs that turn (growth, inflation) scores
plus price history into final weights. Versions are immutable JSON files in
configs/strategy/<version>.json, tracked in git, so every recommendation can
name the config that produced it and any version can be restored.

configs/strategy/registry.json names the one ACTIVE config (drives the live
recommendation) and any SHADOW configs (paper-tracked alongside, never traded).
Only a person edits "active"; scripts/propose_config.py never does.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from flowmacro.portfolio.allocator import _INVESTABLE, compute_blended_weights
from flowmacro.portfolio.core_tilt import core_tilt_weights
from flowmacro.portfolio.momentum_filter import OVERLAYS, WEEKS_NEEDED, apply_trend_overlay
from flowmacro.portfolio.vol_targeting import apply_risk_vol_targeting, apply_vol_targeting
from flowmacro.regime.probabilities import compute_regime_probabilities

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "strategy"
REGISTRY = CONFIG_DIR / "registry.json"

# The ONLY knobs a proposal may change, and the values it may choose from.
PARAM_GRID: dict[str, tuple] = {
    "tau":                (15.0, 20.0, 25.0),           # softmax temperature
    "momentum_threshold": (None, -0.10, -0.05),         # None = filter off
    "vol_target":         (None, 0.08, 0.10, 0.12),     # None = off
    "invested_fraction":  (0.75, 0.80, 0.85),           # regime-weight scale
    "rebalance_band":     (0.0, 0.03),                  # hysteresis on weights
}


# Extra tau values a config may use (issue #11): scripts/calibrate_regime.py
# picks tau by probability calibration (Brier), not by backtest returns. Not
# part of PARAM_GRID, so proposals and the DSR/PBO trial set are unchanged.
CALIBRATION_TAUS: tuple[float, ...] = (2.5, 3.5, 5.0, 7.5, 10.0, 30.0, 40.0)


# Structure knobs (issue #9). Only used when structure == "core_tilt".
STRUCTURE_GRID: dict[str, tuple] = {
    "tilt_scale":    (0.25, 0.35, 0.50),       # max share of the regime view
    "confidence":    ("margin", "entropy"),    # confidence → tilt size
    "low_conf_cash": (0.0, 0.10, 0.20),        # cash at zero confidence
}


# Risk-layer knobs (issue #10). Defaults reproduce the pre-#10 behaviour.
RISK_GRID: dict[str, tuple] = {
    "trend_overlay": OVERLAYS,                 # dual (13W+26W, −50%) / sma10m / tsmom12m
    "vol_scope":     ("portfolio", "risk"),    # scale everything, or risk assets only
    "asset_band":    (0.0, 0.01, 0.02),        # per-asset no-trade band
    "trade_rate":    (1.0, 0.5),               # share of the gap to target traded per week
    "prob_smoothing": (0, 2, 4, 8),            # issue #11: EMA span (weeks) of regime probabilities, 0 = off
}
RISK_DEFAULTS = {"trend_overlay": "dual", "vol_scope": "portfolio", "asset_band": 0.0,
                 "trade_rate": 1.0, "dd_steps": [], "prob_smoothing": 0}


@dataclass(frozen=True)
class StrategyConfig:
    version: str
    tau: float = 20.0
    momentum_threshold: float | None = -0.05
    vol_target: float | None = 0.10
    invested_fraction: float = 0.80
    rebalance_band: float = 0.0
    # issue #9 — "blend" = V3 (Σ p_k × basket_k); "core_tilt" = core + scaled tilt
    structure: str = "blend"
    core: dict = field(default_factory=dict)        # empty → core_tilt.DEFAULT_CORE
    tilt_scale: float = 0.35
    tilt_cap: float = 0.07
    tilt_budget: float = 0.30
    confidence: str = "margin"
    low_conf_cash: float = 0.10
    # issue #10 — risk layer
    trend_overlay: str = "dual"          # momentum_threshold is the dual rule's threshold; None = no overlay
    vol_scope: str = "portfolio"
    dd_steps: list = field(default_factory=list)   # [[drawdown, exposure], ...] e.g. [[0.10, 0.75], [0.15, 0.5]]
    asset_band: float = 0.0
    trade_rate: float = 1.0
    prob_smoothing: int = 0      # EMA span in weeks over this and past weeks' probabilities
    created: str = ""
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def params(self) -> dict:
        out = {k: getattr(self, k) for k in PARAM_GRID}
        if self.structure != "blend":
            out.update(structure=self.structure,
                       **{k: getattr(self, k) for k in (*STRUCTURE_GRID, "tilt_cap", "tilt_budget")})
        out.update({k: getattr(self, k) for k, d in RISK_DEFAULTS.items() if getattr(self, k) != d})
        return out

    def validate(self) -> None:
        for k, allowed in PARAM_GRID.items():
            if k == "tau":
                allowed = tuple(allowed) + CALIBRATION_TAUS
            if getattr(self, k) not in allowed:
                raise ValueError(f"{self.version}: {k}={getattr(self, k)!r} not in allowed {allowed}")
        if self.structure not in ("blend", "core_tilt"):
            raise ValueError(f"{self.version}: unknown structure {self.structure!r}")
        if self.structure == "core_tilt":
            for k, allowed in STRUCTURE_GRID.items():
                if getattr(self, k) not in allowed:
                    raise ValueError(f"{self.version}: {k}={getattr(self, k)!r} not in allowed {allowed}")
        for k, allowed in RISK_GRID.items():
            if getattr(self, k) not in allowed:
                raise ValueError(f"{self.version}: {k}={getattr(self, k)!r} not in allowed {allowed}")
        prev_dd, prev_x = 0.0, 1.0
        for step in self.dd_steps:
            dd, x = step
            if not (prev_dd < dd < 1 and 0 <= x < prev_x):
                raise ValueError(f"{self.version}: dd_steps must have rising drawdowns and falling exposure: {self.dd_steps}")
            prev_dd, prev_x = dd, x


def load(version: str, directory: Path = CONFIG_DIR) -> StrategyConfig:
    data = json.loads((directory / f"{version}.json").read_text(encoding="utf-8"))
    cfg = StrategyConfig(**data)
    cfg.validate()
    return cfg


def save(cfg: StrategyConfig, directory: Path = CONFIG_DIR) -> Path:
    """Write a NEW version. Existing versions are immutable."""
    cfg.validate()
    path = directory / f"{cfg.version}.json"
    if path.exists():
        raise FileExistsError(f"config {cfg.version} already exists — versions are immutable")
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8")
    return path


def registry(path: Path = REGISTRY) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def active(path: Path = REGISTRY) -> StrategyConfig:
    return load(registry(path)["active"], path.parent)


def shadows(path: Path = REGISTRY) -> list[StrategyConfig]:
    return [load(v, path.parent) for v in registry(path).get("shadow", [])]


SMOOTHING_LOOKBACK = 4   # × span: weeks of history the EMA uses (weight left < 1%)


def regime_probs(cfg: StrategyConfig, growth: float, inflation: float,
                 score_history: pd.DataFrame | None = None) -> dict[str, float]:
    """Softmax probabilities, EMA-smoothed over past weekly scores if configured.

    score_history: weekly growth_score / inflation_score STRICTLY BEFORE this
    decision (oldest first). Stateless: live and backtest rebuild the EMA from
    the same scores, so they agree (issue #11).
    """
    probs = compute_regime_probabilities(growth, inflation, tau=cfg.tau)
    span = cfg.prob_smoothing
    if not span or score_history is None or score_history.empty:
        return probs
    alpha = 2.0 / (span + 1.0)
    hist = score_history.tail(SMOOTHING_LOOKBACK * span)
    ema = None
    for g, i in zip(hist["growth_score"], hist["inflation_score"]):
        p = compute_regime_probabilities(float(g), float(i), tau=cfg.tau)
        ema = p if ema is None else {k: alpha * p[k] + (1 - alpha) * ema[k] for k in p}
    out = {k: alpha * probs[k] + (1 - alpha) * ema[k] for k in probs}
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


def explain(cfg: StrategyConfig, probs: dict[str, float]) -> dict | None:
    """Core / tilt / confidence breakdown (before filters) for core_tilt configs."""
    if cfg.structure != "core_tilt":
        return None
    return core_tilt_weights(probs, cfg.core or None, cfg.tilt_scale, cfg.tilt_cap,
                             cfg.tilt_budget, cfg.confidence, cfg.low_conf_cash)[1]


def pre_filter_weights(cfg: StrategyConfig, probs: dict[str, float]) -> dict[str, float]:
    if cfg.structure == "core_tilt":
        return core_tilt_weights(probs, cfg.core or None, cfg.tilt_scale, cfg.tilt_cap,
                                 cfg.tilt_budget, cfg.confidence, cfg.low_conf_cash)[0]
    return compute_blended_weights(probs)


def drawdown_exposure(cfg: StrategyConfig, drawdown: float | None) -> float:
    """Exposure multiplier from the config's own drawdown off its lifetime high."""
    x = 1.0
    for dd, exposure in cfg.dd_steps:
        if drawdown is not None and drawdown >= dd:
            x = exposure
    return x


def _scale_risk(w: dict[str, float], factor: float) -> dict[str, float]:
    if factor >= 1.0:
        return w
    out = {a: (v * factor if a != "Cash" else v) for a, v in w.items()}
    out["Cash"] = out.get("Cash", 0.0) + sum(v for a, v in w.items() if a != "Cash") * (1 - factor)
    return out


def _partial_rebalance(cfg: StrategyConfig, w: dict[str, float], held: dict[str, float]) -> dict[str, float]:
    """Per-asset no-trade band, then move only trade_rate of the way to target."""
    assets = (set(w) | set(held)) - {"Cash"}
    out = {}
    for a in assets:
        t, h = w.get(a, 0.0), held.get(a, 0.0)
        out[a] = h if abs(t - h) < cfg.asset_band else h + cfg.trade_rate * (t - h)
    invested = sum(out.values())
    if invested > 1.0:
        out = {a: v / invested for a, v in out.items()}
        invested = 1.0
    out = {a: v for a, v in out.items() if v > 1e-9}
    out["Cash"] = 1.0 - invested
    return out


def apply_config(
    cfg: StrategyConfig,
    probs: dict[str, float],
    price_history: pd.DataFrame | None,
    held: dict[str, float] | None = None,
    drawdown: float | None = None,
) -> dict[str, float]:
    """Regime probabilities + weekly price history → final target weights.

    price_history: weekly closes up to and including the decision date.
    held: last week's target; kept unchanged if no asset moves more than
    cfg.rebalance_band (hysteresis against churn), otherwise traded toward
    per cfg.asset_band / cfg.trade_rate.
    drawdown: this config's drawdown from its lifetime high (for cfg.dd_steps).
    """
    return apply_config_stages(cfg, probs, price_history, held, drawdown)[-1][1]


def apply_config_stages(
    cfg: StrategyConfig,
    probs: dict[str, float],
    price_history: pd.DataFrame | None,
    held: dict[str, float] | None = None,
    drawdown: float | None = None,
) -> list[tuple[str, dict[str, float]]]:
    """Every step of apply_config as (stage, weights after it); last = final.

    Stages: regime (blend or core+tilt, invested scaling), trend overlay,
    vol target, drawdown, rebalance (band / partial). Only steps that ran
    are listed, so the email can say which one moved which asset (issue #13).
    """
    w = pre_filter_weights(cfg, probs)
    if cfg.invested_fraction != _INVESTABLE:
        scale = cfg.invested_fraction / _INVESTABLE
        w = {a: v * scale for a, v in w.items()}
    stages = [("regime", w)]

    if price_history is not None and not price_history.empty:
        ph = price_history[[c for c in price_history.columns if c in w]]
        if cfg.momentum_threshold is not None and ph.shape[1]:
            w = apply_trend_overlay(w, ph, cfg.trend_overlay, threshold=cfg.momentum_threshold)
            stages.append((f"trend overlay ({cfg.trend_overlay})", w))
        if cfg.vol_target is not None and ph.shape[1]:
            rets = ph.pct_change().dropna()
            w = (apply_risk_vol_targeting(w, rets, target_vol=cfg.vol_target) if cfg.vol_scope == "risk"
                 else apply_vol_targeting(w, rets, target_vol=cfg.vol_target))
            stages.append((f"vol target {cfg.vol_target:.0%}", w))

    if cfg.dd_steps:
        w = _scale_risk(w, drawdown_exposure(cfg, drawdown))
        stages.append(("drawdown control", w))

    if held and cfg.rebalance_band > 0:
        assets = set(w) | set(held)
        if max(abs(w.get(a, 0.0) - held.get(a, 0.0)) for a in assets) <= cfg.rebalance_band:
            stages.append(("rebalance band (kept last week)", dict(held)))
            return stages
    if held and (cfg.asset_band > 0 or cfg.trade_rate < 1):
        w = _partial_rebalance(cfg, w, held)
        stages.append(("no-trade band / partial rebalance", w))
    return stages


def filter_effects(stages: list[tuple[str, dict[str, float]]], min_change: float = 0.005) -> list[dict]:
    """Which stage after the regime step moved which asset by ≥ min_change."""
    out = []
    for (_, before), (name, after) in zip(stages, stages[1:]):
        for a in sorted((set(before) | set(after)) - {"Cash"}):
            d = after.get(a, 0.0) - before.get(a, 0.0)
            if abs(d) >= min_change:
                out.append({"stage": name, "asset": a, "before": before.get(a, 0.0), "after": after.get(a, 0.0)})
    return out


# ── One decision function for live and backtest (issue #12) ──────────────────

PRICE_LOOKBACK_WEEKS = 60   # weekly closes the trend / vol filters look at (≥ max WEEKS_NEEDED)
assert PRICE_LOOKBACK_WEEKS >= max(WEEKS_NEEDED.values()) + 2


def weekly_price_history(daily_prices: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """Weekly closes over the filter lookback, using only prices on or before `asof`."""
    asof = pd.Timestamp(asof)
    start = asof - pd.Timedelta(weeks=PRICE_LOOKBACK_WEEKS)
    window = daily_prices.loc[start:asof]
    return window.resample("W").last().dropna(how="all")


def decide(
    cfg: StrategyConfig,
    growth: float,
    inflation: float,
    daily_prices: pd.DataFrame | None,
    asof,
    held: dict[str, float] | None = None,
    drawdown: float | None = None,
    score_history: pd.DataFrame | None = None,
    adjust_probs=None,
) -> tuple[dict[str, float], dict[str, float]]:
    """(regime probabilities, final target weights) for one rebalance.

    The live weekly job and scripts/backtest.py both call exactly this, so a
    backtest week and the email for the same inputs give the same weights.
    """
    probs, stages = decide_stages(cfg, growth, inflation, daily_prices, asof, held, drawdown, score_history,
                                  adjust_probs)
    return probs, stages[-1][1]


def decide_stages(cfg, growth, inflation, daily_prices, asof, held=None, drawdown=None, score_history=None,
                  adjust_probs=None) -> tuple[dict[str, float], list[tuple[str, dict[str, float]]]]:
    """decide(), keeping every intermediate stage (for the email's filter notes).

    adjust_probs(asof, probs) -> probs, if given, changes the regime
    probabilities before allocation (e.g. the ML blend of Portfolio B).
    """
    probs = regime_probs(cfg, growth, inflation, score_history)
    if adjust_probs is not None:
        probs = adjust_probs(pd.Timestamp(asof), probs)
    ph = None
    if daily_prices is not None and not daily_prices.empty:
        ph = weekly_price_history(daily_prices, asof)
        ph = ph if not ph.empty else None
    return probs, apply_config_stages(cfg, probs, ph, held=held, drawdown=drawdown)


def grid(base: StrategyConfig) -> list[StrategyConfig]:
    """Every PARAM_GRID combination as a config (versions g000…). The trial set
    for proposals and for the Deflated Sharpe / PBO in scripts/backtest.py."""
    import itertools
    from dataclasses import replace
    keys = list(PARAM_GRID)
    return [replace(base, version=f"g{i:03d}", **dict(zip(keys, vals)))
            for i, vals in enumerate(itertools.product(*(PARAM_GRID[k] for k in keys)))]
