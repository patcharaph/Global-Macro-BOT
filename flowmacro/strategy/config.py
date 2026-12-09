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
from flowmacro.portfolio.momentum_filter import apply_momentum_filter
from flowmacro.portfolio.vol_targeting import apply_vol_targeting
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


# Structure knobs (issue #9). Only used when structure == "core_tilt".
STRUCTURE_GRID: dict[str, tuple] = {
    "tilt_scale":    (0.25, 0.35, 0.50),       # max share of the regime view
    "confidence":    ("margin", "entropy"),    # confidence → tilt size
    "low_conf_cash": (0.0, 0.10, 0.20),        # cash at zero confidence
}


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
    created: str = ""
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def params(self) -> dict:
        out = {k: getattr(self, k) for k in PARAM_GRID}
        if self.structure != "blend":
            out.update(structure=self.structure,
                       **{k: getattr(self, k) for k in (*STRUCTURE_GRID, "tilt_cap", "tilt_budget")})
        return out

    def validate(self) -> None:
        for k, allowed in PARAM_GRID.items():
            if getattr(self, k) not in allowed:
                raise ValueError(f"{self.version}: {k}={getattr(self, k)!r} not in allowed {allowed}")
        if self.structure not in ("blend", "core_tilt"):
            raise ValueError(f"{self.version}: unknown structure {self.structure!r}")
        if self.structure == "core_tilt":
            for k, allowed in STRUCTURE_GRID.items():
                if getattr(self, k) not in allowed:
                    raise ValueError(f"{self.version}: {k}={getattr(self, k)!r} not in allowed {allowed}")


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


def regime_probs(cfg: StrategyConfig, growth: float, inflation: float) -> dict[str, float]:
    return compute_regime_probabilities(growth, inflation, tau=cfg.tau)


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


def apply_config(
    cfg: StrategyConfig,
    probs: dict[str, float],
    price_history: pd.DataFrame | None,
    held: dict[str, float] | None = None,
) -> dict[str, float]:
    """Regime probabilities + weekly price history → final target weights.

    price_history: weekly closes up to and including the decision date.
    held: last week's target; kept unchanged if no asset moves more than
    cfg.rebalance_band (hysteresis against churn).
    """
    w = pre_filter_weights(cfg, probs)
    if cfg.invested_fraction != _INVESTABLE:
        scale = cfg.invested_fraction / _INVESTABLE
        w = {a: v * scale for a, v in w.items()}

    if price_history is not None and not price_history.empty:
        ph = price_history[[c for c in price_history.columns if c in w]]
        if cfg.momentum_threshold is not None and ph.shape[1]:
            w = apply_momentum_filter(w, ph, threshold=cfg.momentum_threshold)
        if cfg.vol_target is not None and ph.shape[1]:
            w = apply_vol_targeting(w, ph.pct_change().dropna(), target_vol=cfg.vol_target)

    if held and cfg.rebalance_band > 0:
        assets = set(w) | set(held)
        if max(abs(w.get(a, 0.0) - held.get(a, 0.0)) for a in assets) <= cfg.rebalance_band:
            return dict(held)
    return w


# ── One decision function for live and backtest (issue #12) ──────────────────

PRICE_LOOKBACK_WEEKS = 32   # weekly closes the momentum / vol filters look at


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
) -> tuple[dict[str, float], dict[str, float]]:
    """(regime probabilities, final target weights) for one rebalance.

    The live weekly job and scripts/backtest.py both call exactly this, so a
    backtest week and the email for the same inputs give the same weights.
    """
    probs = regime_probs(cfg, growth, inflation)
    ph = None
    if daily_prices is not None and not daily_prices.empty:
        ph = weekly_price_history(daily_prices, asof)
        ph = ph if not ph.empty else None
    return probs, apply_config(cfg, probs, ph, held=held)


def grid(base: StrategyConfig) -> list[StrategyConfig]:
    """Every PARAM_GRID combination as a config (versions g000…). The trial set
    for proposals and for the Deflated Sharpe / PBO in scripts/backtest.py."""
    import itertools
    from dataclasses import replace
    keys = list(PARAM_GRID)
    return [replace(base, version=f"g{i:03d}", **dict(zip(keys, vals)))
            for i, vals in enumerate(itertools.product(*(PARAM_GRID[k] for k in keys)))]
