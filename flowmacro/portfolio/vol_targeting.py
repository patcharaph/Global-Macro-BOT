import numpy as np
import pandas as pd
from loguru import logger


def apply_vol_targeting(
    weights: dict[str, float],
    returns_df: pd.DataFrame,
    target_vol: float = 0.10,
    window: int = 26,
    max_scale: float = 1.0,
) -> dict[str, float]:
    """Scale portfolio exposure by realized covariance-based volatility.

    Uses a covariance matrix (not individual σ) to capture correlation spikes.
    max_scale=1.0 means no leverage — exposure is only ever reduced.

    Reference: Moreira & Muir (2017) 'Volatility-Managed Portfolios', JoF.
    """
    invest_assets = [a for a in weights if a != "Cash" and a in returns_df.columns]

    if not invest_assets:
        return weights

    w_vec = np.array([weights[a] for a in invest_assets])
    recent = returns_df[invest_assets].tail(window)

    if len(recent) < 2:
        return weights

    cov_matrix = recent.cov() * 52  # annualise weekly returns
    port_vol = float(np.sqrt(w_vec @ cov_matrix.values @ w_vec))

    if port_vol <= 0:
        return weights

    scale = min(max_scale, target_vol / port_vol)

    scaled: dict[str, float] = {}
    total_scaled = 0.0
    for asset in invest_assets:
        scaled[asset] = weights[asset] * scale
        total_scaled += scaled[asset]

    scaled["Cash"] = 1.0 - total_scaled

    logger.info(
        f"vol_targeting: port_vol={port_vol:.3f} scale={scale:.3f} "
        f"invested={total_scaled:.3f} target={target_vol}"
    )
    return scaled


# Equities and crypto: where vol targeting improves Sharpe (Harvey et al. 2018);
# it does little for bonds, the dollar, gold or commodities.
RISK_ASSETS = frozenset({"SPY", "QQQ", "IWM", "EFA", "EEM", "BTC-USD"})


def apply_risk_vol_targeting(
    weights: dict[str, float],
    returns_df: pd.DataFrame,
    target_vol: float = 0.10,
    window: int = 26,
) -> dict[str, float]:
    """Hit the portfolio vol target by scaling ONLY the risk assets (issue #10).

    Defensive assets keep their weight. Finds s ∈ [0, 1] for the risk sleeve
    with portfolio vol(s) ≤ target (bisection; vol is monotone in s here as
    long as the sleeve's covariance with the rest is not strongly negative —
    the result is checked, and falls back to s = 0 if the target is unreachable).
    """
    assets = [a for a in weights if a != "Cash" and a in returns_df.columns]
    recent = returns_df[assets].tail(window) if assets else None
    if not assets or recent is None or len(recent) < 2:
        return weights
    cov = recent.cov().values * 52
    w = np.array([weights[a] for a in assets])
    risk = np.array([a in RISK_ASSETS for a in assets])

    def vol(s: float) -> float:
        v = np.where(risk, w * s, w)
        return float(np.sqrt(max(v @ cov @ v, 0.0)))

    if vol(1.0) <= target_vol or not risk.any():
        return weights
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if vol(mid) <= target_vol else (lo, mid)
    s = lo
    out = dict(weights)
    freed = 0.0
    for a, is_risk in zip(assets, risk):
        if is_risk:
            freed += out[a] * (1 - s)
            out[a] *= s
    out["Cash"] = out.get("Cash", 0.0) + freed
    logger.info(f"risk_vol_targeting: scale risk sleeve ×{s:.3f} (vol {vol(1.0):.3f} → {vol(s):.3f})")
    return out
