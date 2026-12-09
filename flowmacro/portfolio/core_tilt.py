"""Strategic core + confidence-scaled tactical tilt (issue #9).

    w = core + clip( scale × confidence × (Σ_k p_k × basket_k − core) )
    w ← w × (1 − low_conf_cash × (1 − confidence))

* core: fixed, regime-independent mix spread across the growth/inflation axes
  (equities / intermediate-long bonds / gold-commodities), All-Weather style.
  It does not change with the regime.
* tilt: the regime view, as a deviation from core. Σ p_k (basket_k − core)
  equals blend − core because the probabilities sum to 1. It is multiplied
  by confidence, capped per asset (±tilt_cap) and in total (Σ|tilt| ≤
  tilt_budget).
* confidence ∈ [0, 1]: "margin" = p_top − p_second, "entropy" = 1 − H(p)/ln 4.
  With equal probabilities it is 0 → portfolio = core (+ the low-confidence cash).
* low_conf_cash: share of the portfolio moved to cash at zero confidence,
  instead of a cash buffer that ignores uncertainty.
"""
from __future__ import annotations

import math

from flowmacro.portfolio.allocator import _BLEND_REGIMES, _INVESTABLE

# Hypothesis to test, not an optimised mix. Sums to 0.80 like every regime
# basket, so core and baskets compare like for like before invested scaling.
DEFAULT_CORE: dict[str, float] = {
    # growth assets
    "SPY": 0.16, "EFA": 0.06, "EEM": 0.04,
    # deflation / disinflation hedges
    "IEF": 0.14, "TLT": 0.10, "SHY": 0.06,
    # inflation hedges
    "GLD": 0.14, "DBC": 0.10,
}


def confidence(probs: dict[str, float], method: str = "margin") -> float:
    p = sorted((float(v) for v in probs.values()), reverse=True)
    if method == "margin":
        return max(0.0, min(1.0, p[0] - (p[1] if len(p) > 1 else 0.0)))
    if method == "entropy":
        h = -sum(x * math.log(x) for x in p if x > 0)
        return max(0.0, min(1.0, 1 - h / math.log(len(p))))
    raise ValueError(f"unknown confidence method {method!r}")


def regime_blend(probs: dict[str, float]) -> dict[str, float]:
    assets = {a for w in _BLEND_REGIMES.values() for a in w}
    return {a: sum(probs.get(r, 0.0) * w.get(a, 0.0) for r, w in _BLEND_REGIMES.items()) for a in assets}


def core_tilt_weights(
    probs: dict[str, float],
    core: dict[str, float] | None = None,
    tilt_scale: float = 0.35,
    tilt_cap: float = 0.07,
    tilt_budget: float = 0.30,
    method: str = "margin",
    low_conf_cash: float = 0.10,
) -> tuple[dict[str, float], dict]:
    """(weights before momentum/vol filters, breakdown for the email)."""
    core = dict(core or DEFAULT_CORE)
    if abs(sum(core.values()) - _INVESTABLE) > 1e-6:
        raise ValueError(f"core must sum to {_INVESTABLE}, got {sum(core.values()):.4f}")
    conf = confidence(probs, method)
    blend = regime_blend(probs)
    assets = set(core) | set(blend)

    tilt = {a: tilt_scale * conf * (blend.get(a, 0.0) - core.get(a, 0.0)) for a in assets}
    tilt = {a: max(-tilt_cap, min(tilt_cap, t)) for a, t in tilt.items()}
    gross = sum(abs(t) for t in tilt.values())
    if gross > tilt_budget > 0:
        tilt = {a: t * tilt_budget / gross for a, t in tilt.items()}
    # no shorting: an asset can be tilted down at most to zero
    tilt = {a: max(t, -core.get(a, 0.0)) for a, t in tilt.items()}

    keep = 1.0 - low_conf_cash * (1.0 - conf)
    weights = {a: (core.get(a, 0.0) + tilt[a]) * keep for a in assets}
    weights = {a: w for a, w in weights.items() if w > 1e-9}
    info = {
        "confidence": conf,
        "confidence_method": method,
        "core": {a: w * keep for a, w in core.items()},
        "tilt": {a: t * keep for a, t in tilt.items() if abs(t) > 1e-9},
        "low_conf_cash": low_conf_cash * (1.0 - conf),
    }
    return weights, info


def format_breakdown(info: dict, version: str, note: str = "") -> str:
    """Email section: core vs tilt and the confidence that sized the tilt."""
    assets = sorted(set(info["core"]) | set(info["tilt"]),
                    key=lambda a: -(info["core"].get(a, 0) + info["tilt"].get(a, 0)))
    lines = [
        f"Core vs tilt — config {version}{(' ' + note) if note else ''}",
        f"  Confidence ({info['confidence_method']}): {info['confidence'] * 100:.0f}%"
        f"  → tilt sized ×{info['confidence']:.2f}, extra cash {info['low_conf_cash'] * 100:.1f}%",
        f"  {'Asset':<8}{'Core':>8}{'Tilt':>9}{'Total':>9}",
    ]
    for a in assets:
        c, t = info["core"].get(a, 0.0), info["tilt"].get(a, 0.0)
        lines.append(f"  {a:<8}{c * 100:>7.1f}%{t * 100:>+8.1f}%{(c + t) * 100:>8.1f}%")
    lines.append("  (before momentum filter / vol targeting)")
    return "\n".join(lines)
