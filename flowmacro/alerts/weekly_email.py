"""Weekly email / LINE message (issue #13) — a pure function of WeeklyEmailData.

Layout:
  subject  [FlowMacro] <date> | <REGIME> (p=xx%, up/down/flat from last week) | สัญญาณ: แรง/กลาง/อ่อน | เปลี่ยนพอร์ต x%
  1) ACTION — one line, the model's view (not personal advice)
  2) ความเชื่อมั่น — ONE definition: p_top, margin to #2, level (probabilities.signal_level)
  3) เปลี่ยนอะไรจากสัปดาห์ก่อน — regime, p, weights moved ≥ 0.5pp, filters that acted
  4) สัดส่วนสุดท้าย — the same weights paper trading uses; last week's holding,
     its return this week (or "ไม่มีข้อมูล"), the new weight; core / tilt if any
  5) Data as-of — prices, every indicator (data date + publication date), stale ones, quality x/N
  6) อะไรจะทำให้เปลี่ยนมุมมอง — score levels at which the dominant regime flips
  7) ผลงานหลังหักต้นทุน — paper week / since start vs 60/40 and the core mix, max DD
  8) AI thesis — explains section 4; consistency warnings if it disagrees with 1–2
  then technical details (V2 classifier, calibrated p, shadows, execution).

Arrows and symbols are ASCII so the text can be logged on a cp874 console.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from flowmacro.alerts.allocation import ASSET_LABELS
from flowmacro.regime.probabilities import signal_level

RULE = "-" * 44
MIN_CHANGE = 0.005          # 0.5pp: smaller weight moves are not listed
HOLD_TURNOVER = 0.02        # below this Σ|Δw| the action is "keep"


@dataclass
class WeeklyEmailData:
    run_date: date
    config_version: str
    regime: str
    probs: dict[str, float]
    growth: float
    inflation: float
    weights: dict[str, float]                       # new final weights (paper uses the same)
    prev_regime: str | None = None
    prev_probs: dict[str, float] | None = None
    prev_weights: dict[str, float] | None = None    # last week's final weights (held this week)
    asset_returns: dict[str, float | None] = field(default_factory=dict)  # held assets, % this week; None = no price
    filter_effects: list[dict] = field(default_factory=list)
    core_tilt: dict | None = None                   # strategy.config.explain()
    turnover: float = 0.0
    cost: float = 0.0
    cost_label: str = ""
    price_asof: date | None = None
    data_asof: list[dict] = field(default_factory=list)   # name, series_id, observed, published, age_days, stale
    n_indicators_used: int = 0
    paper: dict | None = None
    thesis: dict | None = None
    calibrated: dict | None = None                  # {"tau", "p"}
    smoothing_weeks: int = 0
    alert: bool = False
    alert_reason: str = ""
    technical: list[str] = field(default_factory=list)


def _label(a: str) -> str:
    return ASSET_LABELS.get(a.upper() if a.upper() == "CASH" else a, a)


def _pp(x: float) -> str:
    return f"{x * 100:+.1f}pp"


def _cash(w: dict[str, float] | None) -> float:
    if not w:
        return 0.0
    inv = sum(v for a, v in w.items() if a.upper() != "CASH")
    return max(0.0, 1.0 - inv)


def _invested(w: dict[str, float] | None) -> dict[str, float]:
    return {a: v for a, v in (w or {}).items() if a.upper() != "CASH" and v > 1e-6}


def _p_change(d: WeeklyEmailData) -> tuple[float | None, str]:
    if not d.prev_probs or d.regime not in d.prev_probs:
        return None, "no previous week"
    delta = d.probs[d.regime] - d.prev_probs[d.regime]
    word = "up" if delta > 0.005 else "down" if delta < -0.005 else "flat"
    return delta, f"{word} {abs(delta) * 100:.0f}pp from {d.prev_probs[d.regime] * 100:.0f}%"


def weight_moves(d: WeeklyEmailData) -> list[tuple[str, float, float]]:
    new, old = _invested(d.weights), _invested(d.prev_weights)
    moves = [(a, old.get(a, 0.0), new.get(a, 0.0)) for a in set(new) | set(old)]
    moves.append(("CASH", _cash(d.prev_weights) if d.prev_weights else 0.0, _cash(d.weights)))
    return sorted([m for m in moves if abs(m[2] - m[1]) >= MIN_CHANGE], key=lambda m: -abs(m[2] - m[1]))


def action_line(d: WeeklyEmailData) -> str:
    sig = signal_level(d.probs)
    prefix = "สัญญาณอ่อน - " if sig["level"] == "WEAK" else ""
    if d.prev_weights is None:
        core = f"ตั้งพอร์ตเริ่มต้นตามสัดส่วนข้อ 4 (ลงทุน {sum(_invested(d.weights).values()) * 100:.0f}%)"
    elif d.turnover < HOLD_TURNOVER:
        core = f"คงพอร์ตเดิม - สัดส่วนเปลี่ยนรวม {d.turnover * 100:.1f}% (ต่ำกว่า {HOLD_TURNOVER:.0%})"
    else:
        moves = [m for m in weight_moves(d) if m[0] != "CASH"]
        ups = [f"{a} {_pp(n - o)}" for a, o, n in moves if n > o][:2]
        downs = [f"{a} {_pp(n - o)}" for a, o, n in moves if n < o][:2]
        parts = ([f"เพิ่ม {', '.join(ups)}"] if ups else []) + ([f"ลด {', '.join(downs)}"] if downs else [])
        core = f"ปรับพอร์ต {d.turnover * 100:.1f}%: " + " / ".join(parts)
    return f"{prefix}{core}  (มุมมองของโมเดล ไม่ใช่คำแนะนำส่วนบุคคล)"


def consistency_warnings(d: WeeklyEmailData) -> list[str]:
    out = []
    sig = signal_level(d.probs)
    conv = (d.thesis or {}).get("conviction")
    if conv is not None and conv <= 3 and sig["level"] != "WEAK":
        out.append(f"AI thesis มั่นใจต่ำ ({conv}/10) แต่สัญญาณโมเดล = {sig['level_th']} - "
                   "สัดส่วนข้อ 4 มาจากโมเดล thesis ไม่ได้เปลี่ยนสัดส่วน")
    if conv is not None and conv >= 7 and sig["level"] == "WEAK":
        out.append(f"AI thesis มั่นใจสูง ({conv}/10) แต่สัญญาณโมเดล = อ่อน - ให้น้ำหนักกับตัวเลขของโมเดล")
    return out


def _quadrant(g: float, i: float) -> str:
    if g >= 50:
        return "REFLATION" if i >= 50 else "GOLDILOCKS"
    return "STAGFLATION" if i >= 50 else "DEFLATION"


def what_would_change(d: WeeklyEmailData) -> list[str]:
    """The dominant regime is the nearest centroid, i.e. the quadrant split at 50/50."""
    g, i = d.growth, d.inflation
    lines = []
    flip_g = _quadrant(49.9 if g >= 50 else 50.0, i)
    lines.append(f"  Growth {g:.1f}: {'ต่ำกว่า' if g >= 50 else 'ขึ้นถึง'} 50 "
                 f"({50 - g:+.1f}) -> {flip_g}")
    flip_i = _quadrant(g, 49.9 if i >= 50 else 50.0)
    lines.append(f"  Inflation {i:.1f}: {'ต่ำกว่า' if i >= 50 else 'ขึ้นถึง'} 50 "
                 f"({50 - i:+.1f}) -> {flip_i}")
    near = min(abs(g - 50), abs(i - 50))
    lines.append(f"  ใกล้เส้นเปลี่ยนที่สุด {near:.1f} คะแนน"
                 + (" - เปลี่ยนได้ง่ายในสัปดาห์เดียว" if near < 5 else ""))
    if d.smoothing_weeks:
        lines.append(f"  (ความน่าจะเป็นเฉลี่ยแบบ EMA {d.smoothing_weeks} สัปดาห์ จึงเปลี่ยนช้ากว่าคะแนน)")
    return lines


def _allocation(d: WeeklyEmailData) -> list[str]:
    new, old = _invested(d.weights), _invested(d.prev_weights)
    assets = sorted(set(new) | set(old), key=lambda a: (-new.get(a, 0.0), -old.get(a, 0.0), a))
    L = [f"  {'Asset':<22}{'held':>7}  {'ret wk':>9}  {'new':>6}  {'chg':>7}"]
    for a in assets:
        if a in old:
            r = d.asset_returns.get(a)
            ret = "ไม่มีข้อมูล" if r is None else f"{r:+.2f}%"
        else:
            ret = "-"
        ch = new.get(a, 0.0) - old.get(a, 0.0)
        L.append(f"  {_label(a):<22}{old.get(a, 0.0) * 100:>6.1f}%  {ret:>9}  {new.get(a, 0.0) * 100:>5.1f}%"
                 f"  {(_pp(ch) if abs(ch) >= MIN_CHANGE else '='):>7}")
    c_old, c_new = (_cash(d.prev_weights) if d.prev_weights else 0.0), _cash(d.weights)
    L.append(f"  {'CASH':<22}{c_old * 100:>6.1f}%  {'-':>9}  {c_new * 100:>5.1f}%"
             f"  {(_pp(c_new - c_old) if abs(c_new - c_old) >= MIN_CHANGE else '='):>7}")
    if d.core_tilt:
        ct = d.core_tilt
        L.append(f"  Core {sum(ct['core'].values()) * 100:.1f}% + tilt "
                 f"{sum(ct['tilt'].values()) * 100:+.1f}% (confidence {ct['confidence'] * 100:.0f}%), before filters:")
        L += [f"    {a:<8} core {ct['core'].get(a, 0) * 100:5.1f}%  tilt {ct['tilt'].get(a, 0) * 100:+5.1f}%"
              for a in sorted(set(ct["core"]) | set(ct["tilt"]))]
    else:
        L.append(f"  (config {d.config_version}: ทั้งพอร์ตมาจาก regime blend ไม่มี core แยก)")
    return L


def _data_asof(d: WeeklyEmailData) -> list[str]:
    L = [f"  Prices: close of {d.price_asof or 'ไม่มีข้อมูล'}",
         f"  {'Indicator':<22}{'series':<23}{'data date':<12}{'published':<12}{'age':>5}"]
    for r in d.data_asof:
        L.append(f"  {r['name']:<22}{r['series_id']:<23}{str(r.get('observed') or '-'):<12}"
                 f"{str(r.get('published') or '-'):<12}{(str(r['age_days']) + 'd') if r.get('age_days') is not None else '-':>5}"
                 + ("  STALE - not scored" if r.get("stale") else ""))
    total = len(d.data_asof)
    L.append(f"  Data quality: {d.n_indicators_used}/{total} indicators in the score"
             + (f" ({total - d.n_indicators_used} stale/missing)" if d.n_indicators_used < total else ""))
    return L


def _performance(d: WeeklyEmailData) -> list[str]:
    p = d.paper
    if not p:
        return ["  ยังไม่มีข้อมูล paper (เริ่มนับสัปดาห์หน้า)"]
    f = lambda x: "ไม่มีข้อมูล" if x is None else f"{x:+.2f}%"
    return [
        f"  {'':<22}{'week':>12}{'since ' + str(p.get('since', '')):>22}",
        f"  {'Paper (after costs)':<22}{f(p.get('week_pct')):>12}{f(p.get('total_pct')):>22}",
        f"  {'60/40 SPY/AGG':<22}{f(p.get('bench_week_pct')):>12}{f(p.get('bench_total_pct')):>22}",
        f"  {'Core mix (no tilt)':<22}{f(p.get('core_week_pct')):>12}{f(p.get('core_total_pct')):>22}",
        f"  Paper value ${p.get('value', 0):,.2f} | max drawdown {p.get('max_dd_pct', 0):.1f}% | "
        f"rebalance cost this week {p.get('cost_pct', 0):.3f}%",
    ]


def render(d: WeeklyEmailData) -> tuple[str, str]:
    sig = signal_level(d.probs)
    _, pchg = _p_change(d)
    tag = "FlowMacro ALERT" if d.alert else "FlowMacro"
    subject = (f"[{tag}] {d.run_date} | {d.regime} (p={d.probs[d.regime] * 100:.0f}%, {pchg}) | "
               f"สัญญาณ: {sig['level_th']} | เปลี่ยนพอร์ต {d.turnover * 100:.1f}%")

    ranked = sorted(d.probs.items(), key=lambda kv: -kv[1])
    second = ranked[1]
    B = [f"1) ACTION: {action_line(d)}", ""]
    B += ["2) ความเชื่อมั่น (นิยามเดียว: ความน่าจะเป็นของ regime อันดับ 1)",
          f"  {d.regime} {sig['p_top'] * 100:.1f}% | ห่างจากอันดับ 2 ({second[0]} {second[1] * 100:.1f}%) "
          f"{sig['margin'] * 100:.1f}pp | ระดับ: {sig['level_th']} ({sig['level']}, strength {sig['strength'] * 100:.0f}%)"]
    B += [f"  {r:<12}{p * 100:5.1f}%  {'#' * round(p * 20)}" for r, p in ranked]
    warn = consistency_warnings(d)
    B += [f"  ! {w}" for w in warn]

    B += ["", "3) เปลี่ยนอะไรจากสัปดาห์ก่อน"]
    if d.prev_regime and d.prev_regime not in ("UNKNOWN",):
        B.append(f"  Regime: {d.prev_regime} -> {d.regime}" + (" (ไม่เปลี่ยน)" if d.prev_regime == d.regime else " (เปลี่ยน)"))
    else:
        B.append("  Regime: ไม่มีข้อมูลสัปดาห์ก่อน")
    B.append(f"  p({d.regime}): {pchg}")
    moves = weight_moves(d) if d.prev_weights is not None else []
    B.append("  สัดส่วนที่เปลี่ยน >= 0.5pp: " + (", ".join(f"{a} {_pp(n - o)}" for a, o, n in moves) or "ไม่มี"))
    B.append(f"  Turnover {d.turnover * 100:.1f}% -> est. cost {d.cost * 100:.3f}%"
             + (f" ({d.cost_label})" if d.cost_label else ""))
    if d.filter_effects:
        B.append("  Filters ที่ทำงานสัปดาห์นี้:")
        B += [f"    {e['stage']}: {e['asset']} {e['before'] * 100:.1f}% -> {e['after'] * 100:.1f}%" for e in d.filter_effects]
    else:
        B.append("  Filters ที่ทำงานสัปดาห์นี้: ไม่มี")

    B += ["", f"4) สัดส่วนสุดท้าย (config {d.config_version}; ชุดเดียวกับที่ paper ใช้)"] + _allocation(d)
    B += ["", "5) Data as-of"] + _data_asof(d)
    B += ["", "6) อะไรจะทำให้เปลี่ยนมุมมอง (regime อันดับ 1 เปลี่ยนเมื่อคะแนนข้ามเส้น 50)"] + what_would_change(d)
    B += ["", "7) ผลงานหลังหักต้นทุน"] + _performance(d)

    B += ["", "8) AI thesis (อธิบายสัดส่วนข้อ 4 ไม่ได้เปลี่ยนสัดส่วน)"]
    if d.thesis:
        t = d.thesis
        B += [f"  conviction {t['conviction']}/10", f"  คำแนะนำ:   {t['recommendation']}",
              f"  เหตุผล:     {t['reasoning']}", f"  ความเสี่ยง: {t['risks']}"]
        B += [f"  ! {w}" for w in warn]
    else:
        B.append("  (ไม่มี thesis สัปดาห์นี้)")

    B += ["", RULE, "Technical details",
          f"  Alert reason: {d.alert_reason}",
          f"  Growth score {d.growth:.1f} | Inflation score {d.inflation:.1f} (0-100, 50 = neutral)"]
    if d.calibrated:
        B.append(f"  Calibrated p({d.regime}) {d.calibrated['p'] * 100:.0f}% (tau {d.calibrated['tau']:g}, "
                 "reports/calibration.md) - shown only, not traded")
    B += [f"  {x}" for x in d.technical]
    B += ["", "_ข้อเสนอของระบบอัตโนมัติ ไม่ใช่คำแนะนำการลงทุนส่วนบุคคล_"]
    return subject, "\n".join(B) + "\n"
