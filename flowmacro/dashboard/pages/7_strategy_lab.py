"""Strategy Lab — paper vs backtest vs benchmark, shadow configs, proposals (issue #8)."""
import json
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from flowmacro.portfolio.conventions import BENCHMARK_LABEL, COST_LABEL
from flowmacro.strategy import config as sc

st.set_page_config(page_title="Strategy Lab — FlowMacro", layout="wide")
st.title("Strategy Lab")
st.caption(
    "Paper results of the live config and shadow configs, recorded every Friday with the same "
    f"accounting: last week's weights × this week's prices, minus {COST_LABEL}. "
    "Research output, not investment advice."
)

_NEON = ["#00ff88", "#bf5fff", "#00d4ff", "#ffb347", "#ff4d6d"]
_BENCH = {"bench_spy_return": ("SPY", "#8899aa"), "bench_6040_return": (BENCHMARK_LABEL, "#556677")}


@st.cache_data(ttl=300)
def load_ledger() -> pd.DataFrame:
    try:
        from flowmacro.strategy.ledger import read_rows
        df = pd.DataFrame(read_rows())
    except Exception as exc:
        st.warning(f"อ่านตาราง strategy_weekly ไม่ได้ ({exc}) — สร้างตารางด้วย supabase/schema.sql แล้วรอ weekly job")
        return pd.DataFrame()
    if df.empty:
        return df
    df["run_date"] = pd.to_datetime(df["run_date"])
    return df.sort_values("run_date")


def latest_proposal() -> dict | None:
    files = sorted((sc.CONFIG_DIR / "proposals").glob("*.json"))
    return json.loads(files[-1].read_text(encoding="utf-8")) if files else None


def stats(net: pd.Series) -> dict:
    from flowmacro.strategy.research import metrics
    m = metrics(net)
    return {"CAGR %": m["cagr_pct"], "Max DD %": m["max_dd_pct"], "Sharpe": m["sharpe"],
            "Hit rate %": m["hit_rate_pct"], "Weeks": m["weeks"]}


def trading_stats(g: pd.DataFrame) -> dict:
    """Turnover and cost actually paid by a config in the ledger (issue #10)."""
    from flowmacro.portfolio.conventions import COST_PER_SIDE
    from flowmacro.strategy.ledger import drawdown_from_values
    from flowmacro.strategy.validation import annual_cost_pct, annual_turnover
    cost = g["cost"].dropna()
    return {
        "Turnover ×/yr": annual_turnover(cost / COST_PER_SIDE) if len(cost) else float("nan"),
        "Cost %/yr": annual_cost_pct(cost) if len(cost) else float("nan"),
        "Drawdown now %": drawdown_from_values(list(g["value"])) * 100,
    }


# ── Configs ───────────────────────────────────────────────────────────────────
reg = sc.registry()
act = sc.active()
c1, c2 = st.columns([1, 2])
with c1:
    st.markdown(f"**Active config:** `{act.version}`")
    st.json(act.params(), expanded=False)
with c2:
    st.markdown(f"**Shadow configs (paper only):** {', '.join(f'`{v}`' for v in reg.get('shadow', [])) or '—'}")
    for v in reg.get("shadow", []):
        st.caption(f"{v}: {sc.load(v).params()}")
    st.caption("Switching `active` is a manual edit of configs/strategy/registry.json by the owner — nothing here switches it.")

ledger = load_ledger()
st.divider()

# ── Equity + metrics ──────────────────────────────────────────────────────────
st.subheader("Paper vs Benchmark")
if ledger.empty:
    st.info("ยังไม่มีข้อมูลใน strategy_weekly — ตารางจะเริ่มมีแถวหลัง weekly job วันศุกร์ถัดไป")
else:
    fig = go.Figure()
    rows = []
    for k, (ver, g) in enumerate(ledger.groupby("config_version", sort=False)):
        g = g.set_index("run_date")
        role = g["role"].iloc[-1]
        fig.add_trace(go.Scatter(x=g.index, y=g["value"], name=f"{ver} ({role})",
                                 line=dict(color=_NEON[k % len(_NEON)], width=2.5 if role == "live" else 1.5,
                                           dash=None if role == "live" else "dot")))
        rows.append({"Series": f"{ver} ({role})", **stats(g["net_return"]), **trading_stats(g)})
    live = ledger[ledger["role"] == "live"].set_index("run_date")
    for col, (name, color) in _BENCH.items():
        r = live[col].dropna()
        if not r.empty:
            fig.add_trace(go.Scatter(x=r.index, y=100 * (1 + r).cumprod(), name=name,
                                     line=dict(color=color, width=1)))
            rows.append({"Series": name, **stats(r)})
    fig.update_layout(template="plotly_dark", height=360, yaxis_title="Value (start = 100)",
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(pd.DataFrame(rows).set_index("Series").round(2), use_container_width=True)
    st.caption(f"Turnover = one-way share of the portfolio traded per year; cost = {COST_LABEL}, "
               "already deducted from net returns. Drawdown now = below the config's lifetime high.")

    st.markdown("**Hit rate by regime** (share of weeks with positive net return, by regime held)")
    hr = ledger.dropna(subset=["net_return"]).copy()
    # the return in a row was earned under the PREVIOUS row's regime/weights
    hr["held_regime"] = hr.groupby("config_version")["regime"].shift(1)
    if not hr["held_regime"].dropna().empty:
        tab = (hr.dropna(subset=["held_regime"])
                 .groupby(["config_version", "held_regime"])["net_return"]
                 .agg(weeks="count", hit_rate=lambda s: (s > 0).mean() * 100, mean_pct=lambda s: s.mean() * 100))
        st.dataframe(tab.round(2), use_container_width=True)

st.divider()

# ── Paper vs Backtest vs Benchmark ────────────────────────────────────────────
st.subheader("Paper vs Backtest vs Benchmark")
from flowmacro.strategy.report import load as _load_bt_report

_bt = _load_bt_report()
paper_live = ledger[ledger["role"] == "live"] if not ledger.empty else pd.DataFrame()
paper = stats(paper_live["net_return"]) if not paper_live.empty else {}
bench = stats(paper_live["bench_6040_return"]) if not paper_live.empty else {}
cmp_rows = []
if _bt:
    for key, label in (("pre_holdout", "Backtest pre-holdout"), ("holdout", "Backtest holdout")):
        p = _bt[key]
        if p.get("strategy"):
            cmp_rows.append({"Source": f"{label} ({p['start']} → {p['end']})",
                             "CAGR %": p["strategy"]["cagr_pct"], "Sharpe": p["strategy"]["sharpe"],
                             "Max DD %": p["strategy"]["max_dd_pct"],
                             f"{BENCHMARK_LABEL} CAGR %": p["benchmark"]["cagr_pct"]})
if paper:
    cmp_rows.append({"Source": f"Paper, live config ({len(paper_live)} weeks)", "CAGR %": paper["CAGR %"],
                     "Sharpe": paper["Sharpe"], "Max DD %": paper["Max DD %"],
                     f"{BENCHMARK_LABEL} CAGR %": bench.get("CAGR %")})
if cmp_rows:
    st.dataframe(pd.DataFrame(cmp_rows).set_index("Source").round(2), use_container_width=True)
if _bt:
    o = _bt.get("overfitting", {})
    if "deflated_sharpe" in o:
        st.caption(f"Deflated Sharpe {o['deflated_sharpe']['dsr']:.2f} · PBO {o['pbo']['pbo']:.2f} · "
                   f"{o['cumulative_trials_logged']} trials logged. {o['note']}")
    st.caption(f"Backtest: {_bt['config']} generated {_bt['generated']} by scripts/backtest.py · "
               f"{_bt['conventions']['timing']} · {_bt['conventions']['data']}. "
               "Annualised paper figures from few weeks are noisy; compare after ≥ 26 weeks.")
else:
    st.info("Run `python scripts/backtest.py` to produce reports/backtest_latest.json.")

st.divider()

# ── Latest proposal ───────────────────────────────────────────────────────────
st.subheader("Latest config proposal")
md_files = sorted((sc.CONFIG_DIR / "proposals").glob("*.md"))
if md_files:
    st.markdown(md_files[-1].read_text(encoding="utf-8"))
else:
    st.info("ยังไม่มี proposal")

if not ledger.empty:
    st.divider()
    st.subheader("Weekly ledger")
    show = ledger[["run_date", "config_version", "role", "regime", "regime_prob",
                   "net_return", "cost", "value", "bench_spy_return", "bench_6040_return"]].copy()
    for c in ("net_return", "cost", "bench_spy_return", "bench_6040_return"):
        show[c] = show[c] * 100
    st.dataframe(show.sort_values("run_date", ascending=False).round(3), use_container_width=True, hide_index=True)
