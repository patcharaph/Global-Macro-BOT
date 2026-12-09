# FlowMacro backtest — v1 (2026-12-10)

Costs: 0.1% round-trip (5 bps per side) on turnover · Benchmark: 60/40 SPY/AGG · Timing: decide on Thursday close, execute next trading day close · Data: point-in-time (ALFRED first releases + publication lags)

## Pre-holdout: 2010-01-15 → 2026-06-05
- strategy:  CAGR 5.50% · Sharpe 0.80 · MaxDD 10.9% · hit 59% · 856w
- benchmark: CAGR 9.59% · Sharpe 0.96 · MaxDD 21.3% · hit 59% · 856w
- turnover 2.44×/yr one-way · cost 0.24%/yr

## Holdout (from 2026-06-12, never tuned on): 2026-06-12 → 2026-12-04
- strategy:  CAGR -8.65% · Sharpe -0.98 · MaxDD 9.5% · hit 38% · 26w
- benchmark: CAGR -1.18% · Sharpe -0.07 · MaxDD 6.7% · hit 50% · 26w
- turnover 2.21×/yr one-way · cost 0.22%/yr

## Overfitting
- Deflated Sharpe: **1.00** (P[true SR > best-of-216-trials noise]); PSR vs 0: 1.00
- PBO (CSCV, 12870 splits × 216 configs): **0.09**
- Trials before 2026-12 (V3 design, sweeps, lever tests) were not logged, so the true count is higher and DSR is optimistic.

## Calendar years (pre-holdout, non-overlapping)
| year | return % | Sharpe | MaxDD % | 60/40 % |
|---|---|---|---|---|
| 2010 | 5.2 | 0.61 | 6.0 | 9.9 |
| 2011 | 0.0 | 0.05 | 6.7 | 4.9 |
| 2012 | 1.4 | 0.35 | 5.7 | 10.1 |
| 2013 | 7.4 | 1.30 | 4.5 | 18.3 |
| 2014 | 1.6 | 0.30 | 5.2 | 11.7 |
| 2015 | -3.1 | -0.52 | 5.3 | 0.9 |
| 2016 | 9.3 | 1.95 | 2.8 | 7.9 |
| 2017 | 20.0 | 4.25 | 1.5 | 14.1 |
| 2018 | -6.4 | -0.73 | 10.7 | -2.8 |
| 2019 | 12.6 | 2.54 | 1.8 | 22.9 |
| 2020 | 0.7 | 0.12 | 9.8 | 14.3 |
| 2021 | 10.7 | 1.28 | 4.8 | 16.2 |
| 2022 | -5.2 | -0.60 | 10.9 | -15.7 |
| 2023 | 5.1 | 0.76 | 4.5 | 17.7 |
| 2024 | 9.9 | 1.45 | 2.3 | 16.0 |
| 2025 | 19.1 | 2.54 | 4.7 | 13.9 |

_Research output, not investment advice._
