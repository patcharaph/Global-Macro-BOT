# FlowMacro backtest — v1 (2026-12-10)

Costs: 0.1% round-trip (5 bps per side) on turnover · Benchmark: 60/40 SPY/AGG · Timing: decide on Thursday close, execute next trading day close · Data: point-in-time (ALFRED first releases + publication lags)

## Pre-holdout: 2010-01-15 → 2026-06-05
- strategy:  CAGR 5.40% · Sharpe 0.79 · MaxDD 11.9% · hit 59% · 856w
- benchmark: CAGR 9.59% · Sharpe 0.96 · MaxDD 21.3% · hit 59% · 856w
- turnover 2.36×/yr one-way · cost 0.24%/yr

## Holdout (from 2026-06-12, never tuned on): 2026-06-12 → 2026-12-04
- strategy:  CAGR -9.15% · Sharpe -1.01 · MaxDD 9.4% · hit 46% · 26w
- benchmark: CAGR -1.18% · Sharpe -0.07 · MaxDD 6.7% · hit 50% · 26w
- turnover 2.15×/yr one-way · cost 0.21%/yr

## Overfitting
- Deflated Sharpe: **1.00** (P[true SR > best-of-295-trials noise]); PSR vs 0: 1.00
- PBO (CSCV, 12870 splits × 216 configs): **0.16**
- Trials before 2026-12 (V3 design, sweeps, lever tests) were not logged, so the true count is higher and DSR is optimistic.

## Calendar years (pre-holdout, non-overlapping)
| year | return % | Sharpe | MaxDD % | 60/40 % |
|---|---|---|---|---|
| 2010 | 4.0 | 0.55 | 5.4 | 9.9 |
| 2011 | 1.8 | 0.26 | 5.3 | 4.9 |
| 2012 | 1.2 | 0.31 | 5.4 | 10.1 |
| 2013 | 7.8 | 1.39 | 4.2 | 18.3 |
| 2014 | 2.0 | 0.37 | 5.3 | 11.7 |
| 2015 | -2.6 | -0.44 | 5.0 | 0.9 |
| 2016 | 9.2 | 1.90 | 2.6 | 7.9 |
| 2017 | 19.9 | 4.24 | 1.5 | 14.1 |
| 2018 | -7.0 | -0.80 | 11.2 | -2.8 |
| 2019 | 13.9 | 2.60 | 2.3 | 22.9 |
| 2020 | -1.8 | -0.13 | 11.7 | 14.3 |
| 2021 | 10.0 | 1.20 | 4.8 | 16.2 |
| 2022 | -5.6 | -0.66 | 11.9 | -15.7 |
| 2023 | 4.6 | 0.71 | 4.1 | 17.7 |
| 2024 | 10.2 | 1.48 | 2.5 | 16.0 |
| 2025 | 19.0 | 2.50 | 5.1 | 13.9 |

_Research output, not investment advice._
