# FlowMacro backtest — v1 (2026-12-10)

Costs: 0.1% round-trip (5 bps per side) on turnover · Benchmark: 60/40 SPY/AGG · Timing: decide on Thursday close, execute next trading day close · Data: point-in-time (ALFRED first releases + publication lags)

## Pre-holdout: 2010-01-15 → 2026-06-05
- strategy:  CAGR 5.39% · Sharpe 0.78 · MaxDD 12.2% · hit 59% · 856w
- benchmark: CAGR 9.59% · Sharpe 0.96 · MaxDD 21.3% · hit 59% · 856w
- turnover 2.41×/yr one-way · cost 0.24%/yr

## Holdout (from 2026-06-12, never tuned on): 2026-06-12 → 2026-12-04
- strategy:  CAGR -8.44% · Sharpe -0.94 · MaxDD 9.4% · hit 42% · 26w
- benchmark: CAGR -1.18% · Sharpe -0.07 · MaxDD 6.7% · hit 50% · 26w
- turnover 2.17×/yr one-way · cost 0.22%/yr

## Overfitting
- Deflated Sharpe: **1.00** (P[true SR > best-of-262-trials noise]); PSR vs 0: 1.00
- PBO (CSCV, 12870 splits × 216 configs): **0.14**
- Trials before 2026-12 (V3 design, sweeps, lever tests) were not logged, so the true count is higher and DSR is optimistic.

## Calendar years (pre-holdout, non-overlapping)
| year | return % | Sharpe | MaxDD % | 60/40 % |
|---|---|---|---|---|
| 2010 | 4.7 | 0.55 | 6.8 | 9.9 |
| 2011 | -0.1 | 0.03 | 6.7 | 4.9 |
| 2012 | 1.4 | 0.35 | 5.4 | 10.1 |
| 2013 | 7.7 | 1.38 | 4.2 | 18.3 |
| 2014 | 2.3 | 0.40 | 5.3 | 11.7 |
| 2015 | -2.6 | -0.46 | 4.9 | 0.9 |
| 2016 | 8.9 | 1.88 | 2.8 | 7.9 |
| 2017 | 19.6 | 4.17 | 1.5 | 14.1 |
| 2018 | -7.0 | -0.79 | 11.2 | -2.8 |
| 2019 | 12.7 | 2.56 | 1.8 | 22.9 |
| 2020 | 0.1 | 0.06 | 10.2 | 14.3 |
| 2021 | 10.7 | 1.30 | 4.7 | 16.2 |
| 2022 | -6.4 | -0.75 | 12.2 | -15.7 |
| 2023 | 5.2 | 0.77 | 4.3 | 17.7 |
| 2024 | 10.4 | 1.51 | 2.3 | 16.0 |
| 2025 | 19.0 | 2.54 | 4.7 | 13.9 |

_Research output, not investment advice._
