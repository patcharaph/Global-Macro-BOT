# Config comparison — v1, v2 (2026-12-10)

Official backtest path (scripts/backtest.py simulator) · 0.1% round-trip (5 bps per side) on turnover · point-in-time data · holdout from 2026-06-12 never used for choosing · trials logged so far: 235

| | pre-holdout CAGR % | Sharpe | MaxDD % | turnover ×/yr | cost %/yr | worst year | holdout return % |
|---|---|---|---|---|---|---|---|
| **v1** | 5.50 | 0.80 | 10.9 | 2.44 | 0.24 | -6.4% (2018) | -4.4 |
| **v2** | 4.29 | 0.83 | 10.7 | 0.81 | 0.08 | -8.5% (2022) | -2.6 |
| 60/40 SPY/AGG | 9.59 | 0.96 | 21.3 | — | — | — | -0.6 |

## Sensitivity of v2 (structure knobs only; not used to choose)

| variant | pre CAGR % | Sharpe | MaxDD % | holdout return % |
|---|---|---|---|---|
| tilt_scale=0.25,confidence=margin,low_conf_cash=0.0 | 4.69 | 0.84 | 11.6 | -2.6 |
| tilt_scale=0.25,confidence=margin,low_conf_cash=0.1 | 4.32 | 0.84 | 10.7 | -2.5 |
| tilt_scale=0.25,confidence=margin,low_conf_cash=0.2 | 3.94 | 0.84 | 9.9 | -2.4 |
| tilt_scale=0.25,confidence=entropy,low_conf_cash=0.0 | 4.73 | 0.85 | 11.6 | -2.5 |
| tilt_scale=0.25,confidence=entropy,low_conf_cash=0.1 | 4.33 | 0.85 | 10.7 | -2.3 |
| tilt_scale=0.25,confidence=entropy,low_conf_cash=0.2 | 3.92 | 0.85 | 9.7 | -2.1 |
| tilt_scale=0.35,confidence=margin,low_conf_cash=0.0 | 4.66 | 0.83 | 11.5 | -2.7 |
| tilt_scale=0.35,confidence=margin,low_conf_cash=0.2 | 3.91 | 0.83 | 9.9 | -2.5 |
| tilt_scale=0.35,confidence=entropy,low_conf_cash=0.0 | 4.71 | 0.84 | 11.6 | -2.5 |
| tilt_scale=0.35,confidence=entropy,low_conf_cash=0.1 | 4.31 | 0.85 | 10.6 | -2.4 |
| tilt_scale=0.35,confidence=entropy,low_conf_cash=0.2 | 3.91 | 0.85 | 9.7 | -2.2 |
| tilt_scale=0.5,confidence=margin,low_conf_cash=0.0 | 4.62 | 0.82 | 11.4 | -2.9 |
| tilt_scale=0.5,confidence=margin,low_conf_cash=0.1 | 4.25 | 0.82 | 10.6 | -2.8 |
| tilt_scale=0.5,confidence=margin,low_conf_cash=0.2 | 3.87 | 0.82 | 9.8 | -2.7 |
| tilt_scale=0.5,confidence=entropy,low_conf_cash=0.0 | 4.69 | 0.84 | 11.5 | -2.6 |
| tilt_scale=0.5,confidence=entropy,low_conf_cash=0.1 | 4.29 | 0.84 | 10.6 | -2.5 |
| tilt_scale=0.5,confidence=entropy,low_conf_cash=0.2 | 3.89 | 0.84 | 9.7 | -2.3 |

## Calendar years (pre-holdout, return %)

| year | v1 | v2 |
|---|---|---|
| 2010 | +5.2 | +7.6 |
| 2011 | +0.0 | +3.1 |
| 2012 | +1.4 | +5.4 |
| 2013 | +7.4 | +1.1 |
| 2014 | +1.6 | +2.4 |
| 2015 | -3.1 | -4.9 |
| 2016 | +9.3 | +5.1 |
| 2017 | +20.0 | +9.0 |
| 2018 | -6.4 | -3.6 |
| 2019 | +12.6 | +11.4 |
| 2020 | +0.7 | +6.2 |
| 2021 | +10.7 | +6.5 |
| 2022 | -5.2 | -8.5 |
| 2023 | +5.1 | +6.2 |
| 2024 | +9.9 | +6.7 |
| 2025 | +19.1 | +15.6 |

_Research output, not investment advice._
