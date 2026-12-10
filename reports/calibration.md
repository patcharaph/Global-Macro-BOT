# Regime probability calibration (2026-12-10)

Forecast = point-in-time probabilities (what the email showed). Truth = quadrant of the same scores rebuilt from REVISED data at observation dates. Brier: 0 perfect, 0.75 = always 25% each. Chosen on pre-holdout h=0 Brier only (least extreme setting within 1% of the lowest); holdout from 2026-06-12 reported, not used.

Real-time vs ex-post quadrant agree on 87% of weeks (the ceiling for any tau).

| setting | pre Brier h=0 | pre log loss | top-label hit | mean top p | holdout Brier h=0 | pre Brier h=13 |
|---|---|---|---|---|---|---|
| current (tau 20, no smoothing) | 0.442 | 0.840 | 87% | 46% | 0.342 | 0.497 |
| **chosen (tau 3.5, EMA 0w)** | 0.193 | 0.343 | 87% | 84% | 0.114 | 0.430 |

## Best EMA span per tau (pre-holdout, h=0)

| tau | best span | Brier h=0 | hit | mean top p | Brier h=13 |
|---|---|---|---|---|---|
| 2.5 | 0 | 0.192 | 87% | 89% | 0.458 |
| 3.5 | 0 | 0.193 | 87% | 84% | 0.430 |
| 5 | 0 | 0.208 | 87% | 78% | 0.406 |
| 7.5 | 0 | 0.250 | 87% | 69% | 0.398 |
| 10 | 0 | 0.297 | 87% | 62% | 0.411 |
| 15 | 0 | 0.379 | 87% | 52% | 0.454 |
| 20 | 0 | 0.442 | 87% | 46% | 0.497 |
| 25 | 0 | 0.490 | 87% | 42% | 0.532 |
| 30 | 0 | 0.526 | 87% | 39% | 0.561 |
| 40 | 0 | 0.576 | 87% | 35% | 0.601 |

## Reliability — current (pre-holdout, h=0; all four regimes pooled)

| stated p | n | mean stated | observed frequency |
|---|---|---|---|
| 0%–10% | 438 | 7% | 0% |
| 10%–20% | 1134 | 15% | 0% |
| 20%–30% | 845 | 25% | 10% |
| 30%–40% | 487 | 35% | 56% |
| 40%–50% | 265 | 44% | 90% |
| 50%–60% | 147 | 54% | 97% |
| 60%–70% | 64 | 65% | 100% |
| 70%–80% | 52 | 74% | 100% |

## Reliability — chosen (pre-holdout, h=0; all four regimes pooled)

| stated p | n | mean stated | observed frequency |
|---|---|---|---|
| 0%–10% | 2126 | 1% | 1% |
| 10%–20% | 206 | 15% | 8% |
| 20%–30% | 130 | 24% | 24% |
| 30%–40% | 73 | 35% | 34% |
| 40%–50% | 77 | 45% | 45% |
| 50%–60% | 71 | 55% | 58% |
| 60%–70% | 69 | 65% | 71% |
| 70%–80% | 82 | 75% | 82% |
| 80%–100% | 598 | 94% | 95% |

_Research output, not investment advice._
