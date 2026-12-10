# ML blend graduation test (2026-12-10)

Config v1, ML weight 30% (live Portfolio B), 30 features, out-of-sample predictions from 2018-01-05.

**Verdict: FAIL**  (B Sharpe > A and B-A > 0 with t >= 2 pre-holdout, and B-A >= 0 on holdout)

OOS label accuracy (agreement with rule-based labels): 71.4% - reported only; not a graduation criterion.

## pre-holdout (2018-01-19 to 2026-06-05)

- A rule-based: CAGR 5.27% | Sharpe 0.70 | MaxDD 11.9% | 438w
- B ML blend:   CAGR 4.99% | Sharpe 0.66 | MaxDD 13.0% | 438w
- 60/40:        CAGR 9.33% | Sharpe 0.81 | MaxDD 21.3% | 438w
- B - A: -0.26%/yr, t = -0.71, B better in 46% of 438 weeks
- Turnover (one-way, total): A 42.9x, B 49.6x

## holdout (2026-06-12 to 2026-12-04)

- A rule-based: CAGR -9.08% | Sharpe -1.00 | MaxDD 9.4% | 26w
- B ML blend:   CAGR -7.93% | Sharpe -0.83 | MaxDD 9.6% | 26w
- 60/40:        CAGR -0.90% | Sharpe -0.04 | MaxDD 6.7% | 26w
- B - A: +1.28%/yr, t = 1.47, B better in 62% of 26 weeks
- Turnover (one-way, total): A 2.1x, B 1.8x

Costs: 5 bps per side on turnover (conventions). Decide Thursday close, execute next market day.
