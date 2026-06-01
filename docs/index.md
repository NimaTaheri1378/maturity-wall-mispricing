# maturity-wall-mispricing

This project tests whether equity markets price the refinancing risk embedded in public debt maturity schedules.

## Headline Answer

The broad refinancing-pressure composite is noisy, but maturity concentration is sharper. In the full firm-month panel, high maturity concentration predicts lower next-month excess returns. The strongest results appear in financing-tightening states and in ex-microcap variants.

| Result | Estimate |
| --- | ---: |
| Firm-month observations | 971,530 |
| Sample window | 2006-01 to 2025-11 |
| HHI fragility mean rank IC | -3.17% |
| HHI fragility rank IC t-stat | -6.07 |
| HHI tightening net annual return | 8.29% |
| HHI ex-microcap FF5+UMD alpha t-stat | 2.50 |

![Strengthened cumulative returns](../figures/paper/strengthened_cumulative_returns.png)

## What The Pipeline Builds

- Point-in-time debt maturity ladders, refinancing-pressure measures, and maturity-concentration fragility signals.
- Cross-sectional asset-pricing tests, factor alphas, local projections, model benchmarks, SHAP diagnostics, and cost-aware backtests.
- Recruiter-facing tables, figures, a one-pager, and a demo deck.

The source code, SQL templates, derived tables, and figure outputs are included. Licensed WRDS input files and local credentials are excluded.

