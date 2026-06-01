# Maturity Wall Mispricing: Hiring-Quant One-Pager

## Problem

Public equity markets may under-process scattered capital-structure information. A firm facing a near-term debt wall, weak cash and coverage, floating-rate exposure, and poor refinancing access should be more fragile when financing conditions tighten.

## Data

The pipeline combines WRDS Capital IQ capital-structure data, DealScan loan fields, SDC new issues, CRSP CIZ monthly equities, Compustat fundamentals, CCM links, Fama-French factors, FRB rate series, and IBES analyst controls. Licensed raw and processed data are excluded from Git.

## Signal Construction

The feature store builds a firm-month debt ladder with 0-6, 6-12, 12-24, 24-36, 36-60, 60-84, and 84-120 month buckets. The refinancing pressure score combines the near-term maturity wall, maturity concentration, floating and secured debt shares, leverage, cash, coverage, analyst attention, issuance access, and macro financing states with conservative activation lags.

## Headline Evidence

The project supports an evidence-bound interpretation with a stronger second-layer result. The full run builds 971,530 firm-month observations from 2006-01 to 2025-11, passes timing checks, and produces econometric, ML, backtest, local-projection, and visual diagnostics. The broad refi-pressure composite remains mixed, but maturity concentration is stronger: the HHI fragility signal has a mean rank IC of about -3.2% with a t-stat near -6.1, and the best strengthened net variants are positive after baseline turnover costs. The claim ledger records which wording is allowed.

## Why It Matters

The repo demonstrates a complete research engineering loop: WRDS schema audit, restartable extraction, point-in-time feature construction, asset-pricing inference, nonlinear ML, CUDA sequence modeling, cost-aware equity portfolios, SHAP interpretation, publication-grade figures, public-safe documentation, and a closeout audit that prevents overclaiming.

## Demo Figures

- `figures/paper/debt_ladder_heatmap.png`
- `figures/paper/local_projection_event_study.png`
- `figures/paper/strengthened_cumulative_returns.png`
- `figures/paper/shap_beeswarm_summary.png`
- `figures/paper/capacity_turnover_report.png`
