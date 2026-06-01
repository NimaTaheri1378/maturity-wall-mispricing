# Demo Deck

## 1. Title

Maturity Wall Mispricing: Refinancing pressure and the cross-section of U.S. equity returns.

## 2. Motivation

Debt complexity is public but fragmented. The economic question is whether equity prices underreact to near-term refinancing fragility.

## 3. Data

Capital IQ, DealScan, SDC, CRSP CIZ, Compustat, CCM, Fama-French, FRB rates, and IBES are combined into a point-in-time firm-month panel.

## 4. Signal

The debt ladder produces maturity-wall, concentration, floating-rate, secured-debt, capacity, issuance-access, and macro-state features.

## 5. Econometric Evidence

Show `debt_ladder_heatmap.png`, `strengthened_rank_ic.png`, `strengthened_alpha_tstats.png`, and `fama_macbeth_slopes.csv`. State that the broad refi-pressure composite is mixed, while the maturity-concentration fragility layer is stronger.

## 6. Event-Time Validation

Show `local_projection_event_study.png` and discuss whether high-pressure firms respond differently around spread and rate shocks.

## 7. ML Evidence

Show `model_evaluation_rank_ic.png`, `shap_beeswarm_summary.png`, and `firm_level_waterfall.png`. LightGBM and the sequence model are benchmarks, not proof of a production alpha engine.

## 8. Trading Evidence

Show `strengthened_cumulative_returns.png`, `strengthened_capacity_turnover.png`, `strengthened_backtest_metrics.csv`, and `strengthened_capacity_report.csv`. Emphasize equity-only implementation, baseline turnover costs, and the fact that the best results are concentrated in HHI and financing-tightening variants.

## 9. Robustness

Show `alternative_wall_tests.csv`, `double_sort_refi_spreads.png`, `fdr_signal_tests.png`, and `timing_audit.csv`.

## 10. What Was Built

Schema audit, SQL templates, manifests, restartable WRDS extracts, feature store, econometrics, ML, GPU sequence model, figures, docs, CI, public-safety scan, and claim-ledger closeout.
