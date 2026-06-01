# maturity-wall-mispricing

Do equity markets fully price the refinancing risk embedded in public debt maturity schedules?

This repository builds a point-in-time U.S. firm-month panel from WRDS debt, loan, issuance, accounting, analyst, factor, rate, and equity-return data. The project asks whether debt maturity walls and debt-stack concentration predict subsequent stock returns, especially when financing conditions tighten.

## Headline Answer

The broad refinancing-pressure composite is noisy, but the maturity-concentration layer is much sharper. Firms with more concentrated debt maturity structures earn lower subsequent excess returns, and the result is strongest in financing-tightening states and after excluding microcaps.

| Result | Estimate |
| --- | ---: |
| Firm-month observations | 971,530 |
| Sample window | 2006-01 to 2025-11 |
| HHI fragility mean rank IC | -3.17% |
| HHI fragility rank IC t-stat | -6.07 |
| HHI tightening net annual return | 8.29% |
| HHI tightening net Sharpe | 0.52 |
| HHI ex-microcap FF5+UMD alpha t-stat | 2.50 |

![Strengthened cumulative returns](figures/paper/strengthened_cumulative_returns.png)

## Economic Idea

Debt maturity walls are public, but they are scattered across filing fields, loan contracts, issuance records, and accounting data. A near-term debt wall is not the whole mechanism. The sharper object is refinancing fragility: concentrated maturity schedules, weak liquidity, floating-rate exposure, secured-debt intensity, leverage, and limited refinancing capacity.

The empirical design constructs these objects at the firm-month level, applies conservative availability lags, and evaluates whether high-fragility firms underperform low-fragility firms over the following month.

## Main Evidence

The strongest evidence comes from maturity concentration. The HHI-based fragility signal has a negative monthly rank IC against next-month excess returns, consistent with high refinancing fragility being followed by lower equity returns.

![Rank IC](figures/paper/strengthened_rank_ic.png)

The top risk-adjusted result is the ex-microcap HHI variant. The best state-dependent result is the HHI portfolio restricted to financing-tightening states.

![Alpha t-stats](figures/paper/strengthened_alpha_tstats.png)

The trading diagnostics report long-low-fragility, short-high-fragility portfolios net of baseline turnover costs. The best-performing versions are concentrated in HHI and financing-tightening variants.

![Portfolio Sharpe](figures/paper/strengthened_portfolio_sharpe.png)

The capacity screen is included to keep the economic result connected to market frictions rather than only statistical fit.

![Capacity and turnover](figures/paper/strengthened_capacity_turnover.png)

## What Is Built

- WRDS schema audit and SQL extraction templates.
- Point-in-time firm-month feature store for maturity ladders, refinancing pressure, liquidity, leverage, attention, and issuance access.
- Fama-MacBeth slopes, decile sorts, double sorts, factor alphas, FDR diagnostics, bootstrap intervals, and local-projection event tests.
- ElasticNet, LightGBM, SHAP explainability, and a CUDA debt-ladder sequence model.
- Cost-aware equity long-short backtests with turnover and capacity diagnostics.
- Publication-ready PNG/PDF/SVG figures and CSV tables.
- A safety scan that blocks secrets, credentials, and raw licensed data from the repository.

## Repository Map

| Path | Contents |
| --- | --- |
| `src/mwm/` | Research pipeline modules |
| `scripts/run_stage.py` | Main stage runner |
| `scripts/run_on_allocation.sh` | Cluster wrapper for staged execution |
| `scripts/export_sql_templates.py` | SQL template export utility |
| `scripts/build_hiring_pack_pdf.py` | One-pager and demo-deck builder |
| `sql/` | Reproducible query templates |
| `configs/` | Dataset, feature, model, and backtest configuration |
| `tables/` | Derived publishable CSV outputs |
| `figures/paper/` | Derived publishable figure outputs |
| `reports/` | Claim ledger, table inventory, demo deck, and one-pager |
| `tests/` | Lightweight safety and pipeline tests |

## Reproduce

Install the package dependencies in a Python environment with WRDS access:

```bash
pip install -e .
```

Run the pipeline stages in order:

```bash
export MWM_ROOT="$PWD"
python scripts/run_stage.py schema_audit --root "$MWM_ROOT"
python scripts/run_stage.py smoke_pull --root "$MWM_ROOT"
python scripts/run_stage.py extract --root "$MWM_ROOT" --mode full
python scripts/run_stage.py features --root "$MWM_ROOT" --mode full
python scripts/run_stage.py econometrics --root "$MWM_ROOT" --mode full
python scripts/run_stage.py models --root "$MWM_ROOT" --mode full
python scripts/run_stage.py backtest --root "$MWM_ROOT" --mode full
python scripts/run_stage.py diagnostics --root "$MWM_ROOT" --mode full
python scripts/run_stage.py strengthen --root "$MWM_ROOT" --mode full
python scripts/run_stage.py figures --root "$MWM_ROOT" --mode full
python scripts/run_stage.py visual_qc --root "$MWM_ROOT" --mode full
python scripts/run_stage.py closeout --root "$MWM_ROOT" --mode full
python scripts/run_stage.py safety_scan --root "$MWM_ROOT"
```

The repository includes the scripts, SQL templates, derived tables, and figures needed to inspect the result. Licensed WRDS input data and local credential files are intentionally excluded.

## Selected Artifacts

- [Strengthened signal metrics](tables/strengthened_signal_metrics.csv)
- [Strengthened backtest metrics](tables/strengthened_backtest_metrics.csv)
- [Strengthened factor alphas](tables/strengthened_factor_alphas.csv)
- [Claim ledger](reports/claim_ledger.csv)
- [One-pager](reports/hiring_quant_one_pager.pdf)
- [Demo deck](reports/maturity_wall_demo_deck.pdf)

