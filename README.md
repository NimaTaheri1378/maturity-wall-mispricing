# maturity-wall-mispricing

<p align="center">
  <a href="https://github.com/NimaTaheri1378/maturity-wall-mispricing/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/NimaTaheri1378/maturity-wall-mispricing/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-blue">
  <img alt="WRDS CRSP Compustat" src="https://img.shields.io/badge/data-WRDS%20%2B%20CRSP%20%2B%20Compustat-teal">
  <img alt="GPU ML" src="https://img.shields.io/badge/modeling-CUDA%20%2B%20LightGBM-darkgreen">
  <img alt="License MIT" src="https://img.shields.io/badge/License-MIT-yellow.svg">
</p>

Do equity markets fully price the refinancing risk embedded in public debt maturity schedules? **Answer:** not fully. The broad refinancing-pressure composite is mixed, but the maturity-concentration layer is sharp: firms with more concentrated debt maturity structures earn lower subsequent excess returns, especially in financing-tightening states and after excluding microcaps.

![Headline maturity-wall evidence](figures/paper/headline_maturity_wall_evidence.png)

## Headline Result

| Item | Full-run value |
| --- | ---: |
| Sample window | 2006-01 to 2025-11 |
| Point-in-time firm-month panel | 971,530 rows |
| Monthly IC windows | 239 months |
| Lead signal | Debt maturity HHI concentration |
| HHI rank IC versus next-month excess returns | -3.17%, `t = -6.07` |
| HHI + wall rank IC | -2.12%, `t = -5.59` |
| Liquidity-adjusted fragility rank IC | -2.12%, `t = -5.69` |
| Best FF5+UMD alpha | 0.72% per month, `t = 2.50` |
| Best net long-short in tightening states | 8.29% annual return, Sharpe 0.52 |
| Median 5% ADV capacity, tightening HHI portfolio | $17.3B |

## Visual Results

| Signal formation | Risk-adjusted performance |
| --- | --- |
| ![Strengthened rank IC](figures/paper/strengthened_rank_ic.png) | ![Strengthened alpha t-stats](figures/paper/strengthened_alpha_tstats.png) |
| **Rank IC.** Maturity-concentration variants have consistently negative rank information coefficients against next-month excess returns. | **Factor alphas.** The ex-microcap HHI portfolio has the cleanest FF5+UMD alpha, while tightening-state HHI also clears the conventional bar. |
| ![Strengthened cumulative returns](figures/paper/strengthened_cumulative_returns.png) | ![Strengthened capacity and turnover](figures/paper/strengthened_capacity_turnover.png) |
| **Cumulative returns.** Long-low-fragility, short-high-fragility portfolios are strongest for HHI concentration and financing-tightening filters. | **Implementation diagnostics.** Turnover and capacity screens keep the return evidence tied to tradable firm-month sorts rather than a purely statistical signal. |

## Core Idea

Public debt maturity schedules scatter across debt footnotes, loan contracts, issuance records, and accounting statements. A near-term wall alone is too blunt. The sharper object is refinancing fragility: how concentrated the maturity stack is, whether it arrives when credit conditions tighten, and whether the firm has enough liquidity and market access to absorb it.

The pipeline turns that idea into a point-in-time monthly panel, applies conservative availability lags, and tests whether high-fragility firms underperform low-fragility firms over the next month.

## Pipeline Architecture

```mermaid
flowchart LR
    A["WRDS debt, loans, issuance, accounting"] --> B["Point-in-time extract"]
    C["CRSP returns and market data"] --> B
    D["Rates, analyst attention, factors"] --> B
    B --> E["Firm-month feature store"]
    E --> F["Maturity wall and HHI fragility signals"]
    E --> G["Liquidity, leverage, refinancing access controls"]
    F --> H["Rank IC and Fama-MacBeth tests"]
    G --> H
    F --> I["Decile, double-sort, and cost-aware portfolios"]
    E --> J["ElasticNet, LightGBM, SHAP, CUDA sequence model"]
    H --> K["Aggregate tables and paper figures"]
    I --> K
    J --> K
```

## What the Repository Builds

- WRDS schema audit and SQL extraction templates for debt, loans, issuance, accounting, factors, rates, and equity returns.
- Point-in-time firm-month feature store for maturity ladders, debt-stack concentration, refinancing pressure, liquidity, leverage, attention, and issuance access.
- Empirical asset-pricing tests: monthly rank ICs, Fama-MacBeth slopes, decile sorts, double sorts, factor alphas, FDR diagnostics, bootstrap intervals, and local-projection event tests.
- ML diagnostics: ElasticNet, LightGBM, SHAP explainability, and a CUDA debt-ladder sequence model.
- Cost-aware long-short backtests with turnover and capacity diagnostics.
- Publication-ready aggregate tables, PNG/PDF/SVG figures, a one-pager, and a short demo deck.

## Repository Map

```text
maturity-wall-mispricing/
|-- configs/                 # dataset windows, features, models, backtest settings
|-- sql/                     # reproducible query templates
|-- scripts/
|   |-- run_stage.py          # main staged runner
|   |-- run_on_allocation.sh  # SLURM wrapper for compute-node execution
|   |-- export_sql_templates.py
|   `-- build_hiring_pack_pdf.py
|-- src/mwm/                 # data, features, econometrics, ML, figures, release checks
|-- tables/                  # derived aggregate CSV results
|-- figures/paper/           # publication and README figures
|-- reports/                 # claim ledger, inventories, one-pager, demo deck
`-- tests/                   # smoke, safety, and pipeline tests
```

## Reproduce

Install the package in a Python environment with WRDS access:

```bash
python -m pip install -e .
```

Run the staged pipeline:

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
python scripts/run_stage.py safety_scan --root "$MWM_ROOT" --mode full
```

On SLURM clusters, run the heavy stages on compute nodes. Licensed input data, private row-level panels, and local-only caches stay outside version control; the repository ships the scripts, SQL templates, aggregate tables, figures, and reports needed to inspect the result.

## Published Outputs

- [Strengthened signal metrics](tables/strengthened_signal_metrics.csv)
- [Strengthened backtest metrics](tables/strengthened_backtest_metrics.csv)
- [Strengthened factor alphas](tables/strengthened_factor_alphas.csv)
- [Strengthened capacity report](tables/strengthened_capacity_report.csv)
- [Claim ledger](reports/claim_ledger.csv)
- [Table inventory](reports/table_inventory.csv)
- [Quant one-pager](reports/hiring_quant_one_pager.pdf)
- [Demo deck](reports/maturity_wall_demo_deck.pdf)

## Skills Demonstrated

| Area | What this project demonstrates |
| --- | --- |
| Empirical asset pricing | Rank ICs, Fama-MacBeth regressions, decile portfolios, factor-adjusted alphas, FDR controls |
| Debt-market data engineering | Maturity ladder construction, refinancing-wall features, point-in-time availability discipline |
| Research computing | WRDS pulls, resumable manifests, SLURM execution, visual QC, release scans |
| Financial ML | ElasticNet, LightGBM, SHAP diagnostics, CUDA sequence modeling for debt ladders |
| Portfolio diagnostics | Cost-aware long-short returns, turnover, capacity, regime dependence, microcap exclusions |
| Research communication | Aggregate tables, paper-style figures, claim ledger, recruiter-facing one-pager and deck |

## License

Code is released under the MIT License. Aggregate tables and figures are intended for public research presentation. Third-party data products are not redistributed.
