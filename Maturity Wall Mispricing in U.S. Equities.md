# Maturity Wall Mispricing in U.S. Equities

## Executive summary

The strongest **new** project I recommend is a debt-structure asset-pricing study rather than another options, filing-text, ownership-network, production-network, patent, bank-balance-sheet, mutual-fund, or corporate-bond relative-value project. Your uploaded notes already cover those lanes, so the cleanest way to keep this repository novel is to move into **equity pricing of corporate refinancing risk**: a point-in-time study of whether a firm’s public debt-maturity wall, refinancing capacity, and debt-stack complexity predict subsequent equity returns and downside risk. fileciteturn0file4 fileciteturn0file5 fileciteturn0file6 fileciteturn0file7 fileciteturn0file8 fileciteturn0file9 fileciteturn0file10 fileciteturn0file11 fileciteturn0file12

The project title should be:

**Maturity Wall Mispricing: Refinancing Pressure and the Cross-Section of U.S. Equity Returns**

The core research question is:

> **Do publicly observable debt-refinancing needs and debt-stack complexity create a priced, tradeable source of expected return in U.S. equities, especially when aggregate rates rise or credit spreads widen?**

This is sufficiently non-trivial for a PhD-level repo because it combines point-in-time debt-stack reconstruction, state-dependent identification, cross-sectional asset pricing, event-time validation, cost-aware portfolio construction, and explainable ML. It also fits your accessible WRDS universe well: the uploaded access inventory includes `ciq_capstrct`, `tr_dealscan`, `tr_sdc_ni`, `comp_na_daily_all`, `crsp_a_stock`, `crsp_a_ccm`, `ff_all`, `frb_all`, `tr_ibes`, and the relevant WRDS applications and linking products; those are enough to build a serious research stack even though the exact physical table names remain **unspecified until schema audit**. The CRSP/Compustat/Fama-French/FRED backbone is especially strong because CRSP’s current CIZ files provide more accurate daily-derived monthly returns, Kenneth French’s library publishes the benchmark factor and test-portfolio infrastructure, and FRED/ALFRED provide release-aware macro and credit-state data with vintage discipline. citeturn4view0turn5view0turn5view1turn21view0turn21view1turn22view0turn22view2

The empirical thesis should be simple and commercially legible: **the market is not equally efficient at processing capital-structure detail**. A firm with a large debt wall inside the next 12–24 months, weak interest coverage, limited cash, heavy floating-rate exposure, tight bank covenants, and poor external financing access should become more vulnerable when short rates or credit spreads move against it. Those vulnerabilities are public, but they are scattered across debt-security data, loan-facility data, issuance histories, and standard accounts. The repo’s contribution is to compress that information into a point-in-time **Refinancing Pressure Score** and test whether it forecasts returns, alphas, and crash risk out of sample. The ML layer should come **after** the structural signal, not instead of it, consistent with modern asset-pricing work that gets the best results when flexible models are tied to economic structure and no-arbitrage discipline rather than used as black boxes. citeturn9academia1turn8academia0turn9academia5

My recommended default sample is **January 2006 to December 2025**, with **2026 held out as an untouched demo window**. I recommend 2006 as the default start because ALFRED explicitly describes archival vintages “since 2006,” which is valuable for real-time macro conditioning, while the Kenneth French Data Library currently reports U.S. factor data through **March 2026** and documents the CRSP FIZ-to-CIZ transition that you will need to reconcile in every benchmark table. If your live WRDS audit shows earlier debt-stack coverage of sufficient quality, you can extend backward; at this stage, the exact lower bound remains **open-ended** and should be finalised only after the schema audit. citeturn22view2turn4view0turn5view0turn5view1

## Project thesis and motivation

The recommended project is an **equity asset-pricing study of refinancing risk**, not a corporate-finance descriptive paper. The idea is to ask whether the market underreacts to a firm’s *publicly observable financing fragility* and whether that underreaction is strongest when aggregate financing conditions tighten. The identifying share of the signal comes from the interaction of **pre-determined debt maturities** with **aggregate financing shocks**. Intuitively, the closer a firm is to a debt wall, the more a given move in rates or spreads should matter for its equity value. Because the debt schedule largely reflects financing decisions made well before the shock, the design has a credible mechanism-based identification angle even if it does not claim perfect causal purity. citeturn21view0turn21view1turn22view0

This project is attractive precisely because it avoids the crowded “another anomaly” format. A plain anomaly paper would sort on leverage or short-term debt. This repo should instead build a **structural refinancing state variable** with several layers: amount due soon, clustering of maturities, floating-rate share, bank-loan covenant tightness, reliance on revolvers, market-access history, and the firm’s liquid resources and profitability. That gives you a signal with clear economic interpretation and a natural route into econometric tests, tree-based models, and a small GPU-enabled deep extension. Recent deep asset-pricing work shows that flexible conditional models can improve Sharpe ratios, explained variation, and pricing errors, but the gain is most convincing when the features themselves already capture a disciplined economic mechanism. citeturn9academia1turn8academia0turn9academia5

The final README should state four pre-registered hypotheses.

| Hypothesis | Statement | Main test |
|---|---|---|
| Refinancing-pressure hypothesis | Firms with larger near-term maturity walls and weaker refinancing capacity earn lower subsequent risk-adjusted equity returns | Monthly Fama–MacBeth, decile sorts, long–short alphas |
| State-dependence hypothesis | The effect is stronger when Treasury yields rise, the term structure shifts adversely, or credit spreads widen | Interaction regressions, local projections, managed portfolios |
| Complexity-friction hypothesis | The effect is stronger when debt stacks are more complex and therefore harder to process | Double sorts and interaction terms with debt-ladder complexity |
| ML complementarity hypothesis | LightGBM and a debt-ladder sequence model outperform linear models only after the structural refinancing variables are engineered correctly | Strict walk-forward horse race |

The repo’s “hero result” should not be a single t-stat. It should be a coherent package of evidence: monotonic sorts, robust Fama–MacBeth slopes, event-time validation around large financing shocks, out-of-sample predictive gains, and a cost-aware long–short implementation that remains sensible after transaction-cost haircuts. That is the combination most likely to look credible both to academic readers and to hiring quants. citeturn4view0turn9academia1turn8academia0turn9academia5

## Data architecture and feature store

Use the following **WRDS-first** stack, all of which fits the user’s accessible-yes inventory as supplied in the conversation. The exact physical table names, variable names, and entitlement-specific wrappers remain **unspecified** until you run a schema audit, so the first script in the repository must discover and freeze them into a `schema_map.yml`. That is a reproducibility requirement, not a convenience.

| Layer | Primary source | Role in the project | Status at this stage |
|---|---|---|---|
| Debt stack | `ciq_capstrct` | Security-level and tranche-level debt maturity ladder | Accessible; exact tables unspecified |
| Private credit | `tr_dealscan` | Loan facilities, spreads, covenants, maturities, revolvers | Accessible; exact tables unspecified |
| Public issuance | `tr_sdc_ni` | Debt issuance history, market-access proxies, refinancing events | Accessible; exact tables unspecified |
| Equity returns | `crsp_a_stock` | Monthly and daily returns, prices, shares, delistings, volumes | Accessible; official benchmark backbone |
| Fundamentals | `comp_na_daily_all` | Profitability, leverage, cash, investment, issuance, coverage ratios | Accessible |
| Linkage | `crsp_a_ccm` | Point-in-time CRSP–Compustat mapping | Accessible; official benchmark backbone |
| Factors | `ff_all` plus French library | FF3, FF5, momentum and test portfolios for attribution | Accessible and publicly benchmarkable |
| Macro and rates | `frb_all` plus FRED/ALFRED | Rates, spreads, releases, state variables and vintages | Accessible/public |
| Attention controls | `tr_ibes` | Analyst coverage, dispersion, revision intensity | Accessible, advisable not essential |
| Optional cost appendix | TAQ daily + CRSP link products | Effective spreads and higher-quality equity cost calibration | Accessible, appendix rather than dependency |

The CRSP/French/FRED infrastructure matters for more than convenience. Kenneth French’s library explicitly documents that CRSP’s legacy **FIZ** format ended after the December 2024 release and that the U.S. research returns are now generated from **CIZ** starting with the January 2025 release; it also states that legacy monthly returns were month-to-month holding-period returns whereas CIZ monthly returns are compounded from daily returns with dividends reinvested on ex-dates. CRSP’s own CIZ summary and cross-reference guide explain the same shift, and they document the modern daily and monthly file families, previous-price fields, delist-related changes, and the new issuer-level metadata. That means your repo must carry a visible **data-version guard** in every benchmark regression and figure. citeturn4view0turn5view0turn5view1

The macro layer should be fully real-time aware. FRED’s API explicitly supports series, releases, release dates, release-tables, observations, and vintage dates, while ALFRED is designed to recover exactly the vintage that was available on a historical date. The repo should therefore default to **real-time macro conditioning** rather than revised hindsight data, at least for the headline rate and spread states. That detail materially improves the credibility of any event-time identification exercise around funding shocks. citeturn21view0turn21view1turn22view0turn22view2

The first deterministic pipeline should be:

```mermaid
flowchart LR
    A[Schema audit on WRDS] --> B[Pull debt stack from CIQ Capital Structure]
    A --> C[Pull loan facilities from DealScan]
    A --> D[Pull issuance history from SDC New Issues]
    A --> E[Pull CRSP, CCM, Compustat, FF, FRB]
    A --> F[Pull FRED and ALFRED macro vintages]

    B --> G[Debt-ladder builder]
    C --> G
    D --> G

    E --> H[Equity and fundamentals backbone]
    F --> I[Real-time macro state builder]

    G --> J[Refinancing feature store]
    H --> J
    I --> J

    J --> K[Econometric tests]
    J --> L[ML models]
    K --> M[Backtests and figure pack]
    L --> M
    M --> N[Paper README, docs site, slides, GitHub release]
```

The central object in the feature store should be a **firm-month debt ladder**. For each firm-month, create maturity buckets such as 0–6 months, 6–12 months, 12–24 months, 24–36 months, 36–60 months, 5–7 years, and 7–10 years. Then derive the two flagship constructs:

\[
\text{MaturityWall}_{i,t} = \frac{\text{Debt maturing within 24 months}}{\text{Total debt or enterprise value}}
\]

\[
\text{RefiPressure}_{i,t} = f(\text{Maturity wall},\ \text{cash \& coverage},\ \text{floating-rate share},\ \text{covenants},\ \text{issuance access},\ \text{macro state})
\]

The feature blocks should be disciplined and finite.

| Feature block | Examples | Why it matters |
|---|---|---|
| Debt wall | debt due in 0–12m, 12–24m, maturity HHI, “cliff” indicator, weighted average years to maturity | Core refinancing need |
| Debt composition | floating-rate share, secured share, public bond vs loan share, revolver share, covenant-lite indicator, covenant tightness proxies | Sensitivity to rates and private-credit conditions |
| Refinancing capacity | cash/assets, EBITDA/interest, net debt/EBITDA, unused revolvers, issuance history, rating/proxy, analyst coverage | Ability to survive the wall |
| Equity controls | size, B/M, profitability, investment, momentum, reversal, beta, idio vol, turnover, Amihud proxy | Standard asset-pricing discipline |
| Macro states | 2y, 5y, 10y yields; term spread; BBB/HY spread proxies; release shocks; VIX optional | State dependence |
| Interactions | maturity wall × rate move, floating-rate share × short-rate move, covenant tightness × spread widening, wall × liquidity | Mechanism and nonlinearity |

Because the exact timing fields inside `ciq_capstrct`, `tr_dealscan`, and `tr_sdc_ni` are not yet verified, the safest default is a **conservative one-month activation lag** after each month-end snapshot for the main paper, plus date-exact variants once the schema audit proves the relevant update timestamps. That choice should be explicit in the README. A point-in-time project is impressive only if the timing rules are stricter than strictly necessary. citeturn22view0turn22view2turn4view0

## Estimation and validation

The modelling stack should be layered from transparent to flexible. The empirical paper should start with canonical asset-pricing tests, then add strong tabular ML, then add one structured deep model that justifies the single 40 GB GPU.

| Model | Role | Keep in headline results |
|---|---|---|
| Univariate and double sorts | Economic intuition, monotonicity, tradability | Yes |
| Fama–MacBeth cross-sections | Canonical expected-return evidence | Yes |
| Local projections around financing shocks | Mechanism validation | Yes |
| Elastic Net | Sparse linear benchmark | Yes |
| LightGBM | Main nonlinear production model | Yes |
| Debt-ladder sequence net | Signature GPU extension | Yes, if stable |
| Full adversarial SDF model | Ambitious appendix | Optional |

The best **econometric core** is: monthly Fama–MacBeth slopes for next-month excess returns; characteristic-managed portfolios for factor-style interpretation; and local projections around large aggregate financing shocks. The local-projection layer matters because it shows whether firms with more severe ex ante maturity walls react more strongly when rates or spreads move unexpectedly. That is the cleanest bridge from “interesting predictor” to “plausible economic mechanism”. On the benchmarking side, use Kenneth French’s public factor and test-portfolio files to compute FF3, FF5, and momentum-adjusted alphas for your long–short strategy and for each prediction-sorted decile. citeturn4view0turn21view0turn21view1turn22view0

The best **ML core** is a hybrid rather than a model zoo. Use Elastic Net as the sparse challenger. Use **LightGBM** as the main nonlinear tabular model, because the official docs explicitly support GPU training by setting `device=gpu`, note that GPU acceleration also applies to regression and ranking, and show materially faster training in the tutorial benchmark. Pair LightGBM with **Optuna**, whose official documentation emphasises define-by-run search spaces, pruning of unpromising trials, and easy parallelisation across many workers. Use your 32+ CPU cores for Optuna orchestration and feature preprocessing, and reserve the GPU for the most expensive LightGBM studies or for the sequence model. citeturn33view2turn33view3turn26view1

The **deep extension** should respect the economic structure of the data rather than imitate NLP fashions. A debt stack is an ordered maturity ladder, so a compact **1D CNN or transformer-style sequence model** over maturity buckets is a better fit than a generic MLP. Inputs should be the bucket amounts, bucket shares, secured/floating flags, covenant proxies, and macro states; the output can be either expected next-month excess return or a joint output for return and downside-risk probability. That creates a genuinely structured ML extension while staying computationally reasonable on a single 40 GB GPU. The broader ML-in-asset-pricing literature and recent work on uncertainty-aware expected-return forecasting support this design choice: flexible models are valuable, but they should be paired with explicit forecast uncertainty and not treated as oracle machines. citeturn9academia1turn8academia0turn9academia5

Use the following evaluation grid.

| Category | Metrics |
|---|---|
| Cross-sectional fit | OOS rank IC, Spearman IC, monthly cross-sectional \(R^2\), decile spread monotonicity |
| Pure prediction | RMSE on excess returns, Brier score for downside-risk labels, calibration slope |
| Portfolio performance | annualised return, volatility, Sharpe, Sortino, max drawdown, information ratio, hit rate |
| Risk adjustment | FF3 alpha, FF5 alpha, FF5+UMD alpha, rolling alpha stability |
| Trading realism | turnover, average holding period, break-even cost, capacity by ADV participation |
| Statistical credibility | slope t-stats, bootstrap confidence intervals, portfolio-alpha p-values, multiple-testing-adjusted q-values |

For inference, use a conservative playbook. In the paper, report standard errors and p-values for Fama–MacBeth slopes and portfolio alphas; supplement them with a **block bootstrap** over months for long–short performance metrics; and apply **Benjamini–Hochberg false-discovery-rate control** across the family of materially related signal variants and horizon tests. The practical reason is simple: the user wants a hiring-quant-quality artefact, not a factor-zoo fishing exercise. False-discovery-rate control is designed precisely to handle multiple comparisons with more power than family-wise methods when many related hypotheses are tested. citeturn34search0turn34academia4

Robustness checks should be pre-planned rather than appended defensively. Run at least the following families: alternative debt-wall definitions; alternative normalisations by debt, EV, market cap, and assets; excluding financials and utilities; excluding microcaps; alternative activation lags; subsamples by tightening/easing regimes; excluding dates near large issuance announcements; industry-neutral and beta-neutral portfolios; and placebo models that replace point-in-time debt information with stale annual Compustat aggregates. The most important placebo is a deliberately coarse debt proxy, because that test shows whether the expensive debt-stack engineering actually matters. citeturn4view0turn5view0turn21view0turn22view0

## Implementation, visualisation, and GitHub build

The backtest should trade **equities only**, not bonds or loans. That keeps the strategy implementable, avoids OTC execution complications, and makes the repo legible to systematic-equity employers. Use monthly rebalancing as the headline frequency, formed at month-end using only information available by the formation date, then evaluate with daily execution assumptions underneath. Portfolio construction should proceed in layers: raw deciles; sector-neutral deciles; beta-neutral long–short; and a constrained rank-weighted implementation with position caps and turnover controls. Report both **gross** and **after-cost** performance. Cost modelling should use two tiers: a baseline model from CRSP turnover, price, and volume proxies, and an appendix calibration using TAQ-linked effective-spread estimates for the implementation universe. citeturn4view0turn5view0

The interpretability layer should be as polished as the performance layer. Use **SHAP** for LightGBM because the official documentation describes SHAP as a game-theoretic explanation framework based on Shapley values, with examples for tree models, linear models, neural networks, and model-agnostic usage. In practice, the repo should show: a global SHAP beeswarm; dependence plots for the maturity wall and coverage ratio; interaction plots for maturity wall × spread widening; and firm-level waterfall explanations for a small set of representative names. For the sequence model, use integrated gradients or simple occlusion over maturity buckets rather than forcing SHAP where it is not the natural tool. citeturn32view0turn32view2

The figure pack should be publication-grade from day one, and the final repository should store **high-resolution PNG and vector PDF/SVG** outputs. The minimum required figures are:

| Figure | Purpose |
|---|---|
| Heatmap of debt maturities by portfolio decile | Shows what the signal is economically sorting on |
| Cumulative gross and net long–short returns | Headline economic value |
| Rolling 36-month FF5+UMD alpha | Stability over time |
| Event-study plot around large rate/spread moves | Mechanism validation |
| Factor-loading bar chart | Risk-adjustment transparency |
| SHAP beeswarm and SHAP dependence plots | Model explainability |
| Waterfall explanation for a representative firm | Intuitive case study |
| Turnover–cost frontier | Trading realism |
| Decile spread chart with confidence bands | Cross-sectional monotonicity |
| Calibration plot for downside-risk probabilities | Classification credibility |

The codebase should be repository-first rather than notebook-first. A recommended structure is:

```text
maturity-wall-mispricing/
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
├── uv.lock
├── .gitignore
├── .env.example
├── configs/
│   ├── schema_map.yml
│   ├── data.yml
│   ├── features.yml
│   ├── models.yml
│   └── backtest.yml
├── sql/
│   ├── extract_ciq_capstrct.sql
│   ├── extract_dealscan.sql
│   ├── extract_sdc_ni.sql
│   ├── extract_crsp.sql
│   └── extract_compustat.sql
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── inference/
│   ├── backtest/
│   ├── plots/
│   └── utils/
├── notebooks/
│   ├── 00_schema_audit.ipynb
│   ├── 10_feature_audit.ipynb
│   ├── 20_baseline_results.ipynb
│   ├── 30_ml_results.ipynb
│   └── 40_figure_pack.ipynb
├── data/
│   ├── raw/              # gitignored
│   ├── interim/          # gitignored
│   ├── processed/        # gitignored
│   ├── manifests/
│   └── synthetic/
├── docs/
│   ├── index.md
│   ├── methodology.md
│   ├── results.md
│   ├── figures.md
│   └── api.md
├── figures/
│   ├── paper/
│   ├── slides/
│   └── web/
├── tables/
├── tests/
│   ├── test_links.py
│   ├── test_timing.py
│   ├── test_features.py
│   └── test_backtest.py
└── .github/
    └── workflows/
        ├── ci.yml
        ├── docs.yml
        └── smoke.yml
```

The documentation site should be built with **MkDocs**, which is explicitly designed for project documentation written in Markdown and can be hosted as a static site on **GitHub Pages**. GitHub’s documentation states that GitHub Actions automates workflows directly in the repository, and that GitHub Pages can publish a site from a branch or from a GitHub Actions workflow; Mermaid’s documentation states that it creates diagrams and visualisations from text and code. That combination is ideal for a polished public research repo. citeturn30view0turn31view1turn31view2turn31view3

The GitHub workflow should be conservative and professional.

| Workflow element | Recommended choice |
|---|---|
| Branching | `main`, `dev`, short-lived `feature/*` branches |
| PR policy | PRs into `dev`, squash merge into `main` after checks pass |
| CI | lint, unit tests on synthetic data, notebook smoke tests, docs build |
| Secrets | never store WRDS credentials; use repo/environment secrets only for deployment |
| Data policy | no proprietary raw data in Git; store manifests, hashes, schemas, synthetic fixtures only |
| Licensing | MIT or BSD-3-Clause for code; separate `DATA_LICENSE.md` stating proprietary data cannot be redistributed |
| Reproducibility | every table/figure writes metadata with sample dates, SQL hash, config hash, git commit |
| Release strategy | tag stable versions, attach slide deck and paper PDF as GitHub Releases assets |

Example Git commands:

```bash
git init
git checkout -b dev
git add .
git commit -m "Initial commit: schema audit, feature store, baseline tests"
git remote add origin git@github.com:<your-user>/maturity-wall-mispricing.git
git push -u origin dev

git checkout -b feature/lightgbm-refi-score
git add .
git commit -m "Add LightGBM model, SHAP plots, and cost-aware backtest"
git push -u origin feature/lightgbm-refi-score

git checkout dev
git merge --squash feature/lightgbm-refi-score
git commit -m "Merge nonlinear model stack"
git push origin dev

git checkout main
git merge --ff-only dev
git tag -a v0.1.0 -m "First reproducible research release"
git push origin main --tags
```

Estimated compute by step, given **1 GPU / 40 GB VRAM, 200 GB RAM, 32+ CPU cores**, should be treated as planning numbers rather than guarantees:

| Step | Estimated wall time | Main hardware |
|---|---:|---|
| Schema audit and sample pulls | 2–6 hours | CPU + WRDS |
| Full extraction and normalisation | 0.5–2 days | WRDS + CPU |
| Debt-ladder feature store build | 3–10 hours | CPU + RAM |
| Baseline econometric tests | 1–3 hours | CPU |
| LightGBM tuning with Optuna | 4–12 hours | CPU orchestration + GPU/CPU training |
| Sequence-model training | 6–24 hours | GPU |
| Cost-aware backtests | 2–8 hours | CPU |
| Full figure pack and paper tables | 3–8 hours | CPU |
| CI/doc deployment | 10–30 minutes | GitHub Actions |

Those estimates are realistic because the dataset is large enough to justify parallel ETL and multi-core Optuna studies, but still small enough that a single modern workstation with 200 GB RAM can comfortably hold a processed firm-month panel once the raw WRDS pulls have been reduced to analytical tables. LightGBM’s official docs also make clear that GPU acceleration is available for regression and ranking and can materially reduce training time. citeturn33view0turn33view2turn26view1

## Timeline and hiring-quant pack

A sensible end-to-end timeline is about **ten to twelve weeks** if run seriously, with the paper-quality public release at the end. The timeline below assumes that exact table names and field mappings are still open-ended and need to be frozen in week one.

```mermaid
gantt
    title Maturity Wall Mispricing Timeline
    dateFormat  YYYY-MM-DD
    axisFormat  %b %d

    section Foundation
    Schema audit and data dictionary          :a1, 2026-06-01, 5d
    Raw extraction and identifier QA          :a2, after a1, 7d

    section Feature Engineering
    Debt ladder and refinancing features      :b1, after a2, 10d
    Macro vintage and benchmark layer         :b2, after a2, 7d

    section Estimation
    Econometric baselines and sorts           :c1, after b1, 8d
    Event-time validation                     :c2, after b2, 6d

    section ML
    Elastic Net and LightGBM                  :d1, after c1, 8d
    Sequence model and uncertainty layer      :d2, after d1, 8d

    section Portfolio and Documentation
    Cost-aware backtests and robustness       :e1, after d1, 8d
    Figure pack and README paper              :e2, after e1, 7d
    Slides, one-pager, docs site, release     :e3, after e2, 5d
```

The milestone deliverables should be explicit.

| Milestone | Deliverable |
|---|---|
| Data freeze | `schema_map.yml`, manifests, extraction SQL, synthetic test fixtures |
| Research freeze | baseline tables, factor-adjusted alphas, first full figure pack |
| Model freeze | tuned LightGBM, SHAP outputs, sequence-model appendix |
| Trading freeze | net backtests, turnover and capacity report, cost appendix |
| Release freeze | GitHub tag, paper-style README, docs site, PDF slide deck, one-page summary |

The **one-page hiring-quant summary** should contain exactly five blocks: problem; data; signal construction; headline results; why it matters. Keep it visually spare. One good layout is left column for the economic thesis and datasets, right column for two hero figures: cumulative long–short returns and SHAP beeswarm. The deck should then expand that one-pager into a short **8–10 slide presentation**:

| Slide | Content |
|---|---|
| Title | Maturity Wall Mispricing and why it matters |
| Motivation | Why debt complexity is under-processed public information |
| Data | CIQ / DealScan / SDC / CRSP / Compustat / FF / FRED-ALFRED stack |
| Signal | Debt ladder, refinancing score, state interactions |
| Econometric evidence | sorts, Fama–MacBeth, event study |
| ML evidence | LightGBM and sequence model comparison |
| Trading evidence | gross/net returns, turnover, capacity, risk adjustment |
| Explainability | SHAP, waterfall, representative firm |
| Robustness | timing, placebo, sector-neutrality, alternative definitions |
| What I built | repo architecture, CI, docs site, reproducibility discipline |

The concise demo checklist for interviews should be:

- open with the one-sentence thesis, not the model list  
- show the debt-ladder heatmap before the Sharpe ratio  
- show one timing-clean event-study slide  
- show one factor-adjusted long–short chart  
- show one SHAP slide and one firm-level waterfall  
- explain where the GPU genuinely helped and where CPU parallelism was enough  
- explain why raw proprietary data are absent from GitHub and how reproducibility is preserved anyway  
- be ready to discuss portfolio capacity, turnover control, and how you would productionise daily monitoring.

The interview talking points should be equally compact:

- **Novelty:** not another options/text/network repo; this is financing-fragility asset pricing  
- **Identification:** predetermined debt schedule interacted with aggregate financing shocks  
- **Engineering:** point-in-time debt-stack builder, real-time macro vintages, CRSP CIZ reconciliation  
- **ML discipline:** structural signal first, nonlinear learner second  
- **Implementation:** equity-only, transaction-cost-aware, GitHub-ready  
- **Judgement:** conservative lags, no proprietary data leakage, reproducible manifests and tests.

Open questions and limitations should be stated plainly in the README. The key unresolved items today are: the exact physical WRDS schemas inside `ciq_capstrct`, `tr_dealscan`, and `tr_sdc_ni`; the exact timestamp fields available for point-in-time activation; how rich the covenant fields are in your specific DealScan entitlement; and whether the strongest cost appendix should rely only on CRSP proxies or extend to TAQ-linked effective spreads. None of those issues blocks the project, but each one changes how ambitious the main paper versus appendix should be. The correct workflow is therefore: **audit first, freeze schema and timing rules, then code**. citeturn30view0turn31view1turn31view2turn31view3turn21view0turn22view0