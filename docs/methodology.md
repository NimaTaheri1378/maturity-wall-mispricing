# Methodology

## Data Stack

The pipeline audits WRDS schemas before extraction and freezes selected tables in `configs/schema_map.yml`. The full build uses Capital IQ capital-structure data, DealScan loan fields, SDC new issues, CRSP CIZ monthly equities, Compustat annual fundamentals, CCM links, Fama-French factors, FRB rate series, and IBES summary forecasts when available.

## Timing

Compustat fundamentals are activated with a six-month reporting lag. Debt-stack observations are activated after filing date plus one month when filing dates exist, otherwise after period end plus a conservative lag. Returns are next-month excess returns.

## Tests

The core tests are monthly Fama-MacBeth slopes, decile sorts, factor alphas, event-time local projections around financing shocks, alternative wall definitions, false-discovery-rate diagnostics, and block-bootstrap confidence intervals.

## ML

ElasticNet is the sparse linear benchmark. LightGBM is the main nonlinear tabular benchmark. A compact 1D convolutional sequence model uses the ordered debt ladder and runs on CUDA when available.
