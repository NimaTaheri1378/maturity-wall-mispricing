# Reproducibility

Run stages through `scripts/run_stage.py` or the cluster wrapper `scripts/run_on_allocation.sh`.

The intended stage order is:

1. `schema_audit`
2. `smoke_pull`
3. `extract`
4. `features`
5. `econometrics`
6. `models`
7. `backtest`
8. `diagnostics`
9. `strengthen`
10. `figures`
11. `visual_qc`
12. `closeout`
13. `safety_scan`

The source repository includes code, SQL templates, derived tables, figures, and summary reports. Licensed WRDS inputs and local credential files remain outside Git.
