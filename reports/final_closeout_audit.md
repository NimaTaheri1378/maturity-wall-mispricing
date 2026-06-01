# Final Closeout Audit

Created: 2026-06-01T05:21:15Z
Mode: full

## Status

This audit is evidence-bound. It separates completed artifacts from claims that remain weak, mixed, or appendix-only.

## Completion Matrix

| requirement | path | present | passed |
| --- | --- | --- | --- |
| schema_audit | data/manifests/schema_audit.json | True | True |
| schema_map | configs/schema_map.yml | True | True |
| full_extract | data/manifests/extract_full.json | True | True |
| feature_store | data/manifests/features_full.json | True | True |
| econometrics | data/manifests/econometrics_full.json | True | True |
| models | data/manifests/models_full.json | True | True |
| backtest | data/manifests/backtest_full.json | True | True |
| diagnostics | data/manifests/diagnostics_full.json | True | True |
| strengthened_empirics | data/manifests/strengthen_full.json | True | True |
| figures | data/manifests/figures_full.json | True | True |
| visual_qc | reports/visual_checks/figure_qc_full.json | True | True |
| public_safety | data/manifests/public_safety_scan.json | True | True |
| docs_site | mkdocs.yml | True | True |
| hiring_one_pager | reports/hiring_quant_one_pager.md | True | True |
| hiring_one_pager_pdf | reports/hiring_quant_one_pager.pdf | True | True |
| demo_deck_source | docs/demo_deck.md | True | True |
| demo_deck_pdf | reports/maturity_wall_demo_deck.pdf | True | True |
| interview_checklist | docs/interview_checklist.md | True | True |
| data_license | DATA_LICENSE.md | True | True |
| ci_workflow | .github/workflows/ci.yml | True | True |

## Claim Ledger

| module | evidence_strength | allowed_wording | forbidden_wording |
| --- | --- | --- | --- |
| feature_store | strong | The pipeline constructs a WRDS-backed firm-month panel with conservative availability lags. | The data are perfectly real-time at the security-event timestamp. |
| econometrics | stronger but still claim-disciplined | The original composite is mixed; refi FMB slope=0.0306573120466472, t=0.6678356253826218. The strengthened complexity layer improves diagnostics; fragility_hhi rank-IC t=-6.072943446145741, best net variant=fragility_hhi_tightening_net, annualized return=0.0828831671101305, Sharpe=0.5245857912230476. | Every maturity-wall specification proves a tradable anomaly. |
| risk_adjustment | stronger in selected strengthened variants | Factor adjustment is reported transparently; original FF5+UMD alpha t=-0.9187503050380464, best strengthened alpha t=2.5013270178356644. | The strategy is orthogonal to common factors. |
| ml | does not beat ElasticNet RMSE | ElasticNet, LightGBM, and the CUDA sequence model are benchmarked with out-of-sample diagnostics. | The nonlinear model is a production-ready alpha engine. |
| trading | diagnostic | The directed refi-pressure portfolio is reported net of turnover costs; annualized net return=0.0203601887141119. | The strategy is scalable or institutionally implementable without further execution analysis. |

## Remaining Blockers

No closeout blockers detected by this audit.
