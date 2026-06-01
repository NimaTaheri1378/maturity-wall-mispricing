from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from mwm.io import write_json
from mwm.paths import ensure_project_dirs, project_root


def _markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_None_"
    text = df.fillna("").astype(str)
    cols = list(text.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in text.iterrows():
        vals = [str(row[c]).replace("|", "\\|").replace("\n", " ") for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _table_inventory(root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((root / "tables").glob("*.csv")):
        df = _read_csv(path)
        rows.append(
            {
                "path": str(path.relative_to(root)),
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "nonempty": bool(len(df) > 0 and len(df.columns) > 0),
                "has_missing_only_columns": bool((df.isna().all(axis=0)).any()) if not df.empty else False,
            }
        )
    return pd.DataFrame(rows)


def _manifest_catalog(root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((root / "data" / "manifests").glob("*.json")):
        payload = _read_json(path)
        rows.append(
            {
                "path": str(path.relative_to(root)),
                "created_at_utc": payload.get("created_at_utc"),
                "mode": payload.get("mode"),
                "status": payload.get("status", "present"),
                "passed": payload.get("passed", payload.get("timing_passed", "")),
                "summary_keys": ",".join(sorted(payload.keys())[:12]),
            }
        )
    return pd.DataFrame(rows)


def _scalar(df: pd.DataFrame, row_filter: pd.Series, col: str) -> float | None:
    if df.empty or col not in df:
        return None
    vals = df.loc[row_filter, col]
    if vals.empty:
        return None
    try:
        return float(vals.iloc[0])
    except Exception:
        return None


def _claim_ledger(root: Path) -> pd.DataFrame:
    fmb = _read_csv(root / "tables" / "fama_macbeth_slopes.csv")
    alpha = _read_csv(root / "tables" / "factor_alphas.csv")
    boot = _read_csv(root / "tables" / "bootstrap_long_short.csv")
    metrics = _read_csv(root / "tables" / "model_evaluation_metrics.csv")
    bt = _read_csv(root / "tables" / "backtest_metrics.csv")
    strong_metrics = _read_csv(root / "tables" / "strengthened_signal_metrics.csv")
    strong_bt = _read_csv(root / "tables" / "strengthened_backtest_metrics.csv")
    strong_alpha = _read_csv(root / "tables" / "strengthened_factor_alphas.csv")
    timing = _read_csv(root / "reports" / "timing_audit.csv")

    refi_t = _scalar(fmb, fmb.get("term", pd.Series(dtype=str)).eq("refi_pressure"), "t_stat")
    refi_slope = _scalar(fmb, fmb.get("term", pd.Series(dtype=str)).eq("refi_pressure"), "mean_slope")
    ff_alpha_t = _scalar(alpha, alpha.get("model", pd.Series(dtype=str)).eq("FF5_UMD"), "alpha_t")
    boot_mean = _scalar(boot, pd.Series(True, index=boot.index), "annualized_mean")
    lgb_rmse = _scalar(metrics, metrics.get("signal", pd.Series(dtype=str)).eq("pred_lightgbm"), "rmse")
    en_rmse = _scalar(metrics, metrics.get("signal", pd.Series(dtype=str)).eq("pred_elastic_net"), "rmse")
    refi_net = _scalar(bt, bt.get("portfolio", pd.Series(dtype=str)).eq("refi_pressure_net"), "ann_return")
    best_strong = pd.DataFrame()
    if not strong_bt.empty and "variant" in strong_bt:
        best_strong = strong_bt[strong_bt["variant"].astype(str).str.endswith("_net", na=False)].sort_values("sharpe", ascending=False).head(1)
    best_strong_name = best_strong["variant"].iloc[0] if not best_strong.empty else None
    best_strong_sharpe = float(best_strong["sharpe"].iloc[0]) if not best_strong.empty and pd.notna(best_strong["sharpe"].iloc[0]) else None
    best_strong_ann = float(best_strong["ann_return"].iloc[0]) if not best_strong.empty and pd.notna(best_strong["ann_return"].iloc[0]) else None
    hhi_ic_t = _scalar(strong_metrics, strong_metrics.get("signal", pd.Series(dtype=str)).eq("fragility_hhi"), "rank_ic_t")
    best_alpha = None
    if not strong_alpha.empty and "alpha_t" in strong_alpha:
        best_alpha = float(strong_alpha["alpha_t"].dropna().max()) if strong_alpha["alpha_t"].dropna().size else None
    timing_pass = bool(not timing.empty and timing.get("passed", pd.Series(dtype=bool)).fillna(False).all())

    ml_strength = "not run"
    if lgb_rmse is not None and en_rmse is not None:
        ml_strength = "supports nonlinear gain" if lgb_rmse < en_rmse else "does not beat ElasticNet RMSE"

    rows = [
        {
            "module": "feature_store",
            "claim": "The repo builds a point-in-time firm-month refinancing feature store from WRDS sources.",
            "evidence_strength": "strong" if timing_pass else "needs timing review",
            "source_artifacts": "data/manifests/features_full.json; reports/timing_audit.csv",
            "allowed_wording": "The pipeline constructs a WRDS-backed firm-month panel with conservative availability lags.",
            "forbidden_wording": "The data are perfectly real-time at the security-event timestamp.",
            "caveats_and_next_gates": "Exact CIQ/DealScan update timestamps remain entitlement-dependent.",
        },
        {
            "module": "econometrics",
            "claim": "Refinancing pressure predicts lower subsequent equity returns.",
            "evidence_strength": "stronger but still claim-disciplined" if hhi_ic_t is not None and abs(hhi_ic_t) >= 2 else ("weak/mixed" if refi_t is None or abs(refi_t) < 2 else "statistically strong"),
            "source_artifacts": "tables/fama_macbeth_slopes.csv; tables/bootstrap_long_short.csv; tables/factor_alphas.csv; tables/strengthened_signal_metrics.csv; tables/strengthened_backtest_metrics.csv",
            "allowed_wording": f"The original composite is mixed; refi FMB slope={refi_slope}, t={refi_t}. The strengthened complexity layer improves diagnostics; fragility_hhi rank-IC t={hhi_ic_t}, best net variant={best_strong_name}, annualized return={best_strong_ann}, Sharpe={best_strong_sharpe}.",
            "forbidden_wording": "Every maturity-wall specification proves a tradable anomaly.",
            "caveats_and_next_gates": "Treat the strengthened layer as a sharpened mechanism result; require out-of-sample replication and stricter neutralization before strong anomaly language.",
        },
        {
            "module": "risk_adjustment",
            "claim": "The long-short spread survives standard factor adjustment.",
            "evidence_strength": "stronger in selected strengthened variants" if best_alpha is not None and best_alpha >= 2 else ("weak/mixed" if ff_alpha_t is None or abs(ff_alpha_t) < 2 else "statistically strong"),
            "source_artifacts": "tables/factor_alphas.csv; tables/factor_loadings.csv; tables/strengthened_factor_alphas.csv",
            "allowed_wording": f"Factor adjustment is reported transparently; original FF5+UMD alpha t={ff_alpha_t}, best strengthened alpha t={best_alpha}.",
            "forbidden_wording": "The strategy is orthogonal to common factors.",
            "caveats_and_next_gates": "Use factor loadings and rolling alphas as diagnostics, not proof of orthogonality.",
        },
        {
            "module": "ml",
            "claim": "ML adds incremental predictive value after structural refinancing features are engineered.",
            "evidence_strength": ml_strength,
            "source_artifacts": "data/manifests/models_full.json; tables/model_evaluation_metrics.csv; figures/paper/shap_beeswarm_summary.png",
            "allowed_wording": "ElasticNet, LightGBM, and the CUDA sequence model are benchmarked with out-of-sample diagnostics.",
            "forbidden_wording": "The nonlinear model is a production-ready alpha engine.",
            "caveats_and_next_gates": "LightGBM used CPU fallback in this environment; the sequence model used CUDA.",
        },
        {
            "module": "trading",
            "claim": "The equity-only implementation is cost-aware and capacity-aware.",
            "evidence_strength": "diagnostic" if refi_net is not None else "missing",
            "source_artifacts": "tables/backtest_metrics.csv; tables/capacity_turnover_report.csv; figures/paper/capacity_turnover_report.png",
            "allowed_wording": f"The directed refi-pressure portfolio is reported net of turnover costs; annualized net return={refi_net}.",
            "forbidden_wording": "The strategy is scalable or institutionally implementable without further execution analysis.",
            "caveats_and_next_gates": "TAQ-linked effective spread calibration remains an appendix extension.",
        },
    ]
    return pd.DataFrame(rows)


def _completion_matrix(root: Path) -> pd.DataFrame:
    checks = [
        ("schema_audit", root / "data" / "manifests" / "schema_audit.json"),
        ("schema_map", root / "configs" / "schema_map.yml"),
        ("full_extract", root / "data" / "manifests" / "extract_full.json"),
        ("feature_store", root / "data" / "manifests" / "features_full.json"),
        ("econometrics", root / "data" / "manifests" / "econometrics_full.json"),
        ("models", root / "data" / "manifests" / "models_full.json"),
        ("backtest", root / "data" / "manifests" / "backtest_full.json"),
        ("diagnostics", root / "data" / "manifests" / "diagnostics_full.json"),
        ("strengthened_empirics", root / "data" / "manifests" / "strengthen_full.json"),
        ("figures", root / "data" / "manifests" / "figures_full.json"),
        ("visual_qc", root / "reports" / "visual_checks" / "figure_qc_full.json"),
        ("public_safety", root / "data" / "manifests" / "public_safety_scan.json"),
        ("docs_site", root / "mkdocs.yml"),
        ("hiring_one_pager", root / "reports" / "hiring_quant_one_pager.md"),
        ("hiring_one_pager_pdf", root / "reports" / "hiring_quant_one_pager.pdf"),
        ("demo_deck_source", root / "docs" / "demo_deck.md"),
        ("demo_deck_pdf", root / "reports" / "maturity_wall_demo_deck.pdf"),
        ("interview_checklist", root / "docs" / "interview_checklist.md"),
        ("data_license", root / "DATA_LICENSE.md"),
        ("ci_workflow", root / ".github" / "workflows" / "ci.yml"),
    ]
    rows = []
    for requirement, path in checks:
        payload = _read_json(path) if path.suffix == ".json" else {}
        passed = path.exists()
        if requirement == "public_safety":
            passed = bool(payload.get("passed"))
        if requirement == "visual_qc":
            passed = bool(payload.get("all_resolution_ok")) and bool(payload.get("all_vector_exports_ok", True))
        rows.append({"requirement": requirement, "path": str(path.relative_to(root)), "present": path.exists(), "passed": bool(passed)})
    return pd.DataFrame(rows)


def run(root: Path, mode: str) -> None:
    dirs = ensure_project_dirs(root)
    inventory = _table_inventory(root)
    catalog = _manifest_catalog(root)
    claims = _claim_ledger(root)
    completion = _completion_matrix(root)

    inventory.to_csv(dirs["reports"] / "table_inventory.csv", index=False)
    catalog.to_csv(dirs["reports"] / "manifest_catalog.csv", index=False)
    claims.to_csv(dirs["reports"] / "claim_ledger.csv", index=False)
    completion.to_csv(dirs["reports"] / "completion_matrix.csv", index=False)

    blockers = completion[~completion["passed"]]
    audit = [
        "# Final Closeout Audit",
        "",
        f"Created: {datetime.now(UTC).isoformat(timespec='seconds').replace('+00:00', 'Z')}",
        f"Mode: {mode}",
        "",
        "## Status",
        "",
        "This audit is evidence-bound. It separates completed artifacts from claims that remain weak, mixed, or appendix-only.",
        "",
        "## Completion Matrix",
        "",
        _markdown_table(completion),
        "",
        "## Claim Ledger",
        "",
        _markdown_table(claims[["module", "evidence_strength", "allowed_wording", "forbidden_wording"]]),
        "",
        "## Remaining Blockers",
        "",
        _markdown_table(blockers) if not blockers.empty else "No closeout blockers detected by this audit.",
        "",
    ]
    (dirs["reports"] / "final_closeout_audit.md").write_text("\n".join(audit), encoding="utf-8")
    write_json(
        dirs["manifests"] / f"closeout_{mode}.json",
        {
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "mode": mode,
            "table_count": int(len(inventory)),
            "manifest_count": int(len(catalog)),
            "claim_count": int(len(claims)),
            "completion_checks": int(len(completion)),
            "completion_passed": bool(completion["passed"].all()) if not completion.empty else False,
            "blockers": blockers["requirement"].tolist(),
        },
    )
    print(f"closeout_ok completion_passed={bool(completion['passed'].all()) if not completion.empty else False}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()
    run(Path(args.root).resolve() if args.root else project_root(), mode=args.mode)


if __name__ == "__main__":
    main()
