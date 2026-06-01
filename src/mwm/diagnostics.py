from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from mwm.io import write_json
from mwm.paths import ensure_project_dirs, project_root


CONTROL_COLS = ["size", "book_to_market_proxy", "momentum_12_2", "book_leverage"]
FACTOR_SETS = {
    "CAPM": ["mktrf"],
    "FF3": ["mktrf", "smb", "hml"],
    "FF5": ["mktrf", "smb", "hml", "rmw", "cma"],
    "FF5_UMD": ["mktrf", "smb", "hml", "rmw", "cma", "umd"],
}


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _load(root: Path) -> pd.DataFrame:
    df = pd.read_parquet(root / "data" / "processed" / "firm_month_features.parquet")
    df["date"] = pd.to_datetime(df["date"])
    pred_path = root / "data" / "processed" / "model_predictions.parquet"
    if pred_path.exists():
        preds = pd.read_parquet(pred_path)
        preds["date"] = pd.to_datetime(preds["date"])
        keep = [
            c
            for c in ["permno", "date", "pred_elastic_net", "pred_lightgbm", "pred_sequence"]
            if c in preds.columns
        ]
        df = df.merge(preds[keep], on=["permno", "date"], how="left")
    for col in df.columns:
        if col not in {"ticker", "issuernm", "gvkey", "cusip", "securitytype", "sharetype"}:
            if df[col].dtype == object:
                continue
            df[col] = df[col]
    return df


def _auc(y: pd.Series, score: pd.Series) -> float:
    use = pd.DataFrame({"y": y, "score": score}).dropna()
    if use["y"].nunique() != 2:
        return np.nan
    ranks = use["score"].rank(method="average")
    n_pos = int(use["y"].sum())
    n_neg = int(len(use) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.nan
    return float((ranks[use["y"] == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _monthly_signal_metrics(df: pd.DataFrame) -> pd.DataFrame:
    signals = [
        c
        for c in [
            "refi_pressure",
            "maturity_wall_24m",
            "maturity_hhi",
            "pred_elastic_net",
            "pred_lightgbm",
            "pred_sequence",
        ]
        if c in df.columns
    ]
    rows = []
    for signal in signals:
        monthly = []
        use_all = df.dropna(subset=[signal, "next_excess_ret"]).copy()
        if use_all.empty:
            continue
        for date, g in use_all.groupby("date"):
            g = g.dropna(subset=[signal, "next_excess_ret"])
            if len(g) < 50:
                continue
            x = _num(g[signal])
            y = _num(g["next_excess_ret"])
            valid = x.notna() & y.notna()
            if valid.sum() < 50 or x[valid].nunique() < 2:
                continue
            spear = stats.spearmanr(x[valid], y[valid]).statistic
            pear = x[valid].corr(y[valid])
            try:
                res = sm.OLS(y[valid].astype(float), sm.add_constant(x[valid].astype(float), has_constant="add")).fit()
                r2 = res.rsquared
            except Exception:
                r2 = np.nan
            monthly.append({"date": date, "spearman_ic": spear, "pearson_ic": pear, "cs_r2": r2})
        m = pd.DataFrame(monthly)
        downside = (_num(use_all["next_excess_ret"]) < -0.05).astype(float)
        risk_score = -_num(use_all[signal]) if signal.startswith("pred_") else _num(use_all[signal])
        risk_prob = risk_score.rank(pct=True)
        try:
            calib = sm.OLS(downside, sm.add_constant(risk_prob, has_constant="add"), missing="drop").fit()
            calibration_slope = float(calib.params.iloc[-1])
        except Exception:
            calibration_slope = np.nan
        rmse = np.nan
        if signal.startswith("pred_"):
            rmse = float(np.sqrt(np.nanmean((_num(use_all[signal]) - _num(use_all["next_excess_ret"])) ** 2)))
        rank_ic_std = m["spearman_ic"].std(ddof=1) if not m.empty and len(m) > 1 else np.nan
        rows.append(
            {
                "signal": signal,
                "n_obs": int(len(use_all)),
                "n_months": int(m["date"].nunique()) if not m.empty else int(use_all["date"].nunique()),
                "unique_values": int(_num(use_all[signal]).nunique(dropna=True)),
                "rmse": rmse,
                "rank_ic_mean": float(m["spearman_ic"].mean()) if not m.empty else np.nan,
                "rank_ic_t": float(m["spearman_ic"].mean() / (rank_ic_std / np.sqrt(len(m)))) if not m.empty and len(m) > 1 and rank_ic_std else np.nan,
                "pearson_ic_mean": float(m["pearson_ic"].mean()) if not m.empty else np.nan,
                "cs_r2_mean": float(m["cs_r2"].mean()) if not m.empty else np.nan,
                "brier_downside": float(np.nanmean((risk_prob - downside) ** 2)),
                "downside_auc": _auc(downside, risk_prob),
                "calibration_slope": calibration_slope,
            }
        )
    return pd.DataFrame(rows)


def _monthly_fmb_for_signal(df: pd.DataFrame, signal: str) -> dict[str, float | int | str]:
    cols = [signal] + [c for c in CONTROL_COLS if c in df.columns]
    rows = []
    for _, g in df.groupby("date"):
        use = g.dropna(subset=["next_excess_ret"] + cols).copy()
        if len(use) < max(50, 5 * len(cols)):
            continue
        y = _num(use["next_excess_ret"])
        x = use[cols].apply(_num)
        try:
            res = sm.OLS(y, sm.add_constant(x, has_constant="add"), missing="drop").fit()
        except Exception:
            continue
        if signal in res.params:
            rows.append(float(res.params[signal]))
    s = pd.Series(rows, dtype=float).dropna()
    if len(s) < 12:
        return {"signal": signal, "mean_slope": np.nan, "t_stat": np.nan, "n_months": int(len(s))}
    se = s.std(ddof=1) / np.sqrt(len(s))
    return {"signal": signal, "mean_slope": float(s.mean()), "t_stat": float(s.mean() / se) if se else np.nan, "n_months": int(len(s))}


def _alternative_wall_tests(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    if "debt_due_12m" in work and "total_debt" in work:
        work["wall_12m_by_debt"] = _num(work["debt_due_12m"]) / _num(work["total_debt"]).replace(0, np.nan)
    if "debt_due_24m" in work and "at" in work:
        work["wall_24m_by_assets"] = _num(work["debt_due_24m"]) / _num(work["at"]).replace(0, np.nan)
    if "debt_due_24m" in work and "mktcap" in work:
        work["wall_24m_by_mktcap"] = _num(work["debt_due_24m"]) / _num(work["mktcap"]).replace(0, np.nan)
    if "debt_due_36m" in work and "total_debt" in work:
        work["wall_36m_by_debt"] = _num(work["debt_due_36m"]) / _num(work["total_debt"]).replace(0, np.nan)
    signals = [
        c
        for c in [
            "refi_pressure",
            "maturity_wall_24m",
            "wall_12m_by_debt",
            "wall_24m_by_assets",
            "wall_24m_by_mktcap",
            "wall_36m_by_debt",
        ]
        if c in work.columns
    ]
    return pd.DataFrame([_monthly_fmb_for_signal(work, s) for s in signals])


def _event_dates(monthly: pd.DataFrame, col: str, label: str) -> pd.DataFrame:
    if col not in monthly:
        return pd.DataFrame(columns=["event_date", "event_type", "shock"])
    shocks = monthly[["date", col]].dropna().sort_values("date").copy()
    shocks["shock"] = _num(shocks[col]).diff()
    threshold = shocks["shock"].quantile(0.90)
    out = shocks[shocks["shock"] >= threshold][["date", "shock"]].rename(columns={"date": "event_date"})
    out["event_type"] = label
    return out


def _local_projection_event_study(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    monthly = df[["date", "credit_spread", "dgs10"]].drop_duplicates("date").sort_values("date")
    events = pd.concat(
        [
            _event_dates(monthly, "credit_spread", "credit_spread_widening"),
            _event_dates(monthly, "dgs10", "ten_year_yield_increase"),
        ],
        ignore_index=True,
    )
    rows = []
    if events.empty:
        return pd.DataFrame(), pd.DataFrame()
    ret = df[["permno", "date", "next_excess_ret"]].copy()
    pressure = df[["permno", "date", "refi_pressure"]].dropna()
    for event_id, event in events.iterrows():
        event_date = pd.Timestamp(event["event_date"])
        formation_date = event_date - pd.offsets.MonthEnd(1)
        base = pressure[pressure["date"] == formation_date].copy()
        if len(base) < 100:
            continue
        q20, q80 = base["refi_pressure"].quantile([0.2, 0.8])
        base["group"] = np.where(base["refi_pressure"] >= q80, "high_pressure", np.where(base["refi_pressure"] <= q20, "low_pressure", "middle"))
        base = base[base["group"].isin(["high_pressure", "low_pressure"])][["permno", "group"]]
        for horizon in range(-6, 13):
            target_date = event_date + pd.offsets.MonthEnd(horizon)
            target = ret[ret["date"] == target_date].merge(base, on="permno", how="inner")
            if target.empty:
                continue
            means = target.groupby("group")["next_excess_ret"].mean()
            if {"high_pressure", "low_pressure"}.issubset(means.index):
                rows.append(
                    {
                        "event_id": int(event_id),
                        "event_type": event["event_type"],
                        "event_date": event_date,
                        "horizon_month": horizon,
                        "high_minus_low": float(means["high_pressure"] - means["low_pressure"]),
                        "low_minus_high": float(means["low_pressure"] - means["high_pressure"]),
                        "n_obs": int(len(target)),
                    }
                )
    detail = pd.DataFrame(rows)
    if detail.empty:
        return detail, pd.DataFrame()
    summary = detail.groupby(["event_type", "horizon_month"]).agg(
        mean_high_minus_low=("high_minus_low", "mean"),
        mean_low_minus_high=("low_minus_high", "mean"),
        std_high_minus_low=("high_minus_low", "std"),
        n_events=("event_id", "nunique"),
        n_event_horizon_obs=("n_obs", "sum"),
    ).reset_index()
    summary["t_high_minus_low"] = summary["mean_high_minus_low"] / (
        summary["std_high_minus_low"] / np.sqrt(summary["n_events"])
    )
    summary["cum_high_minus_low"] = summary.groupby("event_type")["mean_high_minus_low"].cumsum()
    summary["cum_low_minus_high"] = summary.groupby("event_type")["mean_low_minus_high"].cumsum()
    return detail, summary


def _factor_loadings(root: Path, df: pd.DataFrame) -> pd.DataFrame:
    path = root / "tables" / "long_short_returns.csv"
    if not path.exists():
        return pd.DataFrame()
    ls = pd.read_csv(path, parse_dates=["date"])
    if "ls_10_minus_1" not in ls:
        return pd.DataFrame()
    fac = df[["date", "mktrf", "smb", "hml", "rmw", "cma", "umd"]].drop_duplicates("date")
    ret = ls[["date", "ls_10_minus_1"]].merge(fac, on="date", how="inner").dropna()
    rows = []
    for model, cols in FACTOR_SETS.items():
        if len(ret) < len(cols) + 24:
            continue
        res = sm.OLS(ret["ls_10_minus_1"].astype(float), sm.add_constant(ret[cols].astype(float), has_constant="add")).fit(
            cov_type="HAC", cov_kwds={"maxlags": 6}
        )
        for term in res.params.index:
            rows.append(
                {
                    "model": model,
                    "term": "alpha" if term == "const" else term,
                    "coef": float(res.params[term]),
                    "t_stat": float(res.tvalues[term]),
                    "n_months": int(res.nobs),
                }
            )
    return pd.DataFrame(rows)


def _timing_audit(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    checks = {
        "compustat_six_month_availability": "available_date_x",
        "debt_stack_filing_plus_one_month": "available_date_y",
        "ccm_link_start": "linkdt",
    }
    for check, col in checks.items():
        if col not in df.columns:
            rows.append({"check": check, "available": False, "violations": np.nan, "n_checked": 0, "passed": False})
            continue
        use = df.dropna(subset=[col, "date"]).copy()
        if col == "linkdt":
            bad = pd.to_datetime(use[col]) > use["date"]
        else:
            bad = pd.to_datetime(use[col]) > use["date"]
        rows.append(
            {
                "check": check,
                "available": True,
                "violations": int(bad.sum()),
                "n_checked": int(len(use)),
                "passed": bool(bad.sum() == 0 and len(use) > 0),
            }
        )
    ciz = df[df["date"] >= pd.Timestamp("2025-01-31")]
    rows.append(
        {
            "check": "crsp_ciz_2025_present",
            "available": "mthcaldt" in df.columns or "yyyymm" in df.columns,
            "violations": 0 if len(ciz) > 0 else 1,
            "n_checked": int(len(ciz)),
            "passed": bool(len(ciz) > 0),
        }
    )
    return pd.DataFrame(rows)


def run(root: Path, mode: str) -> None:
    dirs = ensure_project_dirs(root)
    df = _load(root)
    signal_metrics = _monthly_signal_metrics(df)
    alt_tests = _alternative_wall_tests(df)
    event_detail, event_summary = _local_projection_event_study(df)
    loadings = _factor_loadings(root, df)
    timing = _timing_audit(df)

    signal_metrics.to_csv(dirs["tables"] / "model_evaluation_metrics.csv", index=False)
    alt_tests.to_csv(dirs["tables"] / "alternative_wall_tests.csv", index=False)
    event_detail.to_csv(dirs["tables"] / "local_projection_event_detail.csv", index=False)
    event_summary.to_csv(dirs["tables"] / "local_projection_event_study.csv", index=False)
    loadings.to_csv(dirs["tables"] / "factor_loadings.csv", index=False)
    timing.to_csv(dirs["reports"] / "timing_audit.csv", index=False)
    write_json(
        dirs["manifests"] / f"diagnostics_{mode}.json",
        {
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "mode": mode,
            "model_metric_rows": int(len(signal_metrics)),
            "alternative_wall_rows": int(len(alt_tests)),
            "event_detail_rows": int(len(event_detail)),
            "event_summary_rows": int(len(event_summary)),
            "factor_loading_rows": int(len(loadings)),
            "timing_checks": int(len(timing)),
            "timing_passed": bool(timing["passed"].all()) if not timing.empty else False,
        },
    )
    print(
        "diagnostics_ok "
        f"metrics={len(signal_metrics)} alt={len(alt_tests)} events={len(event_summary)} "
        f"loadings={len(loadings)} timing_passed={bool(timing['passed'].all()) if not timing.empty else False}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()
    run(Path(args.root).resolve() if args.root else project_root(), mode=args.mode)


if __name__ == "__main__":
    main()
