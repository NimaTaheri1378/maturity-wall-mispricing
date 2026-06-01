from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from mwm.io import write_json
from mwm.paths import ensure_project_dirs, project_root


FEATURE_COLS = [
    "refi_pressure", "maturity_wall_24m", "floating_rate_share", "maturity_hhi",
    "book_leverage", "cash_to_assets", "interest_coverage", "size",
    "book_to_market_proxy", "momentum_12_2", "illiquidity_proxy",
]


def _numeric_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df[cols].replace([np.inf, -np.inf], np.nan).copy()
    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.astype(float)


def _load(root: Path) -> pd.DataFrame:
    df = pd.read_parquet(root / "data" / "processed" / "firm_month_features.parquet")
    df["date"] = pd.to_datetime(df["date"])
    numeric_cols = [
        "next_excess_ret", "refi_pressure", "maturity_wall_24m", "floating_rate_share",
        "maturity_hhi", "book_leverage", "cash_to_assets", "interest_coverage", "size",
        "book_to_market_proxy", "momentum_12_2", "illiquidity_proxy", "analyst_coverage",
        "credit_spread", "term_spread", "mktcap",
    ]
    for col in numeric_cols:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _deciles(df: pd.DataFrame) -> pd.DataFrame:
    work = df.dropna(subset=["refi_pressure", "next_excess_ret"]).copy()
    work["decile"] = work.groupby("date")["refi_pressure"].transform(
        lambda x: pd.qcut(x.rank(method="first"), 10, labels=False, duplicates="drop") + 1
    )
    dec = work.groupby(["date", "decile"]).agg(
        ret=("next_excess_ret", "mean"),
        n=("permno", "nunique"),
        avg_wall=("maturity_wall_24m", "mean"),
        avg_pressure=("refi_pressure", "mean"),
    ).reset_index()
    wide = dec.pivot(index="date", columns="decile", values="ret")
    if 1 in wide.columns and 10 in wide.columns:
        wide["ls_10_minus_1"] = wide[10] - wide[1]
    long_short = wide.reset_index()
    return dec, long_short


def _fama_macbeth(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cols = [c for c in FEATURE_COLS if c in df.columns]
    for date, g in df.groupby("date"):
        use = _numeric_frame(g, ["next_excess_ret"] + cols).dropna()
        if len(use) < max(50, len(cols) * 5):
            continue
        y = use["next_excess_ret"].astype(float)
        x = sm.add_constant(use[cols].astype(float), has_constant="add")
        try:
            res = sm.OLS(y, x).fit()
        except Exception:
            continue
        row = {"date": date}
        row.update(res.params.to_dict())
        rows.append(row)
    slopes = pd.DataFrame(rows)
    if slopes.empty:
        return pd.DataFrame(), slopes
    out_rows = []
    for col in [c for c in slopes.columns if c != "date"]:
        s = slopes[col].dropna()
        if len(s) < 12:
            continue
        mean = s.mean()
        se = s.std(ddof=1) / np.sqrt(len(s))
        out_rows.append({"term": col, "mean_slope": mean, "t_stat": mean / se if se else np.nan, "n_months": len(s)})
    return pd.DataFrame(out_rows), slopes


def _factor_alpha(ls: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    fac = df[["date", "mktrf", "smb", "hml", "rmw", "cma", "umd"]].drop_duplicates("date")
    ret = ls[["date", "ls_10_minus_1"]].merge(fac, on="date", how="inner")
    for col in ["ls_10_minus_1", "mktrf", "smb", "hml", "rmw", "cma", "umd"]:
        if col in ret:
            ret[col] = pd.to_numeric(ret[col], errors="coerce")
    ret = ret.dropna()
    rows = []
    specs = {
        "CAPM": ["mktrf"],
        "FF3": ["mktrf", "smb", "hml"],
        "FF5": ["mktrf", "smb", "hml", "rmw", "cma"],
        "FF5_UMD": ["mktrf", "smb", "hml", "rmw", "cma", "umd"],
    }
    for name, cols in specs.items():
        if len(ret) < len(cols) + 12:
            continue
        x = sm.add_constant(ret[cols].astype(float), has_constant="add")
        res = sm.OLS(ret["ls_10_minus_1"].astype(float), x).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
        rows.append({"model": name, "alpha_monthly": res.params["const"], "alpha_t": res.tvalues["const"], "n_months": int(res.nobs)})
    return pd.DataFrame(rows)


def _event_state(df: pd.DataFrame) -> pd.DataFrame:
    use = df.dropna(subset=["refi_pressure", "next_excess_ret", "credit_spread"]).copy()
    if use.empty:
        return pd.DataFrame()
    monthly = use[["date", "credit_spread"]].drop_duplicates("date").sort_values("date")
    monthly["spread_change"] = monthly["credit_spread"].diff()
    thresh = monthly["spread_change"].quantile(0.9)
    event_dates = set(monthly.loc[monthly["spread_change"] >= thresh, "date"])
    use["tightening_event"] = use["date"].isin(event_dates).astype(float)
    use["high_pressure"] = use.groupby("date")["refi_pressure"].transform(lambda x: x >= x.quantile(0.8)).astype(float)
    xcols = ["high_pressure", "tightening_event"]
    use["pressure_x_tightening"] = use["high_pressure"] * use["tightening_event"]
    xcols.append("pressure_x_tightening")
    reg = _numeric_frame(use, ["next_excess_ret"] + xcols).dropna()
    if len(reg) < 100:
        return pd.DataFrame()
    x = sm.add_constant(reg[xcols].astype(float), has_constant="add")
    res = sm.OLS(reg["next_excess_ret"].astype(float), x).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    return pd.DataFrame({"term": res.params.index, "coef": res.params.values, "t_stat": res.tvalues.values})


def _double_sorts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sort_vars = [
        ("maturity_hhi", "complexity"),
        ("analyst_coverage", "attention"),
        ("size", "size"),
        ("cash_to_assets", "cash_capacity"),
    ]
    base = df.dropna(subset=["refi_pressure", "next_excess_ret"]).copy()
    for var, label in sort_vars:
        if var not in base:
            continue
        use = base.dropna(subset=[var]).copy()
        if use.empty:
            continue
        use["state_bin"] = use.groupby("date")[var].transform(
            lambda x: pd.qcut(x.rank(method="first"), 3, labels=False, duplicates="drop") + 1
        )
        use["refi_decile"] = use.groupby(["date", "state_bin"])["refi_pressure"].transform(
            lambda x: pd.qcut(x.rank(method="first"), 5, labels=False, duplicates="drop") + 1
        )
        grp = use.groupby(["date", "state_bin", "refi_decile"])["next_excess_ret"].mean().reset_index()
        wide = grp.pivot_table(index=["date", "state_bin"], columns="refi_decile", values="next_excess_ret")
        if 1 not in wide or 5 not in wide:
            continue
        wide["spread_5_minus_1"] = wide[5] - wide[1]
        for (date, state), r in wide.reset_index().set_index(["date", "state_bin"]).iterrows():
            rows.append({"date": date, "sort_variable": label, "state_bin": state, "spread_5_minus_1": r["spread_5_minus_1"]})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    summary = out.groupby(["sort_variable", "state_bin"])["spread_5_minus_1"].agg(["mean", "std", "count"]).reset_index()
    summary["annualized_spread"] = summary["mean"] * 12
    summary["t_stat"] = summary["mean"] / (summary["std"] / np.sqrt(summary["count"]))
    return summary


def _bootstrap_long_short(ls: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    if "ls_10_minus_1" not in ls:
        return pd.DataFrame()
    r = pd.to_numeric(ls["ls_10_minus_1"], errors="coerce").dropna().to_numpy()
    if len(r) < 12:
        return pd.DataFrame()
    rng = np.random.default_rng(612)
    means = []
    block = min(6, max(1, len(r) // 4))
    for _ in range(n_boot):
        sample = []
        while len(sample) < len(r):
            start = rng.integers(0, max(1, len(r) - block + 1))
            sample.extend(r[start:start + block])
        means.append(np.mean(sample[: len(r)]) * 12)
    means = np.asarray(means)
    return pd.DataFrame(
        [{
            "portfolio": "refi_pressure_10_minus_1",
            "annualized_mean": float(np.mean(r) * 12),
            "ci_low": float(np.quantile(means, 0.025)),
            "ci_high": float(np.quantile(means, 0.975)),
            "n_months": int(len(r)),
            "block_months": int(block),
        }]
    )


def _subsample_slopes(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    samples = {
        "all": pd.Series(True, index=df.index),
        "ex_microcap": df["mktcap"] >= df.groupby("date")["mktcap"].transform(lambda x: x.quantile(0.2)),
        "high_credit_spread": df["credit_spread"] >= df["credit_spread"].median(),
        "low_credit_spread": df["credit_spread"] < df["credit_spread"].median(),
        "high_liquidity": df["illiquidity_proxy"] <= df.groupby("date")["illiquidity_proxy"].transform(lambda x: x.quantile(0.5)),
    }
    for name, mask in samples.items():
        use = df.loc[mask].copy()
        fmb, _ = _fama_macbeth(use)
        if fmb.empty:
            continue
        refi = fmb[fmb["term"] == "refi_pressure"]
        if not refi.empty:
            row = refi.iloc[0].to_dict()
            row["sample"] = name
            rows.append(row)
    return pd.DataFrame(rows)


def _placebo_and_fdr(fmb: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if fmb.empty:
        return pd.DataFrame(), pd.DataFrame()
    tests = fmb.copy()
    tests["p_value"] = 2 * stats.t.sf(np.abs(tests["t_stat"]), df=(tests["n_months"] - 1).clip(lower=1))
    tests = tests.sort_values("p_value").reset_index(drop=True)
    m = len(tests)
    tests["bh_q_value"] = (tests["p_value"] * m / (np.arange(m) + 1)).clip(upper=1)
    tests["bh_q_value"] = tests["bh_q_value"][::-1].cummin()[::-1]
    placebo = tests[tests["term"].isin(["book_leverage", "maturity_wall_24m", "refi_pressure"])].copy()
    placebo["test_family"] = np.where(placebo["term"] == "refi_pressure", "structural_refi_score", "coarse_debt_proxy")
    return placebo, tests


def run(root: Path, mode: str) -> None:
    dirs = ensure_project_dirs(root)
    df = _load(root)
    dec, ls = _deciles(df)
    fmb, monthly_slopes = _fama_macbeth(df)
    alpha = _factor_alpha(ls, df) if "ls_10_minus_1" in ls else pd.DataFrame()
    event = _event_state(df)
    double_sorts = _double_sorts(df)
    boot = _bootstrap_long_short(ls, n_boot=500 if mode == "smoke" else 3000)
    subsamples = _subsample_slopes(df)
    placebo, fdr = _placebo_and_fdr(fmb)
    dec.to_csv(dirs["tables"] / "decile_returns.csv", index=False)
    ls.to_csv(dirs["tables"] / "long_short_returns.csv", index=False)
    fmb.to_csv(dirs["tables"] / "fama_macbeth_slopes.csv", index=False)
    monthly_slopes.to_csv(dirs["tables"] / "fama_macbeth_monthly_slopes.csv", index=False)
    alpha.to_csv(dirs["tables"] / "factor_alphas.csv", index=False)
    event.to_csv(dirs["tables"] / "state_dependence_event_regression.csv", index=False)
    double_sorts.to_csv(dirs["tables"] / "double_sort_spreads.csv", index=False)
    boot.to_csv(dirs["tables"] / "bootstrap_long_short.csv", index=False)
    subsamples.to_csv(dirs["tables"] / "subsample_refi_slopes.csv", index=False)
    placebo.to_csv(dirs["tables"] / "placebo_coarse_debt_tests.csv", index=False)
    fdr.to_csv(dirs["tables"] / "fdr_signal_tests.csv", index=False)
    write_json(
        dirs["manifests"] / f"econometrics_{mode}.json",
        {
            "created_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "mode": mode,
            "rows": int(len(df)),
            "months": int(df["date"].nunique()),
            "decile_rows": int(len(dec)),
            "fmb_terms": int(len(fmb)),
            "alpha_models": int(len(alpha)),
            "double_sort_rows": int(len(double_sorts)),
            "bootstrap_rows": int(len(boot)),
            "subsample_rows": int(len(subsamples)),
            "fdr_tests": int(len(fdr)),
        },
    )
    print(f"econometrics_ok rows={len(df)} months={df['date'].nunique()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()
    run(Path(args.root).resolve() if args.root else project_root(), args.mode)


if __name__ == "__main__":
    main()
