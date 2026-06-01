from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from mwm.io import write_json, write_parquet
from mwm.paths import ensure_project_dirs, project_root


BADNESS_SIGNALS = [
    "fragility_hhi",
    "fragility_hhi_wall",
    "fragility_liquidity_adjusted",
]
STRUCTURAL_FEATURES = [
    "maturity_hhi",
    "maturity_wall_24m",
    "floating_rate_share",
    "secured_share",
    "book_leverage",
    "cash_to_assets",
    "interest_coverage",
    "analyst_coverage",
    "loan_due_24m",
    "revolver_share",
    "covenant_proxy",
    "issuance_access",
    "component_count",
]
CONTROL_COLS = ["size", "book_to_market_proxy", "momentum_12_2", "book_leverage"]
FACTOR_COLS = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _z_by_month(df: pd.DataFrame, col: str) -> pd.Series:
    x = _num(df[col])
    mu = x.groupby(df["date"]).transform("mean")
    sd = x.groupby(df["date"]).transform("std").replace(0, np.nan)
    return ((x - mu) / sd).clip(-5, 5)


def _load(root: Path) -> pd.DataFrame:
    df = pd.read_parquet(root / "data" / "processed" / "firm_month_features.parquet")
    df["date"] = pd.to_datetime(df["date"])
    for col in STRUCTURAL_FEATURES + CONTROL_COLS + ["next_excess_ret", "mktcap", "credit_spread", "dgs10", "dollar_vol", *FACTOR_COLS]:
        if col in df:
            df[col] = _num(df[col])
    return df


def _ensure_zscores(df: pd.DataFrame) -> pd.DataFrame:
    for col in STRUCTURAL_FEATURES:
        if col in df and f"z_{col}" not in df:
            df[f"z_{col}"] = _z_by_month(df, col)
    return df


def _monthly_residual(df: pd.DataFrame, y_col: str, controls: list[str]) -> pd.Series:
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for _, g in df.groupby("date"):
        cols = [y_col] + [c for c in controls if c in g]
        use = g[cols].apply(_num).dropna()
        if len(use) < max(60, 8 * len(cols)):
            continue
        try:
            res = sm.OLS(use[y_col], sm.add_constant(use[cols[1:]], has_constant="add")).fit()
        except Exception:
            continue
        out.loc[use.index] = res.resid
    return out


def _fit_train_fmb_weights(df: pd.DataFrame) -> pd.DataFrame:
    zcols = [f"z_{c}" for c in STRUCTURAL_FEATURES if f"z_{c}" in df.columns]
    controls = [c for c in CONTROL_COLS if c in df.columns]
    train = df[df["date"] <= pd.Timestamp("2016-12-31")].copy()
    rows = []
    for date, g in train.groupby("date"):
        cols = ["next_excess_ret"] + zcols + controls
        use = g[cols].apply(_num).dropna(subset=["next_excess_ret"])
        use = use.dropna(axis=1, how="all")
        xcols = [c for c in zcols + controls if c in use and use[c].notna().sum() > 80 and use[c].std() > 0]
        if len(use) < max(120, 8 * len(xcols)) or not xcols:
            continue
        use = use.dropna(subset=xcols)
        try:
            res = sm.OLS(use["next_excess_ret"], sm.add_constant(use[xcols], has_constant="add")).fit()
        except Exception:
            continue
        for col in zcols:
            if col in res.params:
                rows.append({"date": date, "feature": col, "slope": float(res.params[col])})
    slopes = pd.DataFrame(rows)
    if slopes.empty:
        return pd.DataFrame(columns=["feature", "mean_slope", "badness_weight", "n_months"])
    out = slopes.groupby("feature")["slope"].agg(["mean", "count"]).reset_index()
    out = out.rename(columns={"mean": "mean_slope", "count": "n_months"})
    out["badness_weight"] = -out["mean_slope"]
    out = out.sort_values("badness_weight", key=lambda s: s.abs(), ascending=False)
    return out


def _add_strengthened_signals(df: pd.DataFrame, dirs: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = _ensure_zscores(df.copy())
    df["fragility_hhi"] = df.get("z_maturity_hhi", np.nan)
    df["fragility_hhi_wall"] = (
        df.get("z_maturity_hhi", 0).fillna(0)
        + 0.50 * df.get("z_maturity_wall_24m", 0).fillna(0)
        + 0.25 * df.get("z_floating_rate_share", 0).fillna(0)
        + 0.25 * df.get("z_secured_share", 0).fillna(0)
        + 0.25 * df.get("z_book_leverage", 0).fillna(0)
        - 0.25 * df.get("z_cash_to_assets", 0).fillna(0)
        - 0.25 * df.get("z_interest_coverage", 0).fillna(0)
    )
    df["fragility_liquidity_adjusted"] = (
        df["fragility_hhi_wall"].fillna(0)
        + 0.20 * df.get("z_revolver_share", 0).fillna(0)
        + 0.20 * df.get("z_covenant_proxy", 0).fillna(0)
        - 0.20 * df.get("z_issuance_access", 0).fillna(0)
        - 0.15 * df.get("z_analyst_coverage", 0).fillna(0)
    )
    residual = _monthly_residual(df, "maturity_hhi", [c for c in CONTROL_COLS if c != "book_leverage"] + ["cash_to_assets"])
    df["fragility_hhi_residual"] = residual.groupby(df["date"]).transform(lambda x: (x - x.mean()) / x.std(ddof=1) if x.std(ddof=1) else np.nan)

    weights = _fit_train_fmb_weights(df)
    df["fragility_train_fmb"] = 0.0
    for row in weights.itertuples(index=False):
        if row.feature in df:
            df["fragility_train_fmb"] += float(row.badness_weight) * df[row.feature].fillna(0)
    weights.to_csv(dirs["tables"] / "strengthened_train_weights.csv", index=False)
    keep = ["permno", "date", *BADNESS_SIGNALS]
    write_parquet(dirs["processed"] / "strengthened_signals.parquet", df[keep])
    return df, weights


def _add_regimes(df: pd.DataFrame) -> pd.DataFrame:
    monthly = df[["date", "credit_spread", "dgs10"]].drop_duplicates("date").sort_values("date").copy()
    monthly["credit_spread_change"] = _num(monthly["credit_spread"]).diff()
    monthly["dgs10_change"] = _num(monthly["dgs10"]).diff()
    monthly["credit_spread_median_so_far"] = monthly["credit_spread"].expanding(min_periods=24).median()
    monthly["spread_change_p60_so_far"] = monthly["credit_spread_change"].expanding(min_periods=24).quantile(0.60)
    monthly["rate_change_p60_so_far"] = monthly["dgs10_change"].expanding(min_periods=24).quantile(0.60)
    monthly["high_credit_spread_regime"] = monthly["credit_spread"] >= monthly["credit_spread_median_so_far"]
    monthly["spread_widening_regime"] = monthly["credit_spread_change"] >= monthly["spread_change_p60_so_far"]
    monthly["rate_rising_regime"] = monthly["dgs10_change"] >= monthly["rate_change_p60_so_far"]
    monthly["financing_tightening_regime"] = monthly[["high_credit_spread_regime", "spread_widening_regime", "rate_rising_regime"]].any(axis=1)
    return df.merge(monthly[["date", "high_credit_spread_regime", "spread_widening_regime", "rate_rising_regime", "financing_tightening_regime"]], on="date", how="left")


def _portfolio_weights(g: pd.DataFrame, signal: str, sector_neutral: bool = False) -> pd.Series:
    if sector_neutral:
        sector = pd.to_numeric(g.get("sic", g.get("siccd")), errors="coerce")
        work = g.assign(_sector=(sector // 100).astype("Int64").astype(str))
        ranks = work.groupby("_sector")[signal].rank(pct=True)
        side = pd.Series(np.where(ranks >= 0.8, -1.0, np.where(ranks <= 0.2, 1.0, 0.0)), index=g.index)
        active = work[side != 0].copy()
        if active.empty:
            return pd.Series(dtype=float)
        active["_side"] = side.loc[active.index]
        active["_sector_weight"] = 1 / active["_sector"].nunique()
        w = active.groupby(["_sector", "_side"])["_side"].transform(lambda x: x / x.abs().sum()) * active["_sector_weight"]
        return w.clip(-0.02, 0.02)
    ranks = g[signal].rank(pct=True)
    side = pd.Series(np.where(ranks >= 0.9, -1.0, np.where(ranks <= 0.1, 1.0, 0.0)), index=g.index)
    active = g[side != 0].copy()
    if active.empty:
        return pd.Series(dtype=float)
    active["_side"] = side.loc[active.index]
    return active.groupby("_side")["_side"].transform(lambda x: x / x.abs().sum()).clip(-0.02, 0.02)


def _portfolio_returns(df: pd.DataFrame, signal: str, variant: str, regime_col: str | None = None, sector_neutral: bool = False, ex_microcap: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    use = df.dropna(subset=[signal, "next_excess_ret"]).copy()
    if ex_microcap and "mktcap" in use:
        cutoff = use.groupby("date")["mktcap"].transform(lambda x: x.quantile(0.2))
        use = use[use["mktcap"] >= cutoff].copy()
    rows = []
    positions = []
    for date, g in use.groupby("date"):
        if regime_col and not bool(g[regime_col].iloc[0]):
            rows.append({"date": date, f"{variant}_gross": 0.0, f"turnover_{variant}": 0.0, f"{variant}_net": 0.0, "active": False})
            continue
        w = _portfolio_weights(g, signal, sector_neutral=sector_neutral)
        if w.empty:
            continue
        active = g.loc[w.index, ["permno", "date", "next_excess_ret", "dollar_vol"]].copy()
        active["weight"] = w
        positions.append(active[["date", "permno", "weight", "dollar_vol"]])
        gross = float((active["weight"] * active["next_excess_ret"]).sum())
        rows.append({"date": date, f"{variant}_gross": gross, "active": True})
    ret = pd.DataFrame(rows)
    if ret.empty:
        return ret, pd.DataFrame()
    ret = ret.sort_values("date")
    if positions:
        pos = pd.concat(positions, ignore_index=True).sort_values(["permno", "date"])
        pos["prev_weight"] = pos.groupby("permno")["weight"].shift().fillna(0.0)
        turnover = pos.assign(turnover=(pos["weight"] - pos["prev_weight"]).abs()).groupby("date")["turnover"].sum().reset_index(name=f"turnover_{variant}")
        cap = pos.copy()
        cap["capacity_5pct_adv"] = 0.05 * _num(cap["dollar_vol"]) / cap["weight"].abs().replace(0, np.nan)
        cap_summary = cap.groupby("date").agg(
            n_names=("permno", "nunique"),
            gross_leverage=("weight", lambda x: x.abs().sum()),
            median_capacity_5pct_adv=("capacity_5pct_adv", "median"),
        ).reset_index()
    else:
        turnover = pd.DataFrame(columns=["date", f"turnover_{variant}"])
        cap_summary = pd.DataFrame()
    ret = ret.drop(columns=[f"turnover_{variant}"], errors="ignore").merge(turnover, on="date", how="left")
    ret[f"turnover_{variant}"] = ret[f"turnover_{variant}"].fillna(0.0)
    ret[f"{variant}_net"] = ret[f"{variant}_gross"].fillna(0.0) - ret[f"turnover_{variant}"] * 0.001
    cap_report = pd.DataFrame(
        [{
            "variant": variant,
            "signal": signal,
            "regime": regime_col or "always",
            "sector_neutral": sector_neutral,
            "ex_microcap": ex_microcap,
            "avg_turnover": float(ret[f"turnover_{variant}"].mean()),
            "active_months": int(ret["active"].sum()) if "active" in ret else int(len(ret)),
            "n_months": int(len(ret)),
            "avg_n_names": float(cap_summary["n_names"].mean()) if not cap_summary.empty else np.nan,
            "median_capacity_5pct_adv_millions": float(cap_summary["median_capacity_5pct_adv"].median() / 1_000_000) if not cap_summary.empty else np.nan,
        }]
    )
    return ret[["date", f"{variant}_gross", f"turnover_{variant}", f"{variant}_net", "active"]], cap_report


def _perf_metrics(r: pd.Series) -> dict[str, float | int]:
    x = _num(r).dropna()
    if x.empty:
        return {"ann_return": np.nan, "ann_vol": np.nan, "sharpe": np.nan, "max_drawdown": np.nan, "hit_rate": np.nan, "n_months": 0}
    curve = (1 + x).cumprod()
    ann_ret = x.mean() * 12
    ann_vol = x.std(ddof=1) * np.sqrt(12)
    return {
        "ann_return": float(ann_ret),
        "ann_vol": float(ann_vol),
        "sharpe": float(ann_ret / ann_vol) if ann_vol else np.nan,
        "max_drawdown": float((curve / curve.cummax() - 1).min()),
        "hit_rate": float((x > 0).mean()),
        "n_months": int(len(x)),
    }


def _factor_alphas(returns: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    fac = df[["date", *FACTOR_COLS]].drop_duplicates("date")
    rows = []
    for col in [c for c in returns.columns if c.endswith("_net")]:
        use = returns[["date", col]].merge(fac, on="date", how="inner").dropna()
        if len(use) < 36:
            continue
        specs = {"CAPM": ["mktrf"], "FF5_UMD": FACTOR_COLS}
        for model, factors in specs.items():
            res = sm.OLS(use[col].astype(float), sm.add_constant(use[factors].astype(float), has_constant="add")).fit(
                cov_type="HAC", cov_kwds={"maxlags": 6}
            )
            rows.append(
                {
                    "variant": col.replace("_net", ""),
                    "model": model,
                    "alpha_monthly": float(res.params["const"]),
                    "alpha_t": float(res.tvalues["const"]),
                    "n_months": int(res.nobs),
                }
            )
    return pd.DataFrame(rows)


def _signal_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for signal in BADNESS_SIGNALS:
        if signal not in df:
            continue
        monthly = []
        for _, g in df.dropna(subset=[signal, "next_excess_ret"]).groupby("date"):
            if len(g) < 80:
                continue
            ic = g[signal].rank().corr(g["next_excess_ret"].rank())
            monthly.append(ic)
        s = pd.Series(monthly, dtype=float).dropna()
        fmb = []
        for _, g in df.dropna(subset=[signal, "next_excess_ret"]).groupby("date"):
            cols = [signal] + [c for c in CONTROL_COLS if c in g]
            use = g[["next_excess_ret", *cols]].apply(_num).dropna()
            if len(use) < max(80, 8 * len(cols)):
                continue
            try:
                res = sm.OLS(use["next_excess_ret"], sm.add_constant(use[cols], has_constant="add")).fit()
            except Exception:
                continue
            if signal in res.params:
                fmb.append(float(res.params[signal]))
        beta = pd.Series(fmb, dtype=float).dropna()
        rows.append(
            {
                "signal": signal,
                "n_obs": int(df[signal].notna().sum()),
                "n_months_ic": int(len(s)),
                "rank_ic_mean": float(s.mean()) if len(s) else np.nan,
                "rank_ic_t": float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))) if len(s) > 1 and s.std(ddof=1) else np.nan,
                "fmb_slope": float(beta.mean()) if len(beta) else np.nan,
                "fmb_t": float(beta.mean() / (beta.std(ddof=1) / np.sqrt(len(beta)))) if len(beta) > 1 and beta.std(ddof=1) else np.nan,
                "expected_sign": "negative",
            }
        )
    return pd.DataFrame(rows)


def run(root: Path, mode: str) -> None:
    dirs = ensure_project_dirs(root)
    df = _load(root)
    df, weights = _add_strengthened_signals(df, dirs)
    df = _add_regimes(df)
    metrics = _signal_metrics(df)

    variants: list[tuple[str, str, str | None, bool, bool]] = []
    for signal in BADNESS_SIGNALS:
        if signal in df:
            variants.append((signal, signal, None, False, False))
            variants.append((signal, f"{signal}_tightening", "financing_tightening_regime", False, False))
    variants.extend(
        [
            ("fragility_hhi", "fragility_hhi_ex_microcap", None, False, True),
            ("fragility_hhi", "fragility_hhi_sector_neutral", None, True, False),
            ("fragility_hhi_wall", "fragility_hhi_wall_ex_microcap", None, False, True),
            ("fragility_hhi_wall", "fragility_hhi_wall_sector_neutral", None, True, False),
        ]
    )

    returns = None
    cap_reports = []
    for signal, variant, regime, sector_neutral, ex_microcap in variants:
        if signal not in df:
            continue
        ret, cap = _portfolio_returns(df, signal, variant, regime_col=regime, sector_neutral=sector_neutral, ex_microcap=ex_microcap)
        if ret.empty:
            continue
        cols = [c for c in ret.columns if c != "active"]
        returns = ret[cols] if returns is None else returns.merge(ret[cols], on="date", how="outer")
        if not cap.empty:
            cap_reports.append(cap)
    if returns is None:
        returns = pd.DataFrame()

    perf_rows = []
    for col in [c for c in returns.columns if c.endswith("_gross") or c.endswith("_net")]:
        row = {"variant": col}
        row.update(_perf_metrics(returns[col]))
        perf_rows.append(row)
    perf = pd.DataFrame(perf_rows).sort_values("sharpe", ascending=False) if perf_rows else pd.DataFrame()
    alphas = _factor_alphas(returns, df) if not returns.empty else pd.DataFrame()

    metrics.to_csv(dirs["tables"] / "strengthened_signal_metrics.csv", index=False)
    returns.to_csv(dirs["tables"] / "strengthened_long_short_returns.csv", index=False)
    perf.to_csv(dirs["tables"] / "strengthened_backtest_metrics.csv", index=False)
    alphas.to_csv(dirs["tables"] / "strengthened_factor_alphas.csv", index=False)
    if cap_reports:
        pd.concat(cap_reports, ignore_index=True).to_csv(dirs["tables"] / "strengthened_capacity_report.csv", index=False)
    write_json(
        dirs["manifests"] / f"strengthen_{mode}.json",
        {
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "mode": mode,
            "signal_rows": int(len(metrics)),
            "portfolio_variants": int(len(perf)),
            "factor_alpha_rows": int(len(alphas)),
            "train_weight_rows": int(len(weights)),
            "note": "Badness signals are high-fragility; portfolios are long low-fragility and short high-fragility.",
        },
    )
    print(f"strengthen_ok signals={len(metrics)} variants={len(perf)} alphas={len(alphas)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()
    run(Path(args.root).resolve() if args.root else project_root(), mode=args.mode)


if __name__ == "__main__":
    main()
