from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from mwm.io import write_json
from mwm.paths import ensure_project_dirs, project_root


STYLE = {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 160,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
}


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    for suffix in [".pdf", ".svg"]:
        fig.savefig(path.with_suffix(suffix), bbox_inches="tight")
    plt.close(fig)


def _load_features(root: Path) -> pd.DataFrame:
    df = pd.read_parquet(root / "data" / "processed" / "firm_month_features.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df


def debt_heatmap(root: Path, dirs: dict[str, Path]) -> None:
    df = _load_features(root).dropna(subset=["refi_pressure"])
    buckets = ["debt_due_6m", "debt_due_12m", "debt_due_24m", "debt_due_36m", "debt_due_60m", "debt_due_84m", "debt_due_120m"]
    buckets = [b for b in buckets if b in df]
    if not buckets:
        return
    df["decile"] = df.groupby("date")["refi_pressure"].transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False, duplicates="drop") + 1)
    mat = df.groupby("decile")[buckets].mean()
    mat = mat.div(mat.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.heatmap(mat, cmap="viridis", ax=ax, cbar_kws={"label": "Share of scheduled debt"})
    ax.set_title("Debt Maturity Ladder by Refinancing-Pressure Decile")
    ax.set_xlabel("Maturity bucket")
    ax.set_ylabel("Refinancing-pressure decile")
    _save(fig, dirs["figures_paper"] / "debt_ladder_heatmap.png")


def cumulative_returns(dirs: dict[str, Path]) -> None:
    path = dirs["tables"] / "cost_aware_backtests.csv"
    if not path.exists():
        return
    bt = pd.read_csv(path, parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(9.4, 5.1))
    for col in [c for c in bt.columns if c.endswith("_gross") or c.endswith("_net")]:
        curve = (1 + bt[col].fillna(0)).cumprod() - 1
        ax.plot(bt["date"], curve, label=col.replace("_", " "))
    ax.set_title("Cumulative Long-Short Returns")
    ax.set_ylabel("Cumulative return")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=8)
    _save(fig, dirs["figures_paper"] / "cumulative_long_short_returns.png")


def rolling_alpha(dirs: dict[str, Path]) -> None:
    path = dirs["tables"] / "long_short_returns.csv"
    if not path.exists():
        return
    ls = pd.read_csv(path, parse_dates=["date"])
    if "ls_10_minus_1" not in ls:
        return
    ls["rolling_36m_mean"] = ls["ls_10_minus_1"].rolling(36).mean() * 12
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(ls["date"], ls["rolling_36m_mean"], color="#1f77b4")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Rolling 36-Month Annualized Long-Short Return")
    ax.set_ylabel("Annualized return")
    _save(fig, dirs["figures_paper"] / "rolling_36m_alpha_proxy.png")


def factor_loadings(dirs: dict[str, Path]) -> None:
    path = dirs["tables"] / "factor_alphas.csv"
    if not path.exists():
        return
    alpha = pd.read_csv(path)
    if alpha.empty:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.barplot(data=alpha, x="model", y="alpha_monthly", ax=ax, color="#4c78a8")
    ax.set_title("Monthly Alpha by Risk-Adjustment Model")
    ax.set_ylabel("Monthly alpha")
    ax.set_xlabel("")
    _save(fig, dirs["figures_paper"] / "factor_adjusted_alphas.png")


def decile_spread(dirs: dict[str, Path]) -> None:
    path = dirs["tables"] / "decile_returns.csv"
    if not path.exists():
        return
    dec = pd.read_csv(path)
    if dec.empty:
        return
    summ = dec.groupby("decile")["ret"].agg(["mean", "std", "count"]).reset_index()
    summ["ann_mean"] = summ["mean"] * 12
    summ["se"] = summ["std"] / np.sqrt(summ["count"]) * 12
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.errorbar(summ["decile"], summ["ann_mean"], yerr=1.96 * summ["se"], marker="o", linewidth=1.6)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Refinancing-Pressure Decile Returns")
    ax.set_xlabel("Decile")
    ax.set_ylabel("Annualized next-month excess return")
    _save(fig, dirs["figures_paper"] / "decile_spread_confidence_bands.png")


def event_plot(dirs: dict[str, Path]) -> None:
    path = dirs["tables"] / "state_dependence_event_regression.csv"
    if not path.exists():
        return
    ev = pd.read_csv(path)
    if ev.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=ev[ev["term"] != "const"], x="term", y="coef", ax=ax, color="#59a14f")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("State-Dependence Regression Coefficients")
    ax.set_xlabel("")
    ax.set_ylabel("Coefficient")
    ax.tick_params(axis="x", rotation=20)
    _save(fig, dirs["figures_paper"] / "state_dependence_event_coefficients.png")


def local_projection_plot(dirs: dict[str, Path]) -> None:
    path = dirs["tables"] / "local_projection_event_study.csv"
    if not path.exists():
        return
    lp = pd.read_csv(path)
    if lp.empty:
        return
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for event_type, g in lp.groupby("event_type"):
        g = g.sort_values("horizon_month")
        ax.plot(g["horizon_month"], g["cum_low_minus_high"], marker="o", linewidth=1.6, label=event_type.replace("_", " "))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Event-Time Response Around Financing Shocks")
    ax.set_xlabel("Months from shock")
    ax.set_ylabel("Cumulative low-minus-high pressure return")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8)
    _save(fig, dirs["figures_paper"] / "local_projection_event_study.png")


def shap_plots(root: Path, dirs: dict[str, Path]) -> None:
    vpath = root / "data" / "processed" / "lightgbm_shap_values.parquet"
    xpath = root / "data" / "processed" / "lightgbm_shap_features.parquet"
    if not vpath.exists() or not xpath.exists():
        return
    vals = pd.read_parquet(vpath).drop(columns=["row_id"], errors="ignore")
    feats = pd.read_parquet(xpath)
    mean_abs = vals.abs().mean().sort_values(ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    mean_abs.sort_values().plot(kind="barh", ax=ax, color="#b07aa1")
    ax.set_title("LightGBM SHAP Importance")
    ax.set_xlabel("Mean absolute SHAP value")
    _save(fig, dirs["figures_paper"] / "shap_importance.png")
    target = "maturity_wall_24m" if "maturity_wall_24m" in feats else mean_abs.index[0]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.scatter(feats[target], vals[target], s=8, alpha=0.35)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"SHAP Dependence: {target}")
    ax.set_xlabel(target)
    ax.set_ylabel("SHAP value")
    _save(fig, dirs["figures_paper"] / "shap_dependence_maturity_wall.png")
    if "interest_coverage" in feats and "interest_coverage" in vals:
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        ax.scatter(feats["interest_coverage"], vals["interest_coverage"], s=8, alpha=0.35, color="#4c78a8")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title("SHAP Dependence: Interest Coverage")
        ax.set_xlabel("interest_coverage")
        ax.set_ylabel("SHAP value")
        _save(fig, dirs["figures_paper"] / "shap_dependence_interest_coverage.png")
    top = list(mean_abs.head(15).index)
    if top:
        plot_vals = vals[top].copy()
        plot_feats = feats[top].copy()
        fig, ax = plt.subplots(figsize=(8.6, 6.0))
        rng = np.random.default_rng(612)
        for y, col in enumerate(reversed(top)):
            x = plot_vals[col].to_numpy()
            color_raw = pd.to_numeric(plot_feats[col], errors="coerce")
            lo, hi = np.nanquantile(color_raw, [0.05, 0.95]) if color_raw.notna().any() else (0, 1)
            color = ((color_raw - lo) / (hi - lo)).clip(0, 1).fillna(0.5)
            jitter = rng.normal(0, 0.07, size=len(x))
            ax.scatter(x, y + jitter, c=color, cmap="viridis", s=8, alpha=0.55, linewidths=0)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(range(len(top)), list(reversed(top)))
        ax.set_title("LightGBM SHAP Beeswarm Summary")
        ax.set_xlabel("SHAP value")
        _save(fig, dirs["figures_paper"] / "shap_beeswarm_summary.png")
    if {"maturity_wall_24m", "credit_spread"}.issubset(feats.columns) and "maturity_wall_24m" in vals:
        fig, ax = plt.subplots(figsize=(7.6, 4.9))
        color = pd.to_numeric(feats["credit_spread"], errors="coerce")
        sc = ax.scatter(feats["maturity_wall_24m"], vals["maturity_wall_24m"], c=color, cmap="magma", s=10, alpha=0.45)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title("Maturity Wall SHAP by Credit-Spread State")
        ax.set_xlabel("maturity_wall_24m")
        ax.set_ylabel("SHAP value")
        fig.colorbar(sc, ax=ax, label="credit_spread")
        _save(fig, dirs["figures_paper"] / "shap_wall_spread_interaction.png")
    if not vals.empty:
        idx = vals.abs().sum(axis=1).sort_values(ascending=False).index[0]
        contrib = vals.loc[idx].sort_values(key=lambda s: s.abs(), ascending=False).head(12).sort_values()
        fig, ax = plt.subplots(figsize=(8.2, 5.0))
        colors = np.where(contrib >= 0, "#59a14f", "#e15759")
        ax.barh(contrib.index, contrib.values, color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title("Representative Firm SHAP Waterfall")
        ax.set_xlabel("Feature contribution to prediction")
        ax.set_ylabel("")
        _save(fig, dirs["figures_paper"] / "firm_level_waterfall.png")


def calibration_plot(root: Path, dirs: dict[str, Path]) -> None:
    p = root / "data" / "processed" / "model_predictions.parquet"
    if not p.exists():
        return
    pred = pd.read_parquet(p).dropna(subset=["pred_lightgbm", "next_excess_ret"])
    if pred.empty:
        return
    pred["downside"] = (pred["next_excess_ret"] < -0.05).astype(float)
    pred["bin"] = pd.qcut(pred["pred_lightgbm"].rank(method="first"), 10, labels=False, duplicates="drop") + 1
    cal = pred.groupby("bin").agg(avg_pred=("pred_lightgbm", "mean"), downside_rate=("downside", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(cal["avg_pred"], cal["downside_rate"], marker="o")
    ax.set_title("Downside-Risk Calibration by Prediction Bin")
    ax.set_xlabel("Average LightGBM prediction")
    ax.set_ylabel("Realized Pr(return < -5%)")
    _save(fig, dirs["figures_paper"] / "downside_calibration.png")


def turnover_frontier(dirs: dict[str, Path]) -> None:
    p = dirs["tables"] / "cost_aware_backtests.csv"
    if not p.exists():
        return
    bt = pd.read_csv(p)
    turnover_cols = [c for c in bt.columns if c == "turnover" or c.startswith("turnover")]
    if not turnover_cols:
        return
    turnover = bt[turnover_cols].mean(axis=1)
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for col in [c for c in bt.columns if c.endswith("_gross")]:
        ax.scatter(turnover, bt[col], s=9, alpha=0.40, label=col.replace("_gross", "").replace("_", " "))
    ax.set_title("Turnover-Cost Frontier")
    ax.set_xlabel("Monthly turnover")
    ax.set_ylabel("Gross monthly return")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=8)
    _save(fig, dirs["figures_paper"] / "turnover_cost_frontier.png")


def capacity_plot(dirs: dict[str, Path]) -> None:
    p = dirs["tables"] / "capacity_turnover_report.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    sns.scatterplot(
        data=df,
        x="avg_turnover",
        y="median_capacity_5pct_adv_millions",
        hue="portfolio",
        s=80,
        ax=ax,
    )
    ax.set_title("Capacity and Turnover Diagnostics")
    ax.set_xlabel("Average monthly turnover")
    ax.set_ylabel("Median capacity at 5% ADV ($mm)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8)
    _save(fig, dirs["figures_paper"] / "capacity_turnover_report.png")


def model_metrics_plot(dirs: dict[str, Path]) -> None:
    p = dirs["tables"] / "model_evaluation_metrics.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    order = df.sort_values("rank_ic_mean")["signal"]
    sns.barplot(data=df, y="signal", x="rank_ic_mean", order=order, ax=ax, color="#4c78a8")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Out-of-Sample Rank IC by Signal")
    ax.set_xlabel("Mean monthly Spearman IC")
    ax.set_ylabel("")
    _save(fig, dirs["figures_paper"] / "model_evaluation_rank_ic.png")


def factor_loading_plot(dirs: dict[str, Path]) -> None:
    p = dirs["tables"] / "factor_loadings.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    use = df[(df["model"] == "FF5_UMD") & (df["term"] != "alpha")].copy()
    if use.empty:
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    sns.barplot(data=use, x="term", y="coef", ax=ax, color="#9c755f")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("FF5+UMD Factor Loadings")
    ax.set_xlabel("")
    ax.set_ylabel("Loading")
    _save(fig, dirs["figures_paper"] / "factor_loading_bar_chart.png")


def _pretty_strengthened_label(label: str) -> str:
    label = label.replace("_gross", "").replace("_net", "")
    parts = []
    if "liquidity_adjusted" in label:
        parts.append("Liquidity-adjusted")
    elif "hhi_wall" in label:
        parts.append("HHI + wall")
    elif "hhi" in label:
        parts.append("HHI concentration")
    else:
        parts.append(label.replace("fragility_", "").replace("_", " ").title())
    if "tightening" in label:
        parts.append("tightening")
    if "ex_microcap" in label:
        parts.append("ex microcap")
    if "sector_neutral" in label:
        parts.append("sector neutral")
    return ", ".join(parts)


def strengthened_signal_plots(dirs: dict[str, Path]) -> None:
    metrics_path = dirs["tables"] / "strengthened_signal_metrics.csv"
    bt_path = dirs["tables"] / "strengthened_backtest_metrics.csv"
    ret_path = dirs["tables"] / "strengthened_long_short_returns.csv"
    alpha_path = dirs["tables"] / "strengthened_factor_alphas.csv"
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        if not metrics.empty:
            metrics["label"] = metrics["signal"].map(_pretty_strengthened_label)
            fig, ax = plt.subplots(figsize=(8.5, 4.8))
            order = metrics.sort_values("rank_ic_mean")["label"]
            sns.barplot(data=metrics, y="label", x="rank_ic_mean", order=order, ax=ax, color="#4c78a8")
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_title("Strengthened Badness Signals: Rank IC")
            ax.set_xlabel("Mean monthly Spearman IC vs next excess return")
            ax.set_ylabel("")
            _save(fig, dirs["figures_paper"] / "strengthened_rank_ic.png")
    if bt_path.exists():
        bt = pd.read_csv(bt_path)
        use = bt[bt["variant"].str.endswith("_net", na=False)].copy() if not bt.empty else pd.DataFrame()
        if not use.empty:
            use = use.sort_values("sharpe", ascending=False).head(12)
            use["label"] = use["variant"].map(_pretty_strengthened_label)
            fig, ax = plt.subplots(figsize=(9.0, 5.0))
            sns.barplot(data=use, y="label", x="sharpe", ax=ax, color="#59a14f")
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_title("Strengthened Portfolio Net Sharpe")
            ax.set_xlabel("Net Sharpe")
            ax.set_ylabel("")
            _save(fig, dirs["figures_paper"] / "strengthened_portfolio_sharpe.png")
    if ret_path.exists():
        ret = pd.read_csv(ret_path, parse_dates=["date"])
        cols = [
            c
            for c in [
                "fragility_hhi_net",
                "fragility_hhi_tightening_net",
                "fragility_hhi_ex_microcap_net",
                "fragility_hhi_wall_net",
                "fragility_hhi_wall_ex_microcap_net",
            ]
            if c in ret.columns
        ]
        if cols:
            fig, ax = plt.subplots(figsize=(9.2, 5.0))
            for col in cols:
                ax.plot(ret["date"], (1 + ret[col].fillna(0)).cumprod() - 1, label=_pretty_strengthened_label(col))
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_title("Strengthened Signal Cumulative Net Returns")
            ax.set_ylabel("Cumulative return")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8)
            _save(fig, dirs["figures_paper"] / "strengthened_cumulative_returns.png")
    if alpha_path.exists():
        alpha = pd.read_csv(alpha_path)
        use = alpha[alpha["model"] == "FF5_UMD"].copy() if not alpha.empty else pd.DataFrame()
        if not use.empty:
            use = use.sort_values("alpha_t", ascending=False).head(12)
            use["label"] = use["variant"].map(_pretty_strengthened_label)
            fig, ax = plt.subplots(figsize=(9.0, 5.0))
            sns.barplot(data=use, y="label", x="alpha_t", ax=ax, color="#b07aa1")
            ax.axvline(0, color="black", linewidth=0.8)
            ax.axvline(2, color="black", linewidth=0.8, linestyle="--")
            ax.set_title("Strengthened FF5+UMD Alpha t-Statistics")
            ax.set_xlabel("Alpha t-stat")
            ax.set_ylabel("")
            _save(fig, dirs["figures_paper"] / "strengthened_alpha_tstats.png")
    cap_path = dirs["tables"] / "strengthened_capacity_report.csv"
    if cap_path.exists():
        cap = pd.read_csv(cap_path)
        if not cap.empty:
            preferred = [
                "fragility_hhi",
                "fragility_hhi_tightening",
                "fragility_hhi_ex_microcap",
                "fragility_hhi_wall",
                "fragility_hhi_wall_ex_microcap",
                "fragility_liquidity_adjusted",
            ]
            use = cap[cap["variant"].isin(preferred)].copy()
            if use.empty:
                use = cap.copy()
            use["label"] = use["variant"].map(_pretty_strengthened_label)
            fig, ax = plt.subplots(figsize=(8.0, 4.8))
            sns.scatterplot(
                data=use,
                x="avg_turnover",
                y="median_capacity_5pct_adv_millions",
                hue="label",
                s=85,
                ax=ax,
            )
            ax.set_title("Strengthened Capacity and Turnover")
            ax.set_xlabel("Average monthly turnover")
            ax.set_ylabel("Median 5% ADV capacity ($mm)")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8)
            _save(fig, dirs["figures_paper"] / "strengthened_capacity_turnover.png")


def double_sort_heatmap(dirs: dict[str, Path]) -> None:
    p = dirs["tables"] / "double_sort_spreads.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    mat = df.pivot_table(index="sort_variable", columns="state_bin", values="annualized_spread")
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, cbar_kws={"label": "Annualized spread"})
    ax.set_title("Double-Sort Refinancing-Pressure Spreads")
    ax.set_xlabel("Conditioning tercile")
    ax.set_ylabel("")
    _save(fig, dirs["figures_paper"] / "double_sort_refi_spreads.png")


def bootstrap_ci(dirs: dict[str, Path]) -> None:
    p = dirs["tables"] / "bootstrap_long_short.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    r = df.iloc[0]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.errorbar(
        r["annualized_mean"],
        [0],
        xerr=[[r["annualized_mean"] - r["ci_low"]], [r["ci_high"] - r["annualized_mean"]]],
        fmt="o",
        color="#4c78a8",
        capsize=5,
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks([0], ["Refi pressure 10-1"])
    ax.set_title("Block-Bootstrap Long-Short Confidence Interval")
    ax.set_xlabel("Annualized return")
    _save(fig, dirs["figures_paper"] / "bootstrap_long_short_ci.png")


def subsample_slopes(dirs: dict[str, Path]) -> None:
    p = dirs["tables"] / "subsample_refi_slopes.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    sns.barplot(data=df, x="sample", y="mean_slope", ax=ax, color="#f28e2b")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Refinancing-Pressure Slopes by Subsample")
    ax.set_xlabel("")
    ax.set_ylabel("Fama-MacBeth slope")
    ax.tick_params(axis="x", rotation=20)
    _save(fig, dirs["figures_paper"] / "subsample_refi_slopes.png")


def fdr_plot(dirs: dict[str, Path]) -> None:
    p = dirs["tables"] / "fdr_signal_tests.csv"
    if not p.exists():
        return
    df = pd.read_csv(p).head(12)
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8.3, 5.0))
    sns.barplot(data=df, y="term", x="bh_q_value", ax=ax, color="#76b7b2")
    ax.axvline(0.10, color="black", linestyle="--", linewidth=0.9)
    ax.set_title("Multiple-Testing Adjusted Signal Evidence")
    ax.set_xlabel("Benjamini-Hochberg q-value")
    ax.set_ylabel("")
    _save(fig, dirs["figures_paper"] / "fdr_signal_tests.png")


def run(root: Path, mode: str) -> None:
    dirs = ensure_project_dirs(root)
    plt.rcParams.update(STYLE)
    sns.set_theme(style="whitegrid", context="paper")
    debt_heatmap(root, dirs)
    cumulative_returns(dirs)
    rolling_alpha(dirs)
    factor_loadings(dirs)
    decile_spread(dirs)
    event_plot(dirs)
    local_projection_plot(dirs)
    shap_plots(root, dirs)
    calibration_plot(root, dirs)
    turnover_frontier(dirs)
    capacity_plot(dirs)
    model_metrics_plot(dirs)
    factor_loading_plot(dirs)
    strengthened_signal_plots(dirs)
    double_sort_heatmap(dirs)
    bootstrap_ci(dirs)
    subsample_slopes(dirs)
    fdr_plot(dirs)
    figs = sorted(str(p) for p in dirs["figures_paper"].glob("*.png"))
    write_json(
        dirs["manifests"] / f"figures_{mode}.json",
        {
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "mode": mode,
            "figures": figs,
            "n_figures": len(figs),
            "n_pdf": len(list(dirs["figures_paper"].glob("*.pdf"))),
            "n_svg": len(list(dirs["figures_paper"].glob("*.svg"))),
        },
    )
    print(f"figures_ok n={len(figs)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()
    run(Path(args.root).resolve() if args.root else project_root(), args.mode)


if __name__ == "__main__":
    main()
