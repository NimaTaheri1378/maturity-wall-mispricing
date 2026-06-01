from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from mwm.io import write_json
from mwm.paths import ensure_project_dirs, project_root


SIGNAL_DIRECTIONS = {
    # High refinancing pressure is expected to underperform; the implementable
    # equity strategy is therefore long low-pressure firms and short high-pressure firms.
    "refi_pressure": -1.0,
    "pred_lightgbm": 1.0,
    "pred_sequence": 1.0,
}


def _safe_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _max_drawdown(r: pd.Series) -> float:
    curve = (1 + r.fillna(0)).cumprod()
    return float((curve / curve.cummax() - 1).min())


def _metrics(r: pd.Series) -> dict[str, float | int]:
    r = _safe_numeric(r).dropna()
    if r.empty:
        return {
            "ann_return": np.nan,
            "ann_vol": np.nan,
            "sharpe": np.nan,
            "sortino": np.nan,
            "max_drawdown": np.nan,
            "hit_rate": np.nan,
            "skew": np.nan,
            "p05_monthly": np.nan,
            "p01_monthly": np.nan,
            "n_months": 0,
        }
    ann_return = r.mean() * 12
    ann_vol = r.std(ddof=1) * np.sqrt(12)
    downside = r[r < 0].std(ddof=1) * np.sqrt(12)
    return {
        "ann_return": float(ann_return),
        "ann_vol": float(ann_vol),
        "sharpe": float(ann_return / ann_vol) if ann_vol else np.nan,
        "sortino": float(ann_return / downside) if downside else np.nan,
        "max_drawdown": _max_drawdown(r),
        "hit_rate": float((r > 0).mean()),
        "skew": float(r.skew()),
        "p05_monthly": float(r.quantile(0.05)),
        "p01_monthly": float(r.quantile(0.01)),
        "n_months": int(len(r)),
    }


def _build_weights(df: pd.DataFrame, signal: str, direction: float) -> pd.DataFrame:
    use = df.dropna(subset=[signal, "next_excess_ret"]).copy()
    use[signal] = _safe_numeric(use[signal])
    use["rank"] = use.groupby("date")[signal].rank(pct=True)
    high_side = direction
    low_side = -direction
    use["side"] = np.where(use["rank"] >= 0.9, high_side, np.where(use["rank"] <= 0.1, low_side, 0.0))
    port = use[use["side"] != 0].copy()
    port["raw_weight"] = port.groupby(["date", "side"])["side"].transform(lambda x: x / x.abs().sum())
    port["weight"] = port["raw_weight"].clip(-0.02, 0.02)
    return port


def _portfolio_from_weights(port: pd.DataFrame, signal: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    gross = port.groupby("date").apply(lambda g: np.sum(g["weight"] * g["next_excess_ret"]), include_groups=False).reset_index(name=f"{signal}_gross")
    w = port[["date", "permno", "weight"]].sort_values(["permno", "date"])
    w["prev_weight"] = w.groupby("permno")["weight"].shift().fillna(0)
    turnover_col = f"turnover_{signal}"
    turnover = w.assign(turnover=(w["weight"] - w["prev_weight"]).abs()).groupby("date")["turnover"].sum().reset_index(name=turnover_col)
    gross = gross.merge(turnover, on="date", how="left")
    gross[f"{signal}_net"] = gross[f"{signal}_gross"] - gross[turnover_col].fillna(0) * 0.001

    report = []
    if "dollar_vol" in port:
        cap = port.copy()
        cap["dollar_vol"] = _safe_numeric(cap["dollar_vol"])
        cap["capacity_5pct_adv"] = 0.05 * cap["dollar_vol"] / cap["weight"].abs().replace(0, np.nan)
        monthly = cap.groupby("date").agg(
            capacity_5pct_adv_median=("capacity_5pct_adv", "median"),
            capacity_5pct_adv_p25=("capacity_5pct_adv", lambda x: x.quantile(0.25)),
            n_names=("permno", "nunique"),
            gross_leverage=("weight", lambda x: x.abs().sum()),
        ).reset_index()
        report.append({
            "portfolio": signal,
            "avg_turnover": float(gross[turnover_col].mean()),
            "avg_n_names": float(monthly["n_names"].mean()),
            "avg_gross_leverage": float(monthly["gross_leverage"].mean()),
            "median_capacity_5pct_adv_millions": float(monthly["capacity_5pct_adv_median"].median() / 1_000_000),
            "p25_capacity_5pct_adv_millions": float(monthly["capacity_5pct_adv_p25"].median() / 1_000_000),
        })
    return gross, pd.DataFrame(report)


def _sector_neutral_weights(df: pd.DataFrame, signal: str, direction: float) -> pd.DataFrame:
    use = df.dropna(subset=[signal, "next_excess_ret"]).copy()
    sector = pd.to_numeric(use.get("sic", use.get("siccd")), errors="coerce")
    use["sector"] = (sector // 100).astype("Int64").astype(str)
    use = use[use["sector"].notna()].copy()
    use["rank"] = use.groupby(["date", "sector"])[signal].rank(pct=True)
    high_side = direction
    low_side = -direction
    use["side"] = np.where(use["rank"] >= 0.8, high_side, np.where(use["rank"] <= 0.2, low_side, 0.0))
    port = use[use["side"] != 0].copy()
    if port.empty:
        return port
    port["sector_weight"] = 1 / port.groupby("date")["sector"].transform("nunique").clip(lower=1)
    port["raw_weight"] = port.groupby(["date", "sector", "side"])["side"].transform(
        lambda x: x / x.abs().sum()
    ) * port["sector_weight"]
    port["weight"] = port["raw_weight"].clip(-0.02, 0.02)
    return port


def run(root: Path, mode: str) -> None:
    dirs = ensure_project_dirs(root)
    features = pd.read_parquet(root / "data" / "processed" / "firm_month_features.parquet")
    features["date"] = pd.to_datetime(features["date"])
    signals = ["refi_pressure"]
    pred_path = root / "data" / "processed" / "model_predictions.parquet"
    if pred_path.exists():
        preds = pd.read_parquet(pred_path)
        preds["date"] = pd.to_datetime(preds["date"])
        features = features.merge(
            preds[["permno", "date", "pred_lightgbm", "pred_sequence"]],
            on=["permno", "date"],
            how="left",
        )
        signals += ["pred_lightgbm", "pred_sequence"]
    out = None
    capacity_reports = []
    for signal in signals:
        if signal not in features:
            continue
        direction = SIGNAL_DIRECTIONS.get(signal, 1.0)
        port = _build_weights(features, signal, direction=direction)
        part, cap = _portfolio_from_weights(port, signal)
        if not cap.empty:
            cap["direction"] = "high_good" if direction > 0 else "high_bad_short_wall"
            capacity_reports.append(cap)
        out = part if out is None else out.merge(part, on="date", how="outer")
        if signal == "refi_pressure":
            sn = _sector_neutral_weights(features, signal, direction=direction)
            if not sn.empty:
                sn_part, sn_cap = _portfolio_from_weights(sn, "refi_pressure_sector_neutral")
                if not sn_cap.empty:
                    sn_cap["direction"] = "sector_neutral_high_bad_short_wall"
                    capacity_reports.append(sn_cap)
                out = out.merge(sn_part, on="date", how="outer")
    if out is None:
        out = pd.DataFrame()
    out.to_csv(dirs["tables"] / "cost_aware_backtests.csv", index=False)
    metrics = []
    for col in [c for c in out.columns if c.endswith("_net") or c.endswith("_gross")]:
        row = {"portfolio": col}
        row.update(_metrics(out[col]))
        metrics.append(row)
    pd.DataFrame(metrics).to_csv(dirs["tables"] / "backtest_metrics.csv", index=False)
    if capacity_reports:
        pd.concat(capacity_reports, ignore_index=True).to_csv(dirs["tables"] / "capacity_turnover_report.csv", index=False)
    write_json(
        dirs["manifests"] / f"backtest_{mode}.json",
        {
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "mode": mode,
            "signals": signals,
            "months": int(len(out)),
            "directed_refi_pressure_portfolio": "long low refi-pressure / short high refi-pressure",
        },
    )
    print(f"backtest_ok months={len(out)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()
    run(Path(args.root).resolve() if args.root else project_root(), args.mode)


if __name__ == "__main__":
    main()
