from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from mwm.io import write_json, write_parquet
from mwm.paths import ensure_project_dirs, project_root


def _read_dataset(root: Path, name: str) -> pd.DataFrame:
    paths = sorted((root / "data" / "raw" / name).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No raw shards found for {name}")
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def _to_month_end(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.to_period("M").dt.to_timestamp("M")


def _safe_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _clean_gvkey(s: pd.Series) -> pd.Series:
    out = pd.to_numeric(s, errors="coerce").astype("Int64").astype(str).str.replace("<NA>", "", regex=False)
    return out.str.zfill(6).replace("000000", np.nan)


def _zscore_by_month(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col not in df.columns:
            continue
        mu = df.groupby("date")[col].transform("mean")
        sd = df.groupby("date")[col].transform("std").replace(0, np.nan)
        df[f"z_{col}"] = (df[col] - mu) / sd
    return df


def build_crsp(root: Path) -> pd.DataFrame:
    crsp = _read_dataset(root, "crsp_monthly")
    crsp["date"] = _to_month_end(crsp["date"])
    crsp = _safe_numeric(crsp, ["permno", "permco", "ret", "retx", "prc", "mktcap", "vol", "siccd"])
    for col in ["usincflg", "issuertype", "securitytype", "securitysubtype", "sharetype", "conditionaltype", "tradingstatusflg"]:
        if col in crsp.columns:
            crsp[col] = crsp[col].astype(str).str.upper()
    keep = pd.Series(True, index=crsp.index)
    if "usincflg" in crsp:
        keep &= crsp["usincflg"].isin(["Y", "1", "TRUE", "T"])
    if "securitytype" in crsp:
        keep &= crsp["securitytype"].isin(["EQTY", "EQUITY", "COMMON", "COM"])
    if "securitysubtype" in crsp:
        keep &= crsp["securitysubtype"].isin(["COM", "COMMON", ""])
    if "sharetype" in crsp:
        keep &= crsp["sharetype"].isin(["NS", "SH", "COM", ""])
    if "conditionaltype" in crsp:
        keep &= crsp["conditionaltype"].isin(["RW", "REGULAR", ""])
    if "tradingstatusflg" in crsp:
        keep &= crsp["tradingstatusflg"].isin(["A", "ACTIVE", ""])
    crsp = crsp.loc[keep].copy()
    crsp["mktcap"] = crsp["mktcap"].abs()
    crsp["price"] = crsp["prc"].abs()
    crsp["dollar_vol"] = crsp["price"] * crsp["vol"].abs()
    crsp["month_ret"] = crsp["ret"]
    crsp["next_ret"] = crsp.sort_values(["permno", "date"]).groupby("permno")["month_ret"].shift(-1)
    crsp["ticker"] = crsp["ticker"].astype(str).str.upper().str.strip()
    return crsp


def map_crsp_to_gvkey(root: Path, crsp: pd.DataFrame) -> pd.DataFrame:
    link = _read_dataset(root, "ccm_link")
    link = _safe_numeric(link, ["lpermno"])
    link["linkdt"] = pd.to_datetime(link["linkdt"], errors="coerce")
    link["linkenddt"] = pd.to_datetime(link["linkenddt"], errors="coerce").fillna(pd.Timestamp("2100-01-01"))
    link = link[link["linktype"].isin(["LU", "LC", "LS"]) & link["linkprim"].isin(["P", "C"])]
    merged = crsp.merge(link, left_on="permno", right_on="lpermno", how="left")
    ok = (merged["linkdt"].isna()) | ((merged["date"] >= merged["linkdt"]) & (merged["date"] <= merged["linkenddt"]))
    merged = merged[ok].copy()
    merged = merged.sort_values(["permno", "date", "linkprim"]).drop_duplicates(["permno", "date"], keep="first")
    return merged


def build_comp(root: Path) -> pd.DataFrame:
    comp = _read_dataset(root, "comp_funda")
    comp["datadate"] = pd.to_datetime(comp["datadate"], errors="coerce")
    comp = _safe_numeric(
        comp,
        ["at", "lt", "dltt", "dlc", "che", "sale", "oibdp", "ebitda", "xint", "ib", "ceq", "capx", "ppent", "prcc_f", "csho"],
    )
    comp["gvkey"] = _clean_gvkey(comp["gvkey"])
    comp["total_debt_comp"] = comp[["dltt", "dlc"]].fillna(0).sum(axis=1)
    comp["cash_to_assets"] = comp["che"] / comp["at"].replace(0, np.nan)
    comp["book_leverage"] = comp["total_debt_comp"] / comp["at"].replace(0, np.nan)
    comp["interest_coverage"] = comp["ebitda"] / comp["xint"].replace(0, np.nan)
    comp["profitability"] = comp["oibdp"] / comp["at"].replace(0, np.nan)
    comp["investment"] = comp.groupby("gvkey")["at"].pct_change(fill_method=None)
    comp["available_date"] = (comp["datadate"] + pd.DateOffset(months=6)).dt.to_period("M").dt.to_timestamp("M")
    keep_cols = [
        "gvkey", "datadate", "available_date", "at", "total_debt_comp", "cash_to_assets",
        "book_leverage", "interest_coverage", "profitability", "investment", "ceq", "sic", "naics", "tic",
    ]
    comp = comp[keep_cols].dropna(subset=["gvkey", "available_date"]).sort_values(["gvkey", "available_date"])
    return comp


def _make_maturity_date(df: pd.DataFrame, prefix: str) -> pd.Series:
    direct = pd.to_datetime(df.get(prefix), errors="coerce") if prefix in df.columns else pd.Series(pd.NaT, index=df.index)
    def col(name: str) -> pd.Series:
        if name in df.columns:
            return df[name]
        return pd.Series(np.nan, index=df.index)

    y = pd.to_numeric(col("maturityyear").fillna(col("maturityyearlow")), errors="coerce")
    m = pd.to_numeric(col("maturitymonth").fillna(col("maturitymonthlow")), errors="coerce").fillna(12)
    d = pd.to_numeric(col("maturityday").fillna(col("maturitydaylow")), errors="coerce").fillna(28)
    valid_year = y.notna()
    built = pd.to_datetime(
        {
            "year": y.fillna(1900).clip(1900, 2200).astype(int),
            "month": m.clip(1, 12).astype(int),
            "day": d.clip(1, 28).astype(int),
        },
        errors="coerce",
    )
    built = built.mask(~valid_year)
    return direct.fillna(built)


def build_debt(root: Path) -> pd.DataFrame:
    debt = _read_dataset(root, "ciq_debt")
    debt["gvkey"] = _clean_gvkey(debt["gvkey"])
    debt["periodenddate"] = pd.to_datetime(debt["periodenddate"], errors="coerce")
    debt["filingdate"] = pd.to_datetime(debt["filingdate"], errors="coerce")
    debt["maturity_date"] = _make_maturity_date(debt.rename(columns={
        "maturityyearlow": "maturityyear",
        "maturitymonthlow": "maturitymonth",
        "maturitydaylow": "maturityday",
    }), "maturitylow")
    debt.loc[(debt["maturity_date"] < pd.Timestamp("1900-01-01")) | (debt["maturity_date"] > pd.Timestamp("2200-12-31")), "maturity_date"] = pd.NaT
    debt = _safe_numeric(debt, ["dataitemvalue", "interestratetypeid", "securedtypeid", "benchmarkspreadlowvalue"])
    debt["amount"] = debt["dataitemvalue"].abs()
    debt = debt[(debt["amount"] > 0) & debt["periodenddate"].notna()].copy()
    months_to_maturity = (
        (debt["maturity_date"].dt.year - debt["periodenddate"].dt.year) * 12
        + (debt["maturity_date"].dt.month - debt["periodenddate"].dt.month)
        + (debt["maturity_date"].dt.day - debt["periodenddate"].dt.day) / 30.4375
    )
    debt["maturity_months"] = months_to_maturity
    for upper in [6, 12, 24, 36, 60, 84, 120]:
        debt[f"debt_due_{upper}m"] = np.where((months_to_maturity > 0) & (months_to_maturity <= upper), debt["amount"], 0.0)
    debt["floating_amount"] = np.where(debt["interestratetypeid"].notna() | debt["benchmarkspreadlowvalue"].notna(), debt["amount"], 0.0)
    debt["secured_amount"] = np.where(debt["securedtypeid"].notna(), debt["amount"], 0.0)
    grp_cols = ["gvkey", "periodenddate", "filingdate"]
    agg = debt.groupby(grp_cols, dropna=False).agg(
        total_debt_ciq=("amount", "sum"),
        component_count=("componentid", "nunique"),
        debt_due_6m=("debt_due_6m", "sum"),
        debt_due_12m=("debt_due_12m", "sum"),
        debt_due_24m=("debt_due_24m", "sum"),
        debt_due_36m=("debt_due_36m", "sum"),
        debt_due_60m=("debt_due_60m", "sum"),
        debt_due_84m=("debt_due_84m", "sum"),
        debt_due_120m=("debt_due_120m", "sum"),
        floating_amount=("floating_amount", "sum"),
        secured_amount=("secured_amount", "sum"),
    ).reset_index()
    comp_sum = debt.groupby(grp_cols + ["componentid"], dropna=False)["amount"].sum().reset_index()
    comp_sum["share_sq"] = comp_sum.groupby(grp_cols)["amount"].transform(lambda x: (x / x.sum()).pow(2))
    hhi = comp_sum.groupby(grp_cols, dropna=False)["share_sq"].sum().reset_index(name="maturity_hhi")
    agg = agg.merge(hhi, on=grp_cols, how="left")
    agg["maturity_wall_24m"] = agg["debt_due_24m"] / agg["total_debt_ciq"].replace(0, np.nan)
    agg["floating_rate_share"] = agg["floating_amount"] / agg["total_debt_ciq"].replace(0, np.nan)
    agg["secured_share"] = agg["secured_amount"] / agg["total_debt_ciq"].replace(0, np.nan)
    agg["available_date"] = agg["filingdate"].fillna(agg["periodenddate"] + pd.DateOffset(months=3))
    agg["available_date"] = (agg["available_date"] + pd.DateOffset(months=1)).dt.to_period("M").dt.to_timestamp("M")
    return agg.sort_values(["gvkey", "available_date"])


def build_ticker_features(root: Path) -> pd.DataFrame:
    pieces = []
    try:
        ds = _read_dataset(root, "dealscan")
        ds["date"] = _to_month_end(ds["tranche_active_date"])
        ds["maturity"] = pd.to_datetime(ds["tranche_maturity_date"], errors="coerce")
        ds = _safe_numeric(ds, ["tranche_amount_converted", "margin_bps", "all_in_spread_drawn_bps", "max_leverage_ratio", "min_interest_coverage_ratio"])
        ds["ticker"] = ds["ticker"].astype(str).str.upper().str.strip()
        ds["loan_due_24m"] = np.where(((ds["maturity"] - pd.to_datetime(ds["tranche_active_date"])).dt.days / 30.4375) <= 24, ds["tranche_amount_converted"].abs(), 0.0)
        ds["revolver_flag"] = ds["tranche_type"].astype(str).str.contains("REVOL|REVOLVER|CREDIT", case=False, na=False).astype(float)
        ds["covenant_flag"] = ds[["covenants", "all_covenants_financial"]].astype(str).apply(lambda x: x.str.len() > 3).any(axis=1).astype(float)
        pieces.append(
            ds.groupby(["ticker", "date"]).agg(
                loan_amount=("tranche_amount_converted", "sum"),
                loan_due_24m=("loan_due_24m", "sum"),
                revolver_share=("revolver_flag", "mean"),
                covenant_proxy=("covenant_flag", "mean"),
                loan_spread=("all_in_spread_drawn_bps", "mean"),
            ).reset_index()
        )
    except FileNotFoundError:
        pass
    try:
        sdc = _read_dataset(root, "sdc_new_issues")
        sdc["date"] = _to_month_end(sdc["master_deal_date"])
        sdc = _safe_numeric(sdc, ["totdolamt", "principalamount", "coupon", "yield"])
        sdc["ticker"] = sdc["ticker"].fillna(sdc.get("ds_ticker")).astype(str).str.upper().str.strip()
        sdc["issue_amount"] = sdc["totdolamt"].fillna(sdc["principalamount"]).abs()
        pieces.append(
            sdc.groupby(["ticker", "date"]).agg(
                debt_issuance_amount=("issue_amount", "sum"),
                debt_issuance_count=("master_deal_no", "nunique"),
                avg_issue_coupon=("coupon", "mean"),
                avg_issue_yield=("yield", "mean"),
            ).reset_index()
        )
    except FileNotFoundError:
        pass
    if not pieces:
        return pd.DataFrame(columns=["ticker", "date"])
    out = pieces[0]
    for p in pieces[1:]:
        out = out.merge(p, on=["ticker", "date"], how="outer")
    return out


def build_macro(root: Path) -> pd.DataFrame:
    macro = _read_dataset(root, "macro_daily")
    macro["date"] = _to_month_end(macro["date"])
    macro = _safe_numeric(macro, [c for c in macro.columns if c != "date"])
    macro = macro.sort_values("date").groupby("date").last().reset_index()
    macro["credit_spread"] = macro.get("bamlh0a0hym2")
    macro["term_spread"] = macro.get("t10y2y")
    return macro


def build_factors(root: Path) -> pd.DataFrame:
    factors = _read_dataset(root, "factors_daily")
    factors["date"] = _to_month_end(factors["date"])
    factors = _safe_numeric(factors, [c for c in factors.columns if c != "date"])
    factors[[c for c in factors.columns if c != "date"]] = factors[[c for c in factors.columns if c != "date"]] / 100.0
    monthly = factors.groupby("date").sum(numeric_only=True).reset_index()
    return monthly


def build_ibes(root: Path) -> pd.DataFrame:
    ibes = _read_dataset(root, "ibes_summary")
    ibes["date"] = _to_month_end(ibes["statpers"])
    ibes = _safe_numeric(ibes, ["numest", "stdev", "meanest"])
    ibes["ticker"] = ibes["ticker"].astype(str).str.upper().str.strip()
    return ibes.groupby(["ticker", "date"]).agg(
        analyst_coverage=("numest", "max"),
        forecast_dispersion=("stdev", "mean"),
    ).reset_index()


def run(root: Path, mode: str) -> None:
    dirs = ensure_project_dirs(root)
    crsp = map_crsp_to_gvkey(root, build_crsp(root))
    comp = build_comp(root)
    debt = build_debt(root)
    macro = build_macro(root)
    factors = build_factors(root)
    ibes = build_ibes(root)
    ticker_features = build_ticker_features(root)

    panel = crsp.copy()
    panel["gvkey"] = _clean_gvkey(panel["gvkey"])
    panel = panel.dropna(subset=["gvkey"]).copy()
    panel = pd.merge_asof(
        panel.sort_values(["date", "gvkey"]),
        comp.sort_values(["available_date", "gvkey"]),
        by="gvkey",
        left_on="date",
        right_on="available_date",
        direction="backward",
        allow_exact_matches=True,
    )
    panel = pd.merge_asof(
        panel.sort_values(["date", "gvkey"]),
        debt.sort_values(["available_date", "gvkey"]),
        by="gvkey",
        left_on="date",
        right_on="available_date",
        direction="backward",
        allow_exact_matches=True,
    )
    panel = panel.merge(ticker_features, on=["ticker", "date"], how="left")
    panel = panel.merge(ibes, on=["ticker", "date"], how="left")
    panel = panel.merge(macro, on="date", how="left")
    panel = panel.merge(factors[["date", "rf", "mktrf", "smb", "hml", "rmw", "cma", "umd"]], on="date", how="left")

    for c in ["total_debt_ciq", "debt_due_24m", "loan_amount", "loan_due_24m", "debt_issuance_amount"]:
        if c in panel:
            panel[c] = panel[c].fillna(0.0)
    panel["total_debt"] = panel["total_debt_ciq"].where(panel["total_debt_ciq"] > 0, panel.get("total_debt_comp"))
    panel["maturity_wall_24m"] = panel["maturity_wall_24m"].fillna(panel["debt_due_24m"] / panel["total_debt"].replace(0, np.nan))
    panel["issuance_access"] = np.log1p(panel.get("debt_issuance_amount", 0).fillna(0))
    panel["next_excess_ret"] = panel["next_ret"] - panel["rf"]
    panel["size"] = np.log(panel["mktcap"].replace(0, np.nan))
    panel["book_to_market_proxy"] = panel.get("ceq", np.nan) / panel["mktcap"].replace(0, np.nan)
    panel["momentum_12_2"] = (
        panel.sort_values(["permno", "date"]).groupby("permno")["month_ret"]
        .transform(lambda x: (1 + x.shift(2)).rolling(11).apply(np.prod, raw=True) - 1)
    )
    panel["illiquidity_proxy"] = panel["month_ret"].abs() / panel["dollar_vol"].replace(0, np.nan)
    score_cols = [
        "maturity_wall_24m", "maturity_hhi", "floating_rate_share", "secured_share",
        "book_leverage", "cash_to_assets", "interest_coverage", "analyst_coverage",
        "credit_spread", "term_spread",
    ]
    panel = _zscore_by_month(panel, score_cols)
    panel["refi_pressure"] = (
        panel.get("z_maturity_wall_24m", 0).fillna(0)
        + panel.get("z_maturity_hhi", 0).fillna(0)
        + panel.get("z_floating_rate_share", 0).fillna(0)
        + panel.get("z_secured_share", 0).fillna(0)
        + panel.get("z_book_leverage", 0).fillna(0)
        - panel.get("z_cash_to_assets", 0).fillna(0)
        - panel.get("z_interest_coverage", 0).fillna(0)
        - 0.25 * panel.get("z_analyst_coverage", 0).fillna(0)
    )
    panel = panel[(panel["date"] >= pd.Timestamp("2006-01-31")) & (panel["date"] <= pd.Timestamp("2025-12-31"))]
    panel = panel.dropna(subset=["permno", "date", "next_excess_ret"])
    out = dirs["processed"] / "firm_month_features.parquet"
    write_parquet(out, panel)
    write_json(
        dirs["manifests"] / f"features_{mode}.json",
        {
            "created_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "mode": mode,
            "rows": int(len(panel)),
            "n_permno": int(panel["permno"].nunique()),
            "date_min": str(panel["date"].min().date()) if len(panel) else None,
            "date_max": str(panel["date"].max().date()) if len(panel) else None,
            "output": str(out),
        },
    )
    print(f"features_ok rows={len(panel)} n_permno={panel['permno'].nunique()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()
    run(Path(args.root).resolve() if args.root else project_root(), mode=args.mode)


if __name__ == "__main__":
    main()
