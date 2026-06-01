from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from mwm.io import read_yaml, write_json, write_parquet
from mwm.paths import ensure_project_dirs, project_root
from mwm.wrds_utils import connect, raw_sql


START_YEAR = 2005
END_YEAR = 2025
SMOKE_YEARS = [2015, 2016, 2019, 2020, 2021, 2022]


@dataclass(frozen=True)
class QuerySpec:
    name: str
    sql_template: str
    yearly: bool = True


SPECS = [
    QuerySpec(
        "ciq_debt",
        """
        select companyid, gvkey, companyname, periodenddate, filingdate, componentid,
               capitalstructuredescription, securedtypeid, convertibletypeid,
               nonrecoursetypeid, issuedcurrencyid, maturitylow, maturityyearlow,
               maturitymonthlow, maturitydaylow, maturityhigh, maturityyearhigh,
               maturitymonthhigh, maturitydayhigh, dataitemvalue, unittypeid,
               interestratetypeid, interestratelowvalue, interestratehighvalue,
               interestratebenchmarktypeid, benchmarkspreadlowvalue, benchmarkspreadhighvalue,
               latestforfinancialperiodflag, latestfilingforinstanceflag, amendmentflag,
               formtype, restatementtypeid, instancetypeid, instancetypename
        from ciq_capstrct.wrds_debt
        where periodenddate >= '{year}-01-01'
          and periodenddate < '{next_year}-01-01'
          and gvkey is not null
          and latestforfinancialperiodflag = 1
          and latestfilingforinstanceflag = 1
        """,
    ),
    QuerySpec(
        "ciq_summary",
        """
        select companyid, gvkey, companyname, periodenddate, filingdate,
               financialinstanceid, latestforfinancialperiodflag, latestfilingforinstanceflag,
               totoutstbalcommercialpaper, outstandingbalrrevolvingcredit,
               outstandingbaltermloans, totsrdbt, totsubdbt, srbondsandnotes,
               subordinatedbondsandnotes, convertibledbttot, secureddbt, unsecureddbt,
               nonrecoursedbt, totbankdbt, longtermdbt, totrevolvingcreditpct,
               tottermloans, totsecureddbtpct, totunsecureddbtpct,
               principalamtdbtoutstanding, totundrawncredit
        from ciq_capstrct.wrds_summary
        where periodenddate >= '{year}-01-01'
          and periodenddate < '{next_year}-01-01'
          and gvkey is not null
          and latestforfinancialperiodflag = 1
          and latestfilingforinstanceflag = 1
        """,
    ),
    QuerySpec(
        "dealscan",
        """
        select borrower_name, borrower_id, ticker, sic_code, borrower_type, lpc_deal_id,
               deal_amount, deal_amount_converted, deal_active_date, deal_currency,
               deal_purpose, deal_refinancing, lpc_tranche_id, tranche_type,
               tranche_active_date, tranche_maturity_date, tranche_amount,
               tranche_amount_converted, tranche_currency, tranche_cusip, seniority_type,
               secured, repayment_type, primary_purpose, secondary_purpose,
               tranche_refinancing, base_reference_rate, margin_bps, base_rate_margin_bps,
               all_in_spread_drawn_bps, all_in_spread_undrawn_bps, commitment_fee_bps,
               covenants, max_leverage_ratio, max_debt_to_cash_flow,
               max_sr_debt_to_cash_flow, min_fixed_charge_coverage_ratio,
               min_debt_service_coverage_ratio, min_interest_coverage_ratio,
               min_cash_interest_coverage_ratio, all_covenants_financial
        from tr_dealscan.dealscan
        where tranche_active_date >= '{year}-01-01'
          and tranche_active_date < '{next_year}-01-01'
        """,
    ),
    QuerySpec(
        "sdc_new_issues",
        """
        select master_deal_no, master_deal_date, principalamount, coupon, cusip, cusip9,
               currency, finalmaturity, finalmaturity_yyyy, maturity, maturity_yyyy,
               ds_ticker, ticker, security, description, sicp, sicdesc, nation,
               moody, sp, proceedsoversold, total, totdolamt, totgrossmil, yield,
               year, main_tranche, tranche_id, package_id, assettype_print
        from tr_sdc_ni.wrds_ni_details
        where master_deal_date >= '{year}-01-01'
          and master_deal_date < '{next_year}-01-01'
        """,
    ),
    QuerySpec(
        "crsp_monthly",
        """
        select permno, permco, yyyymm, mthcaldt as date, mthret as ret,
               mthretx as retx, mthprc as prc, mthcap as mktcap, mthvol as vol,
               mthprevprc as prev_prc, mthprevcap as prev_mktcap, cusip, ticker,
               issuernm, usincflg, issuertype, securitytype, securitysubtype,
               sharetype, primaryexch, conditionaltype, tradingstatusflg, siccd
        from crsp_a_stock.msf_v2
        where mthcaldt >= '{year}-01-01'
          and mthcaldt < '{next_year}-01-01'
        """,
    ),
    QuerySpec(
        "ibes_summary",
        """
        select ticker, cusip, oftic, cname, statpers, measure, fiscalp, fpi,
               numest, numup, numdown, medest, meanest, stdev, highest, lowest,
               fpedats, actual, anndats_act
        from ibes.nstatsum_epsint
        where statpers >= '{year}-01-01'
          and statpers < '{next_year}-01-01'
          and measure = 'EPS'
        """,
    ),
    QuerySpec(
        "comp_funda",
        """
        select gvkey, datadate, fyear, fyr, indfmt, consol, popsrc, datafmt, tic,
               cusip, conm, curcd, sich as sic, naicsh as naics, at, act, lct, lt, dltt, dlc, che,
               sale, revt, cogs, oibdp, ebitda, xint, ib, ni, ceq, seq, pstk,
               txdb, capx, ppent, prcc_f, csho
        from comp.funda
        where datadate >= '{year}-01-01'
          and datadate < '{next_year}-01-01'
          and indfmt = 'INDL'
          and datafmt = 'STD'
          and popsrc = 'D'
          and consol = 'C'
        """,
    ),
    QuerySpec(
        "ccm_link",
        """
        select gvkey, linkprim, liid, linktype, lpermno, lpermco, usedflag,
               linkdt, linkenddt
        from crsp.ccmxpf_linktable
        """,
        yearly=False,
    ),
    QuerySpec(
        "factors_daily",
        """
        select date, mktrf, smb, hml, rmw, cma, rf, umd
        from ff.fivefactors_daily
        where date >= '2005-01-01' and date <= '2026-03-31'
        """,
        yearly=False,
    ),
    QuerySpec(
        "macro_daily",
        """
        select date, dgs2, dgs5, dgs10, dgs30, t10y2y, t10y3m,
               bamlh0a0hym2, bamlc0a0cmey, dff, effr, sofr, tedrate
        from frb.rates_daily
        where date >= '2005-01-01' and date <= '2025-12-31'
        """,
        yearly=False,
    ),
]


def _years(mode: str) -> list[int]:
    return SMOKE_YEARS if mode == "smoke" else list(range(START_YEAR, END_YEAR + 1))


def _query_for(spec: QuerySpec, year: int | None = None) -> str:
    if spec.yearly:
        assert year is not None
        return spec.sql_template.format(year=year, next_year=year + 1)
    return spec.sql_template


def run(root: Path, mode: str, force: bool = False) -> None:
    dirs = ensure_project_dirs(root)
    read_yaml(root / "configs" / "data.yml")
    conn = connect()
    manifest = {
        "created_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "mode": mode,
        "status": "started",
        "datasets": {},
    }
    try:
        for spec in SPECS:
            dataset_manifest = []
            years = _years(mode) if spec.yearly else [None]
            for year in years:
                shard_name = f"year={year}.parquet" if year is not None else "full.parquet"
                out = dirs["raw"] / spec.name / shard_name
                if out.exists() and not force:
                    dataset_manifest.append({"path": str(out), "skipped_existing": True})
                    print(f"extract_skip {spec.name} {shard_name}")
                    continue
                sql = _query_for(spec, year)
                print(f"extract_start {spec.name} {shard_name}")
                df = raw_sql(conn, sql)
                write_parquet(out, df)
                dataset_manifest.append(
                    {
                        "path": str(out),
                        "rows": int(len(df)),
                        "columns": list(map(str, df.columns)),
                        "elapsed_seconds": round(float(df.attrs.get("elapsed_seconds", 0.0)), 3),
                    }
                )
                print(f"extract_ok {spec.name} {shard_name} rows={len(df)}")
            manifest["datasets"][spec.name] = dataset_manifest
    finally:
        conn.close()
    manifest["status"] = "complete"
    write_json(dirs["manifests"] / f"extract_{mode}.json", manifest)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run(Path(args.root).resolve() if args.root else project_root(), mode=args.mode, force=args.force)


if __name__ == "__main__":
    main()
