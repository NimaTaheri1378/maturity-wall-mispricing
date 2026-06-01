from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from mwm.io import read_yaml, write_csv, write_json, write_yaml
from mwm.paths import ensure_project_dirs, project_root
from mwm.wrds_utils import columns_for_schemas, connect, tables_for_schemas, visible_schemas


ROLE_KEYWORDS = {
    "debt_stack": {
        "schemas": ["ciq_capstrct"],
        "table": ["debt", "capital", "cap", "maturity", "instrument", "security", "structure"],
        "columns": ["maturity", "amount", "debt", "currency", "coupon", "fixed", "floating", "gvkey", "companyid"],
    },
    "dealscan": {
        "schemas": ["tr_dealscan"],
        "table": ["facility", "deal", "loan", "covenant", "package", "borrower"],
        "columns": ["facility", "deal", "maturity", "amount", "spread", "covenant", "borrower"],
    },
    "sdc_new_issues": {
        "schemas": ["tr_sdc_ni"],
        "table": ["issue", "debt", "bond", "new", "security", "issuer"],
        "columns": ["issue", "issuer", "maturity", "amount", "coupon", "cusip", "date"],
    },
    "crsp_monthly": {
        "schemas": ["crsp_a_stock", "crsp"],
        "table": ["msf", "monthly", "stock"],
        "columns": ["permno", "date", "ret", "prc", "shrout", "vol", "exchcd", "shrcd"],
    },
    "crsp_daily": {
        "schemas": ["crsp_a_stock", "crsp"],
        "table": ["dsf", "daily", "stock"],
        "columns": ["permno", "date", "ret", "prc", "shrout", "vol"],
    },
    "crsp_names": {
        "schemas": ["crsp_a_stock", "crsp"],
        "table": ["name", "stocknames", "security"],
        "columns": ["permno", "namedt", "nameendt", "exchcd", "shrcd", "ticker", "cusip"],
    },
    "comp_funda": {
        "schemas": ["comp_na_daily_all", "comp"],
        "table": ["funda", "fundq", "fundamentals"],
        "columns": ["gvkey", "datadate", "at", "dltt", "dlc", "che", "ebitda", "xint"],
    },
    "ccm_link": {
        "schemas": ["crsp_a_ccm", "crsp"],
        "table": ["ccm", "link", "lnk"],
        "columns": ["gvkey", "permno", "linkdt", "linkenddt", "linktype", "linkprim"],
    },
    "factors": {
        "schemas": ["ff_all", "ff"],
        "table": ["factor", "five", "momentum", "ff"],
        "columns": ["date", "mktrf", "smb", "hml", "rmw", "cma", "umd", "rf"],
    },
    "macro": {
        "schemas": ["frb_all", "frb"],
        "table": ["fred", "series", "rate", "yield", "macro", "observ"],
        "columns": ["date", "series", "value", "vintage", "realtime", "release"],
    },
    "ibes": {
        "schemas": ["tr_ibes", "ibes"],
        "table": ["detail", "summary", "statsum", "eps", "analyst", "forecast"],
        "columns": ["ticker", "cusip", "fpedats", "anndats", "numest", "meanest", "stdev"],
    },
}


def _score_table(role: str, schema: str, table: str, cols: list[str]) -> int:
    spec = ROLE_KEYWORDS[role]
    score = 0
    if schema in spec["schemas"]:
        score += 50
    low_table = table.lower()
    score += 8 * sum(k in low_table for k in spec["table"])
    low_cols = {c.lower() for c in cols}
    score += 5 * sum(k in low_cols for k in spec["columns"])
    score += 2 * sum(any(k in c for c in low_cols) for k in spec["columns"])
    return score


def build_schema_map(tables: pd.DataFrame, columns: pd.DataFrame) -> dict:
    grouped_cols: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in columns.itertuples(index=False):
        grouped_cols[(row.table_schema, row.table_name)].append(row.column_name)

    roles = {}
    for role in ROLE_KEYWORDS:
        ranked = []
        for row in tables.itertuples(index=False):
            cols = grouped_cols[(row.table_schema, row.table_name)]
            score = _score_table(role, row.table_schema, row.table_name, cols)
            if score > 0:
                ranked.append(
                    {
                        "schema": row.table_schema,
                        "table": row.table_name,
                        "score": int(score),
                        "columns": cols[:80],
                    }
                )
        ranked = sorted(ranked, key=lambda x: (-x["score"], x["schema"], x["table"]))
        roles[role] = {
            "selected": ranked[0] if ranked else None,
            "candidates": ranked[:20],
        }

    return {
        "created_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "status": "schema_audit_only_no_large_data_pull",
        "roles": roles,
    }


def run(root: Path) -> None:
    dirs = ensure_project_dirs(root)
    config = read_yaml(root / "configs" / "data.yml")
    candidate_schemas = sorted({s for values in config["candidate_schemas"].values() for s in values})
    conn = connect()
    try:
        schemas = visible_schemas(conn, candidate_schemas)
        visible = schemas["schema_name"].astype(str).tolist()
        tables = tables_for_schemas(conn, visible)
        columns = columns_for_schemas(conn, visible)
    finally:
        conn.close()

    schema_map = build_schema_map(tables, columns)
    schema_map["visible_candidate_schemas"] = visible
    schema_map["missing_candidate_schemas"] = sorted(set(candidate_schemas) - set(visible))
    write_yaml(root / "configs" / "schema_map.yml", schema_map)
    write_csv(dirs["tables"] / "schema_tables.csv", tables)
    write_csv(dirs["tables"] / "schema_columns.csv", columns)
    write_json(
        dirs["manifests"] / "schema_audit.json",
        {
            "created_at_utc": schema_map["created_at_utc"],
            "visible_candidate_schemas": visible,
            "table_count": int(len(tables)),
            "column_count": int(len(columns)),
            "roles_with_selection": [
                k for k, v in schema_map["roles"].items() if v.get("selected") is not None
            ],
        },
    )
    print("schema_audit_complete")
    print("visible_candidate_schemas", ",".join(visible))
    print("roles_with_selection", ",".join(k for k, v in schema_map["roles"].items() if v["selected"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    args = parser.parse_args()
    run(Path(args.root).resolve() if args.root else project_root())


if __name__ == "__main__":
    main()

