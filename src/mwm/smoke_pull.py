from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from mwm.io import read_yaml, write_json, write_parquet
from mwm.paths import ensure_project_dirs, project_root
from mwm.wrds_utils import TableRef, connect, limited_sample, raw_sql


def _selected_tables(schema_map: dict) -> dict[str, TableRef]:
    selected = {}
    for role, payload in schema_map.get("roles", {}).items():
        item = payload.get("selected")
        if item:
            selected[role] = TableRef(schema=item["schema"], table=item["table"])
    return selected


def run(root: Path, limit: int = 1000) -> None:
    dirs = ensure_project_dirs(root)
    schema_map_path = root / "configs" / "schema_map.yml"
    if not schema_map_path.exists():
        raise FileNotFoundError(f"Missing schema map: {schema_map_path}")
    schema_map = read_yaml(schema_map_path)
    selected = _selected_tables(schema_map)
    conn = connect()
    manifest = {
        "created_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "limit_per_role": int(limit),
        "status": "started",
        "roles": {},
    }
    try:
        smoke = raw_sql(conn, "select current_date as wrds_current_date")
        manifest["wrds_current_date"] = str(smoke.iloc[0, 0])
        for role, table in selected.items():
            try:
                df = limited_sample(conn, table, limit=limit)
                out = dirs["raw"] / "smoke" / f"{role}.parquet"
                write_parquet(out, df)
                manifest["roles"][role] = {
                    "table": table.sql_name,
                    "rows": int(len(df)),
                    "columns": list(map(str, df.columns)),
                    "path": str(out),
                }
                print(f"smoke_ok {role} {table.sql_name} rows={len(df)}")
            except Exception as exc:  # noqa: BLE001
                manifest["roles"][role] = {
                    "table": table.sql_name,
                    "error": type(exc).__name__,
                    "message": str(exc)[:500],
                }
                print(f"smoke_fail {role} {table.sql_name} {type(exc).__name__}")
    finally:
        conn.close()
    manifest["status"] = "complete"
    write_json(dirs["manifests"] / "smoke_pull.json", manifest)

    summary = pd.DataFrame(
        [
            {
                "role": role,
                "table": info.get("table"),
                "rows": info.get("rows"),
                "n_columns": len(info.get("columns", [])),
                "error": info.get("error"),
            }
            for role, info in manifest["roles"].items()
        ]
    )
    summary.to_csv(dirs["tables"] / "smoke_pull_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()
    run(Path(args.root).resolve() if args.root else project_root(), limit=args.limit)


if __name__ == "__main__":
    main()

