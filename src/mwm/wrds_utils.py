from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Iterable

import pandas as pd


AUTH_PATTERNS = re.compile(r"(duo|push|2fa|authentication|password|permission denied)", re.I)


@dataclass(frozen=True)
class TableRef:
    schema: str
    table: str

    @property
    def sql_name(self) -> str:
        return f"{self.schema}.{self.table}"


def connect():
    import wrds

    return wrds.Connection()


def raw_sql(conn, query: str, params: dict | None = None) -> pd.DataFrame:
    try:
        t0 = time.time()
        df = conn.raw_sql(query, params=params)
        df.attrs["elapsed_seconds"] = time.time() - t0
        return df
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        if AUTH_PATTERNS.search(msg):
            raise RuntimeError("WRDS_AUTH_OR_PERMISSION_FAILURE_STOPPING") from exc
        raise


def quote_literal_list(values: Iterable[str]) -> str:
    escaped = [v.replace("'", "''") for v in values]
    return ", ".join(f"'{v}'" for v in escaped)


def visible_schemas(conn, candidates: list[str]) -> pd.DataFrame:
    sql = f"""
        select schema_name
        from information_schema.schemata
        where schema_name in ({quote_literal_list(candidates)})
        order by schema_name
    """
    return raw_sql(conn, sql)


def tables_for_schemas(conn, schemas: list[str]) -> pd.DataFrame:
    sql = f"""
        select table_schema, table_name, table_type
        from information_schema.tables
        where table_schema in ({quote_literal_list(schemas)})
        order by table_schema, table_name
    """
    return raw_sql(conn, sql)


def columns_for_schemas(conn, schemas: list[str]) -> pd.DataFrame:
    sql = f"""
        select table_schema, table_name, column_name, data_type, ordinal_position
        from information_schema.columns
        where table_schema in ({quote_literal_list(schemas)})
        order by table_schema, table_name, ordinal_position
    """
    return raw_sql(conn, sql)


def limited_sample(conn, table: TableRef, limit: int = 1000) -> pd.DataFrame:
    sql = f"select * from {table.sql_name} limit {int(limit)}"
    return raw_sql(conn, sql)

