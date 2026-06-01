from __future__ import annotations

from pathlib import Path

from mwm.full_extract import SPECS
from mwm.paths import project_root


def main() -> None:
    root = project_root()
    sql_dir = root / "sql"
    sql_dir.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        path = sql_dir / f"extract_{spec.name}.sql"
        path.write_text(spec.sql_template.strip() + "\n", encoding="utf-8")
    print(f"wrote_sql_templates n={len(SPECS)}")


if __name__ == "__main__":
    main()
