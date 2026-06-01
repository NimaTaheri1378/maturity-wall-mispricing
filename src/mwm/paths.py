from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    env = os.getenv("MWM_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path.cwd().resolve()


def ensure_project_dirs(root: Path | None = None) -> dict[str, Path]:
    root = root or project_root()
    dirs = {
        "configs": root / "configs",
        "sql": root / "sql",
        "logs": root / "logs",
        "raw": root / "data" / "raw",
        "interim": root / "data" / "interim",
        "processed": root / "data" / "processed",
        "manifests": root / "data" / "manifests",
        "synthetic": root / "data" / "synthetic",
        "figures": root / "figures",
        "figures_paper": root / "figures" / "paper",
        "figures_diagnostics": root / "figures" / "diagnostics",
        "tables": root / "tables",
        "reports": root / "reports",
        "visual_checks": root / "reports" / "visual_checks",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs

