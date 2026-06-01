from __future__ import annotations

import argparse
import re
from datetime import UTC, datetime
from pathlib import Path

from mwm.io import write_json
from mwm.paths import ensure_project_dirs, project_root


SECRET_PATTERNS = {
    "long_hex_token": re.compile(r"(?i)\\b[a-f0-9]{32,}\\b"),
    "private_key": re.compile(r"BEGIN (RSA |DSA |EC |OPENSSH )?PRIVATE KEY"),
    "password_assignment": re.compile(r"(?i)(password|passwd|pwd)\\s*[:=]\\s*['\\\"]?[^'\\\"\\s]+"),
    "api_assignment": re.compile(r"(?i)(api[_-]?key|token|secret)\\s*[:=]\\s*['\\\"]?[^'\\\"\\s]+"),
}
TEXT_SUFFIXES = {".py", ".md", ".yml", ".yaml", ".toml", ".sh", ".sbatch", ".txt", ".csv"}
SKIP_PARTS = {".git", "data", "logs", "figures", "__pycache__"}


def run(root: Path) -> None:
    dirs = ensure_project_dirs(root)
    findings = []
    for path in root.rglob("*"):
        if path.is_dir() or any(part in SKIP_PARTS for part in path.parts):
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for name, pattern in SECRET_PATTERNS.items():
            for match in pattern.finditer(text):
                if path.name == ".env.example":
                    continue
                findings.append({"path": str(path), "pattern": name, "start": int(match.start())})
    write_json(
        dirs["manifests"] / "public_safety_scan.json",
        {
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "findings": findings,
            "passed": len(findings) == 0,
        },
    )
    if findings:
        print(f"safety_scan_fail findings={len(findings)}")
        raise SystemExit(2)
    print("safety_scan_ok")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    args = parser.parse_args()
    run(Path(args.root).resolve() if args.root else project_root())


if __name__ == "__main__":
    main()
