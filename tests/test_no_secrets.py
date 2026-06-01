from pathlib import Path


def test_no_known_secret_markers_in_tracked_text_files():
    root = Path(__file__).resolve().parents[1]
    blocked = [
        "FRED_" + "API_KEY=",
        "WRDS_" + "PASSWORD",
        "BEGIN " + "PRIVATE KEY",
        "api_" + "key:",
    ]
    for path in root.rglob("*"):
        if ".git" in path.parts or path.is_dir():
            continue
        if path.suffix.lower() not in {".py", ".md", ".yml", ".yaml", ".toml", ".sh", ".sbatch"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for marker in blocked:
            assert marker not in text or path.name == ".env.example"
