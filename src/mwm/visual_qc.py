from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image, ImageDraw

from mwm.io import write_json
from mwm.paths import ensure_project_dirs, project_root


def run(root: Path, mode: str) -> None:
    dirs = ensure_project_dirs(root)
    records = []
    thumbs = []
    for path in sorted((root / "figures" / "paper").glob("*.png")):
        with Image.open(path) as img:
            w, h = img.size
            records.append(
                {
                    "path": str(path),
                    "width": int(w),
                    "height": int(h),
                    "ok_resolution": bool(w >= 1400 and h >= 900),
                    "mode": img.mode,
                    "pdf_exists": path.with_suffix(".pdf").exists(),
                    "svg_exists": path.with_suffix(".svg").exists(),
                }
            )
            thumb = img.convert("RGB")
            thumb.thumbnail((480, 300))
            canvas = Image.new("RGB", (520, 360), "white")
            canvas.paste(thumb, ((520 - thumb.width) // 2, 12))
            draw = ImageDraw.Draw(canvas)
            label = path.stem.replace("_", " ")[:62]
            draw.text((20, 322), label, fill=(20, 20, 20))
            thumbs.append(canvas)
    contact_sheet = None
    if thumbs:
        cols = 2
        rows = (len(thumbs) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 520, rows * 360), "white")
        for i, thumb in enumerate(thumbs):
            sheet.paste(thumb, ((i % cols) * 520, (i // cols) * 360))
        contact_sheet = dirs["visual_checks"] / f"figure_contact_sheet_{mode}.png"
        sheet.save(contact_sheet)
    write_json(
        dirs["visual_checks"] / f"figure_qc_{mode}.json",
        {
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "mode": mode,
            "figures": records,
            "all_resolution_ok": all(r["ok_resolution"] for r in records) if records else False,
            "all_vector_exports_ok": all(r["pdf_exists"] and r["svg_exists"] for r in records) if records else False,
            "contact_sheet": str(contact_sheet) if contact_sheet else None,
        },
    )
    print(f"visual_qc_ok n={len(records)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()
    run(Path(args.root).resolve() if args.root else project_root(), args.mode)


if __name__ == "__main__":
    main()
