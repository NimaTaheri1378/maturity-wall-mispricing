from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "schema_audit",
            "smoke_pull",
            "extract",
            "features",
            "econometrics",
            "models",
            "backtest",
            "diagnostics",
            "strengthen",
            "figures",
            "visual_qc",
            "closeout",
            "safety_scan",
        ],
    )
    parser.add_argument("--root", required=True)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.stage == "schema_audit":
        from mwm.schema_audit import run

        run(root)
    elif args.stage == "smoke_pull":
        from mwm.smoke_pull import run

        run(root, limit=args.limit)
    elif args.stage == "extract":
        from mwm.full_extract import run

        run(root, mode=args.mode, force=args.force)
    elif args.stage == "features":
        from mwm.features import run

        run(root, mode=args.mode)
    elif args.stage == "econometrics":
        from mwm.econometrics import run

        run(root, mode=args.mode)
    elif args.stage == "models":
        from mwm.models import run

        run(root, mode=args.mode)
    elif args.stage == "backtest":
        from mwm.backtest import run

        run(root, mode=args.mode)
    elif args.stage == "diagnostics":
        from mwm.diagnostics import run

        run(root, mode=args.mode)
    elif args.stage == "strengthen":
        from mwm.strengthen import run

        run(root, mode=args.mode)
    elif args.stage == "figures":
        from mwm.figures import run

        run(root, mode=args.mode)
    elif args.stage == "visual_qc":
        from mwm.visual_qc import run

        run(root, mode=args.mode)
    elif args.stage == "safety_scan":
        from mwm.public_safety import run

        run(root)
    elif args.stage == "closeout":
        from mwm.closeout import run

        run(root, mode=args.mode)


if __name__ == "__main__":
    main()
