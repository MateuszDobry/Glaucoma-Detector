"""Run the pipeline on one or more images.

    python scripts/run_pipeline.py path/to/image.png [more.png ...] [--out outputs] [--show]

Prints the JSON result per image and saves the 5-panel report as PNG in --out.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `app` importable when run directly

import torch  # noqa: E402

from app.models import load_models  # noqa: E402
from app.pipeline import GlaucomaPipeline  # noqa: E402
from app.pipeline.visualization import render_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--models-dir", type=Path, default=None, help="defaults to GLAUCOMA_MODELS_DIR or <repo>/models")
    parser.add_argument("--device", default=None, help="cpu / cuda (default: cuda if available)")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="where to save report PNGs")
    parser.add_argument("--show", action="store_true", help="also open the report window")
    args = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = torch.device(args.device) if args.device else None
    pipeline = GlaucomaPipeline(load_models(args.models_dir, device))
    args.out.mkdir(parents=True, exist_ok=True)

    for image_path in args.images:
        result = pipeline.run_on_path(image_path)
        print(f"\n=== {image_path} ===")
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))

        fig = render_report(result)
        report_path = args.out / f"{image_path.stem}_report.png"
        fig.savefig(report_path, bbox_inches="tight", dpi=100)
        print(f"Report saved to {report_path}")
        if args.show:
            plt.show()
        plt.close(fig)


if __name__ == "__main__":
    main()
