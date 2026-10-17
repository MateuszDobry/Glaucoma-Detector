"""Stage 1 verification: does the refactored pipeline give the same results as e2e.ipynb?

    python scripts/compare_with_notebook.py img1.png img2.jpg ... [--notebook ../codes/e2e.ipynb]

The reference is the ORIGINAL code of the notebook's first cell, executed as-is; only the
Colab-specific lines (pip install, Google Drive mount, Drive paths) are replaced. For every
image both implementations run on the same models directory and device, and we compare:
verdict, ROI box, ROI crop, vCDR, stage-1 probabilities and the Grad-CAM map.

Exit code 0 = all images match, 1 = at least one mismatch.
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `app` importable when run directly

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from app import config  # noqa: E402
from app.models import load_models  # noqa: E402
from app.pipeline import GlaucomaPipeline  # noqa: E402

DEFAULT_NOTEBOOK = config.REPO_DIR / "codes" / "e2e.ipynb"
PROB_ATOL = 1e-4
VCDR_ATOL = 1e-6
CAM_ATOL = 1e-3

CONFIG_START = "# 1. Montowanie Dysku"
CONFIG_END = "device = torch.device"


class _Cv2Proxy:
    """cv2 for the notebook code, but with an imread that works on non-ASCII Windows paths."""

    def __getattr__(self, name):
        return getattr(cv2, name)

    @staticmethod
    def imread(path, flags=cv2.IMREAD_COLOR):
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)


def load_reference(notebook_path: Path, models_dir: Path, device: torch.device) -> dict:
    """Executes the notebook's pipeline cell and returns its global namespace."""
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = "".join(nb["cells"][0]["source"])

    start, end = source.find(CONFIG_START), source.find(CONFIG_END)
    if start < 0 or end < 0:
        raise RuntimeError("Notebook layout changed - could not find the path configuration block.")

    paths = {
        "YOLO_MODEL_PATH": models_dir / config.YOLO_MODEL_FILE,
        "VESSEL_MODEL_PATH": models_dir / config.VESSEL_MODEL_FILE,
        "UNETPP_MODEL_PATH": models_dir / config.DISC_CUP_MODEL_FILE,
        "STAGE1_MODEL_PATH": models_dir / config.STAGE1_MODEL_FILE,
        "STAGE2_MODEL_PATH": models_dir / config.STAGE2_MODEL_FILE,
    }
    injected = "".join(f"{name} = {str(path)!r}\n" for name, path in paths.items())
    source = source[:start] + injected + source[end:]
    source = source.replace(CONFIG_END + '("cuda" if torch.cuda.is_available() else "cpu")', f"device = torch.device({str(device)!r})")
    source = "\n".join(
        line for line in source.splitlines()
        if not line.lstrip().startswith("!") and "google.colab" not in line
    )

    ns: dict = {"__name__": "e2e_reference"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(source, str(notebook_path), "exec"), ns)
    ns["cv2"] = _Cv2Proxy()

    # Capture what the notebook passes to overlay_cam (the ROI crop and the Grad-CAM map).
    captured: dict = {}
    original_overlay = ns["overlay_cam"]

    def capturing_overlay(img_rgb, cam, alpha=0.45):
        captured["crop_rgb"], captured["cam"] = img_rgb.copy(), cam.copy()
        return original_overlay(img_rgb, cam, alpha)

    ns["overlay_cam"] = capturing_overlay
    ns["_captured"] = captured
    return ns


def compare(image_path: Path, reference_ns: dict, pipeline: GlaucomaPipeline) -> bool:
    ref = reference_ns["diagnose_glaucoma_pipeline"](str(image_path), show_plot=False)
    ref_crop, ref_cam = reference_ns["_captured"]["crop_rgb"], reference_ns["_captured"]["cam"]
    new = pipeline.run_on_path(image_path)

    checks = [
        ("verdict", ref["verdict"] == new.verdict, f"{ref['verdict']!r} vs {new.verdict!r}"),
        ("ROI box", ref["yolo_box"] == new.yolo_box, f"{ref['yolo_box']} vs {new.yolo_box}"),
        ("ROI crop", ref_crop.shape == new.crop_rgb.shape and np.array_equal(ref_crop, new.crop_rgb),
         f"shape {ref_crop.shape} vs {new.crop_rgb.shape}"),
        ("vCDR", abs(ref["vcdr"] - new.vcdr) <= VCDR_ATOL, f"{ref['vcdr']:.6f} vs {new.vcdr:.6f}"),
        ("stage-1 probs", np.allclose(ref["stage1_probs"], new.stage1_probs, atol=PROB_ATOL),
         f"{np.round(ref['stage1_probs'], 6)} vs {np.round(new.stage1_probs, 6)}"),
        ("Grad-CAM", ref_cam.shape == new.cam_map.shape and np.allclose(ref_cam, new.cam_map, atol=CAM_ATOL),
         f"max |diff| = {np.abs(ref_cam - new.cam_map).max() if ref_cam.shape == new.cam_map.shape else 'shape mismatch'}"),
    ]

    print(f"\n=== {image_path.name} ===")
    for name, ok, detail in checks:
        print(f"  [{'OK' if ok else 'DIFF'}] {name:14s} {detail}")
    return all(ok for _, ok, _ in checks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument("--device", default=None, help="cpu / cuda (default: cuda if available)")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")

    device = torch.device(args.device) if args.device else config.get_device()
    print(f"Device: {device} | models: {args.models_dir}")
    print("Loading reference (notebook) implementation...")
    reference_ns = load_reference(args.notebook, args.models_dir, device)
    print("Loading refactored implementation...")
    pipeline = GlaucomaPipeline(load_models(args.models_dir, device))

    results = [compare(p, reference_ns, pipeline) for p in args.images]
    passed = sum(results)
    print(f"\n{passed}/{len(results)} images identical to the notebook.")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
