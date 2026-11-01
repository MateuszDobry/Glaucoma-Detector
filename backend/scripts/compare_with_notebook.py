"""Verification: does the backend give the same results as codes/new_e2e.ipynb?

    python scripts/compare_with_notebook.py img1.png img2.jpg ... [--notebook ../codes/new_e2e.ipynb]

The reference is the ORIGINAL code of the notebook cell, executed as-is; only the Colab-specific
parts are replaced (pip install, Google Drive paths, the automatic demo run at the end, plotting to
the screen/disk). For every image both implementations run on the same models and device, and we
compare: the 6-channel classifier input, stage-1 probabilities, every committee vote, the soft vote,
the verdict, vCDR, the four fused XAI maps, the Grad-CAM++ of every member and the full-image map.

Exit code 0 = all images match, 1 = at least one mismatch.
"""
import argparse
import contextlib
import importlib.util
import io
import json
import re
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `app` importable when run directly

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from app import config  # noqa: E402
from app.models import load_models  # noqa: E402
from app.pipeline import GlaucomaPipeline  # noqa: E402
from app.pipeline.xai import METHODS  # noqa: E402

DEFAULT_NOTEBOOK = config.REPO_DIR / "codes" / "new_e2e.ipynb"
ATOL_INPUT = 1e-5
ATOL_PROB = 1e-4
ATOL_MAP = 1e-3

PATHS_START = "MULTICLASS_DIR = find_existing_path("
PATHS_END = 'print("📂'
DEMO_START = "# 6. AUTOMATYCZNY WYBÓR"
DEVICE_LINE = "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')"


class _Proxy:
    """Module proxy that overrides a few attributes and forwards everything else."""

    def __init__(self, module, **overrides):
        self._module = module
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(self._module, name)


def load_reference(notebook_path: Path, models_dir: Path, device: torch.device) -> dict:
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = "".join(nb["cells"][0]["source"])

    start, end, demo = source.find(PATHS_START), source.find(PATHS_END), source.find(DEMO_START)
    if min(start, end, demo) < 0 or DEVICE_LINE not in source:
        raise RuntimeError("Notebook layout changed - could not find the blocks to replace.")
    paths = {
        "MULTICLASS_DIR": models_dir / "__no_dataset__",
        "IMAGES_GAMMA_DIR": models_dir / "__no_dataset__",
        "EXCEL_GAMMA_PATH": models_dir / "__no_dataset__.xlsx",
        "ENSEMBLE_DIR": models_dir,
        "STAGE1_PATH": models_dir / config.STAGE1_MODEL_FILE,
        "OLD_EFFB0_PATH": models_dir / next(s.file for s in config.STAGE2_COMMITTEE if s.name == "efficientnet_b0"),
        "YOLO_PATH": models_dir / config.YOLO_MODEL_FILE,
        "VESSEL_PATH": models_dir / config.VESSEL_MODEL_FILE,
        "UNETPP_PATH": models_dir / config.DISC_CUP_MODEL_FILE,
    }
    injected = "".join(f"{name} = {str(path)!r}\n" for name, path in paths.items())
    source = source[:start] + injected + source[end:demo]
    source = source.replace(DEVICE_LINE, f"device = torch.device({str(device)!r})")
    source = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("!"))

    # pandas is only used by the removed demo block (reading the dataset's Excel file).
    if importlib.util.find_spec("pandas") is None:
        sys.modules["pandas"] = types.ModuleType("pandas")

    ns: dict = {"__name__": "new_e2e_reference"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(source, str(notebook_path), "exec"), ns)

    import matplotlib.pyplot as plt

    ns["cv2"] = _Proxy(cv2, imread=lambda p, flags=cv2.IMREAD_COLOR: cv2.imdecode(np.fromfile(p, dtype=np.uint8), flags))
    ns["plt"] = _Proxy(plt, show=lambda *a, **k: None, savefig=lambda *a, **k: None)

    capture: dict = {}
    ns["_capture"] = capture

    def hook_first(key):
        def hook(module, inputs, output):
            capture.setdefault(key, (inputs[0].detach().cpu().numpy(), output.detach().float().cpu()))
        return hook

    ns["stage1_model"].register_forward_hook(hook_first("stage1"))
    for name, (model, _, _) in ns["stage2_committee"].items():
        model.register_forward_hook(hook_first(name))

    original_overlay = ns["overlay_heatmap"]

    def capturing_overlay(img_rgb, cam_2d, *args, **kwargs):
        capture.setdefault("overlay_cams", []).append(np.array(cam_2d, dtype=np.float32))
        return original_overlay(img_rgb, cam_2d, *args, **kwargs)

    ns["overlay_heatmap"] = capturing_overlay
    return ns


def run_reference(ns: dict, image_path: Path) -> dict:
    import matplotlib.pyplot as plt

    ns["_capture"].clear()
    with contextlib.redirect_stdout(io.StringIO()):
        ns["diagnose_with_all_heatmaps"](str(image_path))
    report = plt.gcf().axes[4].texts[0].get_text()
    plt.close("all")

    cap = ns["_capture"]
    names = list(ns["stage2_committee"])
    cams = cap["overlay_cams"]  # call order: full map, 4 fused maps, Grad-CAM++ of every member
    return {
        "input": cap["stage1"][0][0],
        "stage1": torch.softmax(cap["stage1"][1], dim=1)[0].numpy(),
        "members": {n: float(torch.softmax(cap[n][1], dim=1)[0, 1]) for n in names},
        "weights": {n: ns["stage2_committee"][n][2] for n in names},
        "vcdr": float(re.search(r"vCDR: ([0-9.]+)", report).group(1)),
        "verdict": report.split("WERDYKT:\n")[1].strip(),
        "full_map": cams[0],
        "maps": dict(zip(METHODS, cams[1:5])),
        "member_maps": dict(zip(names, cams[5:5 + len(names)])),
    }


def maxdiff(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float("inf") if a.shape != b.shape else float(np.max(np.abs(a - b))) if a.size else 0.0


def compare(image_path: Path, ns: dict, pipeline: GlaucomaPipeline) -> bool:
    ref = run_reference(ns, image_path)
    new = pipeline.run_on_path(image_path)

    # The notebook names the EfficientNet-B0 member "Twoj_EfficientNet_B0".
    ref_members = dict(zip([s.name for s in config.STAGE2_COMMITTEE], ref["members"].values()))
    ref_soft = sum(w * p for w, p in zip(ref["weights"].values(), ref["members"].values())) / sum(ref["weights"].values())

    checks = [
        ("6-ch input", maxdiff(ref["input"], new.classifier_input), ATOL_INPUT),
        ("stage-1 probs", maxdiff(ref["stage1"], new.stage1_probs), ATOL_PROB),
        *[(f"vote {n}", abs(ref_members[n] - new.member_advanced[n]), ATOL_PROB) for n in new.member_advanced],
        ("soft vote", abs(ref_soft - new.soft_vote_advanced), ATOL_PROB),
        ("vCDR (3 dp)", abs(ref["vcdr"] - round(new.vcdr, 3)), 1e-9),
        *[(f"map {k}", maxdiff(ref["maps"][k], new.xai_maps[k]), ATOL_MAP) for k in METHODS],
        *[(f"member map {n}", maxdiff(m, new.member_gradcam_pp[s.name]), ATOL_MAP)
          for (n, m), s in zip(ref["member_maps"].items(), config.STAGE2_COMMITTEE)],
        ("full-image map", maxdiff(ref["full_map"], new.full_cam_map), ATOL_MAP),
    ]
    verdict_ok = ref["verdict"] == new.verdict

    print(f"\n=== {image_path.name} ===  ({new.verdict}, soft vote {new.soft_vote_advanced:.3f}, ROI {new.yolo_box})")
    print(f"  [{'OK' if verdict_ok else 'DIFF'}] {'verdict':16s} {ref['verdict']!r} vs {new.verdict!r}")
    for name, diff, tol in checks:
        print(f"  [{'OK' if diff <= tol else 'DIFF'}] {name:16s} max |diff| = {diff:.2e}")
    return verdict_ok and all(diff <= tol for _, diff, tol in checks)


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
    ns = load_reference(args.notebook, args.models_dir, device)
    print("Loading backend implementation...")
    pipeline = GlaucomaPipeline(load_models(args.models_dir, device))

    results = [compare(p, ns, pipeline) for p in args.images]
    print(f"\n{sum(results)}/{len(results)} images identical to the notebook.")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
