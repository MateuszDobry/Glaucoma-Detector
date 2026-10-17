"""Pipeline output: all intermediate arrays + a JSON-ready view for the API."""
from dataclasses import dataclass

import numpy as np

from app import config
from app.pipeline.visualization import draw_roi_box, encode_png_base64, fit_within


@dataclass
class PipelineResult:
    label: str                       # normal / early_glaucoma / advanced_glaucoma
    verdict: str                     # human-readable verdict (same text as the notebook)
    vcdr: float
    stage1_probs: np.ndarray         # [normal, glaucoma]
    stage2_probs: np.ndarray | None  # [early, advanced], None when stage 2 was skipped
    yolo_box: tuple[int, int, int, int] | None

    raw_rgb: np.ndarray
    crop_rgb: np.ndarray
    vessel_mask: np.ndarray          # uint8 0/255, crop size
    disc_mask: np.ndarray
    cup_mask: np.ndarray
    cam_map: np.ndarray              # float [0, 1], 7x7 (EfficientNet-B0 conv_head)
    cam_overlay: np.ndarray          # RGB, crop size
    disc_cup_overlay: np.ndarray     # RGB, crop size

    def to_dict(self, include_images: bool = False) -> dict:
        data = {
            "label": self.label,
            "verdict": self.verdict,
            "vcdr": round(self.vcdr, 4),
            "probabilities": {
                "stage1": {"normal": float(self.stage1_probs[0]), "glaucoma": float(self.stage1_probs[1])},
                "stage2": None if self.stage2_probs is None else {
                    "early": float(self.stage2_probs[0]),
                    "advanced": float(self.stage2_probs[1]),
                },
            },
            "roi_box": None if self.yolo_box is None else dict(zip(("x1", "y1", "x2", "y2"), map(int, self.yolo_box))),
        }
        if include_images:
            data["images"] = {
                # Preview only - full-resolution photos would make the response several MB.
                "original": encode_png_base64(fit_within(draw_roi_box(self.raw_rgb, self.yolo_box),
                                                         config.PREVIEW_MAX_SIDE)),
                "roi": encode_png_base64(self.crop_rgb),
                "vessels": encode_png_base64(self.vessel_mask),
                "disc_cup": encode_png_base64(self.disc_cup_overlay),
                "gradcam": encode_png_base64(self.cam_overlay),
            }
        return data
