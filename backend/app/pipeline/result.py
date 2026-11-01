"""Pipeline output: all intermediate arrays + a JSON-ready view for the API."""
from dataclasses import dataclass

import numpy as np

from app import config
from app.pipeline.visualization import (
    JPEG,
    PNG,
    draw_roi_box,
    encode_base64,
    fit_within,
    overlay_heatmap,
)
from app.pipeline.xai import METHODS

Box = tuple[int, int, int, int]


@dataclass
class PipelineResult:
    label: str                           # normal / early_glaucoma / advanced_glaucoma
    verdict: str                         # human-readable verdict (same text as the notebook)
    vcdr: float
    stage1_probs: np.ndarray             # [normal, glaucoma]
    member_advanced: dict[str, float]    # P(Advanced) of every committee member
    member_weights: dict[str, float]
    member_display_names: dict[str, str]
    soft_vote_advanced: float            # weighted P(Advanced)
    xai_target_class: int                # 0 = maps explain "Early", 1 = "Advanced"
    yolo_box: Box | None                 # None when YOLO was skipped or found nothing
    crop_box: Box                        # ROI used by the models (whole image without a detection)

    raw_rgb: np.ndarray
    crop_rgb: np.ndarray
    vessel_mask: np.ndarray              # uint8 0/255, FULL image size
    disc_mask: np.ndarray                # uint8 0/255, ROI size
    cup_mask: np.ndarray
    disc_cup_overlay: np.ndarray         # RGB, ROI size
    classifier_input: np.ndarray         # 6x224x224 float32 tensor given to the classifiers
    xai_maps: dict[str, np.ndarray]      # fused maps per method, 224x224
    member_gradcam_pp: dict[str, np.ndarray]
    full_cam_map: np.ndarray             # fused Grad-CAM++ projected onto the full photo

    @property
    def stage2_probs(self) -> np.ndarray:
        return np.array([1.0 - self.soft_vote_advanced, self.soft_vote_advanced])

    def to_dict(self, include_images: bool = False) -> dict:
        data = {
            "label": self.label,
            "verdict": self.verdict,
            "vcdr": round(self.vcdr, 4),
            "probabilities": {
                "stage1": {"normal": float(self.stage1_probs[0]), "glaucoma": float(self.stage1_probs[1])},
                "stage2": {
                    "early": 1.0 - self.soft_vote_advanced,
                    "advanced": self.soft_vote_advanced,
                    "threshold": config.STAGE2_ADVANCED_THRESHOLD,
                    "members": [
                        {
                            "name": name,
                            "display_name": self.member_display_names[name],
                            "weight": self.member_weights[name],
                            "advanced": p,
                        }
                        for name, p in self.member_advanced.items()
                    ],
                },
            },
            "xai_target": "advanced" if self.xai_target_class == 1 else "early",
            "roi_box": None if self.yolo_box is None else dict(zip(("x1", "y1", "x2", "y2"), map(int, self.yolo_box))),
        }
        if include_images:
            data["images"] = self._encode_images()
        return data

    def _encode_images(self) -> dict:
        roi_alpha = config.CAM_ALPHA_ROI
        full_side = config.PREVIEW_MAX_SIDE
        return {
            # Photos and heat maps as JPEG; the binary vessel mask as PNG (smaller and sharper).
            "formats": {
                "original": JPEG, "roi": JPEG, "vessels": PNG, "disc_cup": JPEG,
                "gradcam": JPEG, "xai": JPEG, "committee": JPEG,
            },
            "original": encode_base64(fit_within(draw_roi_box(self.raw_rgb, self.yolo_box), full_side)),
            "roi": encode_base64(self.crop_rgb),
            "vessels": encode_base64(fit_within(self.vessel_mask, full_side), PNG),
            "disc_cup": encode_base64(self.disc_cup_overlay),
            "gradcam": encode_base64(fit_within(
                overlay_heatmap(self.raw_rgb, self.full_cam_map, config.CAM_ALPHA_FULL), full_side)),
            "xai": {k: encode_base64(overlay_heatmap(self.crop_rgb, self.xai_maps[k], roi_alpha)) for k in METHODS},
            "committee": {
                name: encode_base64(overlay_heatmap(self.crop_rgb, cam, roi_alpha))
                for name, cam in self.member_gradcam_pp.items()
            },
        }
