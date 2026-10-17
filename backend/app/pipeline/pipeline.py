"""Full pipeline: YOLO (ROI) -> U-Net (vessels) -> UNet++ (disc/cup + vCDR) -> stage 1 -> stage 2 -> Grad-CAM."""
from pathlib import Path

import cv2
import numpy as np

from app.models import ModelBundle, load_models
from app.pipeline.classification import build_classifier_input, classify
from app.pipeline.gradcam import compute_gradcam
from app.pipeline.preprocessing import crop_roi, decode_image, load_image
from app.pipeline.result import PipelineResult
from app.pipeline.segmentation import compute_vcdr, segment_disc_cup, segment_vessels
from app.pipeline.visualization import overlay_cam, overlay_disc_cup


class GlaucomaPipeline:
    """Load once, run many times (models stay in memory between calls)."""

    def __init__(self, models: ModelBundle | None = None):
        self.models = models or load_models()

    def run_on_path(self, path: str | Path) -> PipelineResult:
        return self.run(load_image(path))

    def run_on_bytes(self, data: bytes) -> PipelineResult:
        return self.run(decode_image(data))

    def run(self, raw_bgr: np.ndarray) -> PipelineResult:
        m = self.models
        raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)

        crop_rgb, yolo_box = crop_roi(m.yolo, raw_bgr, raw_rgb)

        vessel_mask = segment_vessels(m.vessel, crop_rgb, m.device)
        disc_mask, cup_mask = segment_disc_cup(m.disc_cup, crop_rgb, m.device)
        vcdr = compute_vcdr(disc_mask, cup_mask)

        x = build_classifier_input(crop_rgb, vessel_mask, disc_mask, cup_mask, m.device)
        cls = classify(m.stage1, m.stage2, x)

        cam_map = compute_gradcam(cls.decision_model, cls.decision_model.backbone.conv_head, x, cls.decision_class)

        return PipelineResult(
            label=cls.label,
            verdict=cls.verdict,
            vcdr=vcdr,
            stage1_probs=cls.stage1_probs,
            stage2_probs=cls.stage2_probs,
            yolo_box=yolo_box,
            raw_rgb=raw_rgb,
            crop_rgb=crop_rgb,
            vessel_mask=vessel_mask,
            disc_mask=disc_mask,
            cup_mask=cup_mask,
            cam_map=cam_map,
            cam_overlay=overlay_cam(crop_rgb, cam_map),
            disc_cup_overlay=overlay_disc_cup(crop_rgb, disc_mask, cup_mask),
        )
