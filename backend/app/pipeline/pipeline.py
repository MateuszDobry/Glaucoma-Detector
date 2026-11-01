"""Full pipeline (new_e2e.ipynb): U-Net vessels on the full photo -> YOLO ROI -> UNet++ disc/cup + vCDR
-> 6-channel input -> stage 1 (EfficientNet-B0) -> stage 2 committee (Swin-T, ConvNeXt-T, EfficientNet-B0)
-> 4 XAI maps fused over the committee."""
from pathlib import Path

import cv2
import numpy as np

from app.models import ModelBundle, load_models
from app.pipeline.classification import build_classifier_input, classify
from app.pipeline.preprocessing import crop, decode_image, load_image, locate_roi
from app.pipeline.result import PipelineResult
from app.pipeline.segmentation import compute_vcdr, segment_disc_cup, segment_vessels
from app.pipeline.visualization import overlay_disc_cup
from app.pipeline.xai import explain_committee, project_to_full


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
        full_hw = raw_rgb.shape[:2]

        vessel_mask = segment_vessels(m.vessel, raw_rgb, m.device)        # step 1 (full photo)
        crop_box, yolo_box = locate_roi(m.yolo, raw_bgr)                  # step 2
        crop_rgb = crop(raw_rgb, crop_box)
        disc_mask, cup_mask = segment_disc_cup(m.disc_cup, crop_rgb, m.device)  # step 3
        vcdr = compute_vcdr(disc_mask, cup_mask)

        x = build_classifier_input(crop_rgb, crop(vessel_mask, crop_box), disc_mask, cup_mask, m.device)  # step 4
        cls = classify(m.stage1, m.committee, x)                          # step 5
        xai = explain_committee(m.committee, x, cls.xai_target_class)     # step 6

        return PipelineResult(
            label=cls.label,
            verdict=cls.verdict,
            vcdr=vcdr,
            stage1_probs=cls.stage1_probs,
            member_advanced=cls.member_advanced,
            member_weights={c.name: c.weight for c in m.committee},
            member_display_names={c.name: c.display_name for c in m.committee},
            soft_vote_advanced=cls.soft_vote_advanced,
            xai_target_class=cls.xai_target_class,
            yolo_box=yolo_box,
            crop_box=crop_box,
            raw_rgb=raw_rgb,
            crop_rgb=crop_rgb,
            vessel_mask=vessel_mask,
            disc_mask=disc_mask,
            cup_mask=cup_mask,
            disc_cup_overlay=overlay_disc_cup(crop_rgb, disc_mask, cup_mask),
            classifier_input=x[0].detach().cpu().numpy(),
            xai_maps=xai.maps,
            member_gradcam_pp=xai.member_gradcam_pp,
            full_cam_map=project_to_full(xai.maps["gradcam_pp"], crop_box, full_hw),
        )
