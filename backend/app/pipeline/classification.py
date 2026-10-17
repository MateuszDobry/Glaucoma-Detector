"""Steps 4-6: 6-channel input, stage 1 (screening) and stage 2 (grading)."""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from app import config
from app.pipeline.preprocessing import normalize_rgb, resize_mask, to_tensor

NORMAL = "normal"
EARLY_GLAUCOMA = "early_glaucoma"
ADVANCED_GLAUCOMA = "advanced_glaucoma"

# Verdict strings exactly as printed by the notebook report.
VERDICTS = {
    NORMAL: "NORMAL (Brak jaskry)",
    EARLY_GLAUCOMA: "EARLY GLAUCOMA (Wczesna jaskra)",
    ADVANCED_GLAUCOMA: "ADVANCED GLAUCOMA (Zaawansowana jaskra)",
}


@dataclass
class ClassificationResult:
    label: str                     # NORMAL / EARLY_GLAUCOMA / ADVANCED_GLAUCOMA
    stage1_probs: np.ndarray       # [normal, glaucoma]
    stage2_probs: np.ndarray | None  # [early, advanced]; None when stage 1 says normal
    decision_model: nn.Module      # model whose decision is explained by Grad-CAM
    decision_class: int            # class index explained by Grad-CAM

    @property
    def verdict(self) -> str:
        return VERDICTS[self.label]


def build_classifier_input(
    crop_rgb: np.ndarray,
    vessel_mask: np.ndarray,
    disc_mask: np.ndarray,
    cup_mask: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Stacks [RGB (normalized), vessels, disc, cup] into a 1x6x224x224 tensor."""
    size = config.CLS_INPUT_SIZE
    channels = [
        normalize_rgb(crop_rgb, size),
        resize_mask(vessel_mask, size),
        resize_mask(disc_mask, size),
        resize_mask(cup_mask, size),
    ]
    return to_tensor(np.concatenate(channels, axis=-1), device)


def _softmax_probs(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return torch.softmax(model(x), dim=1).squeeze().cpu().numpy()


def classify(stage1: nn.Module, stage2: nn.Module, x: torch.Tensor) -> ClassificationResult:
    p_stage1 = _softmax_probs(stage1, x)
    if int(np.argmax(p_stage1)) == 0:  # 0 = Normal, 1 = Glaucoma
        return ClassificationResult(NORMAL, p_stage1, None, stage1, 0)

    p_stage2 = _softmax_probs(stage2, x)
    pred_s2 = int(np.argmax(p_stage2))  # 0 = Early, 1 = Advanced
    label = EARLY_GLAUCOMA if pred_s2 == 0 else ADVANCED_GLAUCOMA
    return ClassificationResult(label, p_stage1, p_stage2, stage2, pred_s2)
