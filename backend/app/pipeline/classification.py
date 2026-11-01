"""Steps 4-5: 6-channel input, stage 1 (screening) and stage 2 (weighted soft-voting committee)."""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from app import config
from app.models import CommitteeMember
from app.pipeline.preprocessing import normalize_rgb, resize_mask, to_tensor

NORMAL = "normal"
EARLY_GLAUCOMA = "early_glaucoma"
ADVANCED_GLAUCOMA = "advanced_glaucoma"

# Verdict strings exactly as printed by the notebook report.
VERDICTS = {
    NORMAL: "NORMAL (Brak jaskry)",
    EARLY_GLAUCOMA: "EARLY GLAUCOMA (Wczesna)",
    ADVANCED_GLAUCOMA: "ADVANCED GLAUCOMA (Zaawansowana)",
}


@dataclass
class ClassificationResult:
    label: str                         # NORMAL / EARLY_GLAUCOMA / ADVANCED_GLAUCOMA
    stage1_probs: np.ndarray           # [normal, glaucoma]
    member_advanced: dict[str, float]  # P(Advanced) of every committee member
    soft_vote_advanced: float          # weighted P(Advanced) of the committee
    xai_target_class: int              # stage-2 class explained by the XAI maps (0 = Early, 1 = Advanced)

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
    """Stacks [RGB (normalized), vessels, disc, cup] of the ROI into a 1x6x224x224 tensor."""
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
        return torch.softmax(model(x).float(), dim=1).squeeze().cpu().numpy()


def classify(stage1: nn.Module, committee: list[CommitteeMember], x: torch.Tensor) -> ClassificationResult:
    p_stage1 = _softmax_probs(stage1, x)  # 0 = Normal, 1 = Glaucoma

    # As in the notebook, the committee always votes (also when stage 1 says Normal).
    member_advanced = {m.name: float(_softmax_probs(m.model, x)[1]) for m in committee}
    total_weight = sum(m.weight for m in committee)
    soft_vote = sum(m.weight * member_advanced[m.name] for m in committee) / max(1e-8, total_weight)
    advanced = soft_vote >= config.STAGE2_ADVANCED_THRESHOLD

    if int(np.argmax(p_stage1)) == 0:
        label, target = NORMAL, 0
    elif advanced:
        label, target = ADVANCED_GLAUCOMA, 1
    else:
        label, target = EARLY_GLAUCOMA, 0
    return ClassificationResult(label, p_stage1, member_advanced, soft_vote, target)
