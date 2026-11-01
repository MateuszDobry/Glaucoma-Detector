"""Loading all seven checkpoints once into a single `ModelBundle`."""
import logging
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from ultralytics import YOLO

from app import config
from app.models.architectures import (
    Glaucoma2ClassModel,
    build_committee_model,
    build_disc_cup_model,
    build_vessel_model,
    disable_inplace,
)

logger = logging.getLogger(__name__)


@dataclass
class CommitteeMember:
    name: str
    display_name: str
    weight: float
    model: nn.Module


@dataclass
class ModelBundle:
    device: torch.device
    yolo: YOLO | None  # None -> the input image is treated as an already cropped ROI
    vessel: nn.Module
    disc_cup: nn.Module
    stage1: nn.Module
    committee: list[CommitteeMember]  # stage 2, in soft-voting order


def _read_state_dict(path: Path, device: torch.device) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    return ckpt


def _load_weights(model: nn.Module, path: Path, device: torch.device) -> nn.Module:
    if not path.exists():
        # The notebook skipped missing committee members silently; we fail loudly instead.
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    model.to(device)
    model.load_state_dict(_read_state_dict(path, device))
    model.eval()
    return model


def load_models(models_dir: str | Path | None = None, device: torch.device | None = None) -> ModelBundle:
    models_dir = Path(models_dir) if models_dir else config.MODELS_DIR
    device = device or config.get_device()
    logger.info("Loading models from %s on %s", models_dir, device)

    yolo_path = models_dir / config.YOLO_MODEL_FILE
    yolo = None
    if yolo_path.exists():
        yolo = YOLO(str(yolo_path))
    else:
        logger.warning("YOLO model not found (%s) - images will be treated as an already cropped ROI.", yolo_path)

    stage1 = _load_weights(Glaucoma2ClassModel(num_classes=2), models_dir / config.STAGE1_MODEL_FILE, device)
    committee = [
        CommitteeMember(
            name=spec.name,
            display_name=spec.display_name,
            weight=spec.weight,
            model=_load_weights(build_committee_model(spec.arch), models_dir / spec.file, device),
        )
        for spec in config.STAGE2_COMMITTEE
    ]
    for model in [stage1] + [member.model for member in committee]:
        disable_inplace(model)

    return ModelBundle(
        device=device,
        yolo=yolo,
        vessel=_load_weights(build_vessel_model(), models_dir / config.VESSEL_MODEL_FILE, device),
        disc_cup=_load_weights(build_disc_cup_model(), models_dir / config.DISC_CUP_MODEL_FILE, device),
        stage1=stage1,
        committee=committee,
    )
