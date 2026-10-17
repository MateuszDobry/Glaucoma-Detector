"""Steps 2-3: vessel segmentation, optic disc/cup segmentation and vCDR."""
import cv2
import numpy as np
import torch
import torch.nn as nn

from app import config
from app.pipeline.preprocessing import normalize_rgb, to_tensor


def _predict_probs(model: nn.Module, crop_rgb: np.ndarray, device: torch.device) -> np.ndarray:
    x = to_tensor(normalize_rgb(crop_rgb, config.SEG_INPUT_SIZE), device)
    with torch.no_grad():
        return torch.sigmoid(model(x)).squeeze().cpu().numpy()


def _to_mask(prob: np.ndarray, size_wh: tuple[int, int], threshold: float) -> np.ndarray:
    """Upscale a probability map to the crop size and binarize to a 0/255 uint8 mask."""
    return (cv2.resize(prob, size_wh) > threshold).astype(np.uint8) * 255


def segment_vessels(model: nn.Module, crop_rgb: np.ndarray, device: torch.device) -> np.ndarray:
    ch, cw = crop_rgb.shape[:2]
    prob = _predict_probs(model, crop_rgb, device)
    return _to_mask(prob, (cw, ch), config.VESSEL_THRESHOLD)


def segment_disc_cup(model: nn.Module, crop_rgb: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Returns (disc_mask, cup_mask); the cup is clipped to lie inside the disc."""
    ch, cw = crop_rgb.shape[:2]
    probs = _predict_probs(model, crop_rgb, device)
    disc_mask = _to_mask(probs[0], (cw, ch), config.DISC_THRESHOLD)
    cup_mask = _to_mask(probs[1], (cw, ch), config.CUP_THRESHOLD)
    cup_mask = cv2.bitwise_and(cup_mask, disc_mask)
    return disc_mask, cup_mask


def _vertical_extent(mask: np.ndarray) -> int:
    rows = np.where(mask > 0)[0]
    return int(rows[-1] - rows[0] + 1) if rows.size else 0


def compute_vcdr(disc_mask: np.ndarray, cup_mask: np.ndarray) -> float:
    """Vertical cup-to-disc ratio = cup height / disc height (in pixels)."""
    h_disc = _vertical_extent(disc_mask) or 1  # notebook: 1 when no disc is found
    h_cup = _vertical_extent(cup_mask)
    return float(h_cup) / float(h_disc)
