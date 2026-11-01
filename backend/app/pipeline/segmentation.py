"""Steps 1 and 3: vessel segmentation (full image), optic disc/cup segmentation (ROI) and vCDR."""
import cv2
import numpy as np
import torch
import torch.nn as nn

from app import config
from app.pipeline.preprocessing import normalize_rgb, to_tensor


def _predict_probs(model: nn.Module, img_rgb: np.ndarray, device: torch.device) -> np.ndarray:
    x = to_tensor(normalize_rgb(img_rgb, config.SEG_INPUT_SIZE), device)
    with torch.no_grad():
        return torch.sigmoid(model(x)).squeeze().cpu().numpy()


def _to_mask(prob: np.ndarray, size_wh: tuple[int, int], threshold: float) -> np.ndarray:
    """Upscale a probability map to the target size and binarize to a 0/255 uint8 mask."""
    return (cv2.resize(prob, size_wh) > threshold).astype(np.uint8) * 255


def green_clahe(raw_rgb: np.ndarray) -> np.ndarray:
    """Green channel enhanced with CLAHE, repeated to 3 channels (input format of the vessel U-Net)."""
    clahe = cv2.createCLAHE(clipLimit=config.CLAHE_CLIP_LIMIT, tileGridSize=config.CLAHE_TILE_GRID)
    green = clahe.apply(raw_rgb[:, :, 1])
    return np.stack([green, green, green], axis=-1)


def segment_vessels(model: nn.Module, raw_rgb: np.ndarray, device: torch.device) -> np.ndarray:
    """Step 1: vessel mask of the FULL photo (the U-Net was trained on full RVFTC images)."""
    h, w = raw_rgb.shape[:2]
    prob = _predict_probs(model, green_clahe(raw_rgb), device)
    return _to_mask(prob, (w, h), config.VESSEL_THRESHOLD)


def segment_disc_cup(model: nn.Module, crop_rgb: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Step 3: returns (disc_mask, cup_mask) of the ROI; the cup is clipped to lie inside the disc."""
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
