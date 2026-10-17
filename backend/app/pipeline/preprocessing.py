"""Image loading, ROI cropping (YOLO) and tensor preparation."""
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from app import config

RoiBox = tuple[int, int, int, int]  # (x1, y1, x2, y2) in original-image pixels


def load_image(path: str | Path) -> np.ndarray:
    """Reads an image from disk as BGR (same as cv2.imread in the notebook)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    # np.fromfile + imdecode instead of cv2.imread: imread fails on non-ASCII Windows paths.
    return decode_image(np.fromfile(str(path), dtype=np.uint8).tobytes())


def decode_image(data: bytes) -> np.ndarray:
    """Decodes image bytes (e.g. an uploaded file) to a BGR array."""
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode the image (unsupported or corrupted file).")
    return bgr


def crop_roi(yolo: YOLO | None, raw_bgr: np.ndarray, raw_rgb: np.ndarray) -> tuple[np.ndarray, RoiBox | None]:
    """Step 1: crops the optic disc region found by YOLO (+25% padding).

    Small images (<= 400 px) or images without a detection are returned unchanged.
    """
    h, w = raw_rgb.shape[:2]
    if yolo is None or max(h, w) <= config.YOLO_MIN_IMAGE_SIDE:
        return raw_rgb.copy(), None

    results = yolo.predict(raw_bgr, conf=config.YOLO_CONF, imgsz=config.YOLO_IMGSZ, verbose=False)
    boxes = results[0].boxes
    if len(boxes) == 0:
        return raw_rgb.copy(), None

    x1, y1, x2, y2 = boxes[0].xyxy[0].cpu().numpy()
    bw, bh = x2 - x1, y2 - y1
    cx1 = max(0, int(x1 - bw * config.ROI_PADDING))
    cy1 = max(0, int(y1 - bh * config.ROI_PADDING))
    cx2 = min(w, int(x2 + bw * config.ROI_PADDING))
    cy2 = min(h, int(y2 + bh * config.ROI_PADDING))
    return raw_rgb[cy1:cy2, cx1:cx2], (cx1, cy1, cx2, cy2)


def normalize_rgb(img_rgb: np.ndarray, size: int) -> np.ndarray:
    """Resize + scale to [0, 1] + ImageNet normalization. Returns HWC float32."""
    return (cv2.resize(img_rgb, (size, size)).astype(np.float32) / 255.0 - config.MEAN) / config.STD


def resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    """Resize a 0/255 mask and scale to [0, 1]. Returns HW1 float32."""
    return (cv2.resize(mask, (size, size)).astype(np.float32) / 255.0)[..., np.newaxis]


def to_tensor(hwc: np.ndarray, device: torch.device) -> torch.Tensor:
    """HWC numpy -> 1xCxHxW tensor on `device`."""
    return torch.from_numpy(hwc.transpose(2, 0, 1)).unsqueeze(0).to(device)
