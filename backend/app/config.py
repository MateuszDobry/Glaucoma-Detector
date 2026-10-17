"""Central configuration: model paths, device selection and the pipeline constants.

All numeric constants are copied 1:1 from `codes/e2e.ipynb`. Changing any of them
changes the model inputs/outputs, so keep them in sync with the notebook.
"""
import os
from pathlib import Path

import numpy as np
import torch

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BACKEND_DIR.parent

# Folder with the five checkpoints. Locally: <repo>/models, on Colab: a Drive folder,
# on Modal: /models (Modal Volume). Override with the GLAUCOMA_MODELS_DIR env variable.
MODELS_DIR = Path(os.environ.get("GLAUCOMA_MODELS_DIR", REPO_DIR / "models"))

YOLO_MODEL_FILE = "yolo-roi-v1.pt"
VESSEL_MODEL_FILE = "vessel_segmentation_model.pth"
DISC_CUP_MODEL_FILE = "segmentation_model_on_ORIGA.pth"
STAGE1_MODEL_FILE = "glaucoma_detection.pth"
STAGE2_MODEL_FILE = "glaucoma_grading.pth"

# ImageNet normalization
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Step 1 - ROI detection (YOLO)
YOLO_CONF = 0.20
YOLO_IMGSZ = 640
YOLO_MIN_IMAGE_SIDE = 400  # smaller images are treated as an already cropped ROI
ROI_PADDING = 0.25         # 25% padding around the detected box

# Steps 2-3 - segmentation
SEG_INPUT_SIZE = 512
VESSEL_THRESHOLD = 0.50
DISC_THRESHOLD = 0.40
CUP_THRESHOLD = 0.50

# Steps 4-6 - classification
CLS_INPUT_SIZE = 224

# Step 7 - Grad-CAM
CAM_ALPHA = 0.45


# REST API
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_IMAGE_SIDE = 64
MAX_IMAGE_SIDE = 8000
MAX_IMAGE_PIXELS = 40_000_000  # guards against "decompression bomb" images
PREVIEW_MAX_SIDE = 1024  # max side of the "original" preview image returned by the API
ANALYSIS_TIMEOUT_S =float(os.environ.get("GLAUCOMA_ANALYSIS_TIMEOUT_S", 120))
# Frontend origins allowed by CORS: comma-separated list (default: local Vite dev / preview servers).
CORS_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "GLAUCOMA_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
    ).split(",")
    if o.strip()
]
# Optional regex for origins that cannot be listed up front (e.g. Vercel preview deployments).
CORS_ORIGIN_REGEX = os.environ.get("GLAUCOMA_CORS_ORIGIN_REGEX") or None


def get_device() -> torch.device:
    """`GLAUCOMA_DEVICE=cpu` forces CPU, otherwise CUDA is used when available."""
    forced = os.environ.get("GLAUCOMA_DEVICE")
    if forced:
        return torch.device(forced)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
