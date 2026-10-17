"""Pydantic models of the REST API responses (shown in Swagger UI and used by the frontend types)."""
from typing import Literal

from pydantic import BaseModel, Field

DISCLAIMER = (
    "Eksperymentalny demonstrator AI. Wynik nie stanowi diagnozy medycznej "
    "i nie może zastąpić badania okulistycznego."
)


class Stage1Probabilities(BaseModel):
    normal: float = Field(..., ge=0, le=1)
    glaucoma: float = Field(..., ge=0, le=1)


class Stage2Probabilities(BaseModel):
    early: float = Field(..., ge=0, le=1)
    advanced: float = Field(..., ge=0, le=1)


class Probabilities(BaseModel):
    stage1: Stage1Probabilities = Field(..., description="Screening: Normal / Glaucoma")
    stage2: Stage2Probabilities | None = Field(None, description="Grading: Early / Advanced; null when stage 1 = Normal")


class RoiBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class ResultImages(BaseModel):
    """All images are base64-encoded PNG (use as `data:image/png;base64,<value>`)."""

    original: str = Field(..., description="Uploaded image with the YOLO ROI drawn in red (max 1024 px per side)")
    roi: str = Field(..., description="Cropped optic disc region used by the models")
    vessels: str = Field(..., description="Binary vessel mask (U-Net)")
    disc_cup: str = Field(..., description="Optic disc (green) and cup (blue) overlay (UNet++)")
    gradcam: str = Field(..., description="Grad-CAM heatmap of the deciding classifier")


class AnalysisInfo(BaseModel):
    processing_time_ms: int
    image_width: int
    image_height: int
    roi_detected: bool = Field(..., description="False -> image was treated as an already cropped ROI")
    device: str


class AnalysisResponse(BaseModel):
    label: Literal["normal", "early_glaucoma", "advanced_glaucoma"]
    verdict: str
    vcdr: float = Field(..., description="Vertical cup-to-disc ratio")
    probabilities: Probabilities
    roi_box: RoiBox | None = Field(..., description="ROI in original-image pixels; null when YOLO was skipped")
    images: ResultImages | None = Field(None, description="Omitted when include_images=false")
    analysis: AnalysisInfo
    disclaimer: str = DISCLAIMER


class HealthResponse(BaseModel):
    status: Literal["ok"]
    models_loaded: bool
    device: str


class ErrorResponse(BaseModel):
    detail: str
