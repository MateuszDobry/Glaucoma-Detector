"""Pydantic models of the REST API responses (shown in Swagger UI and used by the frontend types)."""
from typing import Literal

from pydantic import BaseModel, Field

DISCLAIMER = (
    "Eksperymentalny demonstrator AI. Wynik nie stanowi diagnozy medycznej "
    "i nie może zastąpić badania okulistycznego."
)

ImageMime = Literal["image/jpeg", "image/png"]


class Stage1Probabilities(BaseModel):
    normal: float = Field(..., ge=0, le=1)
    glaucoma: float = Field(..., ge=0, le=1)


class CommitteeVote(BaseModel):
    name: str = Field(..., description="swin_tiny / convnext_tiny / efficientnet_b0")
    display_name: str
    weight: float = Field(..., description="Soft-voting weight")
    advanced: float = Field(..., ge=0, le=1, description="P(Advanced) of this model")


class Stage2Probabilities(BaseModel):
    early: float = Field(..., ge=0, le=1, description="1 - advanced")
    advanced: float = Field(..., ge=0, le=1, description="Weighted soft-voting P(Advanced) of the committee")
    threshold: float = Field(..., description="advanced >= threshold -> Advanced (when stage 1 = Glaucoma)")
    members: list[CommitteeVote]


class Probabilities(BaseModel):
    stage1: Stage1Probabilities = Field(..., description="Screening: Normal / Glaucoma (EfficientNet-B0)")
    stage2: Stage2Probabilities = Field(
        ..., description="Grading committee: Early / Advanced. Always computed; decides only when stage 1 = Glaucoma"
    )


class RoiBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class ImageFormats(BaseModel):
    original: ImageMime
    roi: ImageMime
    vessels: ImageMime
    disc_cup: ImageMime
    gradcam: ImageMime
    xai: ImageMime
    committee: ImageMime


class XaiImages(BaseModel):
    """Committee-fused heat maps on the ROI."""

    gradcam: str
    gradcam_pp: str
    eigencam: str
    input_grad: str


class ResultImages(BaseModel):
    """Base64-encoded images; the MIME type of each one is given in `formats`
    (use as `data:<mime>;base64,<value>`)."""

    formats: ImageFormats
    original: str = Field(..., description="Uploaded photo with the YOLO ROI box (max 1024 px per side)")
    roi: str = Field(..., description="Cropped optic disc region used by the models")
    vessels: str = Field(..., description="Vessel mask of the full photo (U-Net, max 1024 px per side)")
    disc_cup: str = Field(..., description="Optic disc (green) and cup (blue) overlay on the ROI (UNet++)")
    gradcam: str = Field(..., description="Committee Grad-CAM++ projected onto the full photo (max 1024 px per side)")
    xai: XaiImages
    committee: dict[str, str] = Field(..., description="Grad-CAM++ of every committee member on the ROI")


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
    xai_target: Literal["early", "advanced"] = Field(
        ..., description="Stage-2 class explained by the heat maps (Early also for a Normal result, as in the notebook)"
    )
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
