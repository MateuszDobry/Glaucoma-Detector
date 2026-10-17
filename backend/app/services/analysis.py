"""Runs the pipeline for API requests and builds the response object."""
import threading
import time

import numpy as np

from app.pipeline import GlaucomaPipeline
from app.schemas import AnalysisResponse


class AnalysisService:
    def __init__(self, pipeline: GlaucomaPipeline):
        self.pipeline = pipeline
        # One analysis at a time: Grad-CAM attaches hooks to the shared models,
        # and the deployment runs a single GPU container anyway.
        self._lock = threading.Lock()

    @property
    def device(self) -> str:
        return str(self.pipeline.models.device)

    def analyze(self, raw_bgr: np.ndarray, include_images: bool = True) -> AnalysisResponse:
        with self._lock:
            start = time.perf_counter()
            result = self.pipeline.run(raw_bgr)
            data = result.to_dict(include_images=include_images)
            elapsed_ms = round((time.perf_counter() - start) * 1000)

        height, width = raw_bgr.shape[:2]
        data["analysis"] = {
            "processing_time_ms": elapsed_ms,
            "image_width": width,
            "image_height": height,
            "roi_detected": result.yolo_box is not None,
            "device": self.device,
        }
        return AnalysisResponse.model_validate(data)
