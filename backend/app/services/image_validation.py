"""Upload validation: real file type (not the extension / Content-Type), size and dimensions."""
import io

import numpy as np
from PIL import Image, UnidentifiedImageError

from app import config
from app.pipeline.preprocessing import decode_image

ALLOWED_FORMATS = {"JPEG", "PNG"}


class ImageValidationError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def validate_and_decode(data: bytes) -> np.ndarray:
    """Returns the image as a BGR array or raises ImageValidationError with an HTTP status code."""
    if not data:
        raise ImageValidationError(400, "Przesłany plik jest pusty.")
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise ImageValidationError(413, f"Plik jest za duży (limit {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")

    # Pillow reads only the header here - cheap, and lets us reject huge images before decoding them.
    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt, (width, height) = img.format, img.size
    except (UnidentifiedImageError, OSError):
        raise ImageValidationError(415, "Nieobsługiwany format pliku. Dozwolone: JPG, JPEG, PNG.")

    if fmt not in ALLOWED_FORMATS:
        raise ImageValidationError(415, f"Nieobsługiwany format obrazu ({fmt}). Dozwolone: JPG, JPEG, PNG.")
    if min(width, height) < config.MIN_IMAGE_SIDE:
        raise ImageValidationError(422, f"Obraz jest za mały ({width}x{height}); minimum to {config.MIN_IMAGE_SIDE} px.")
    if max(width, height) > config.MAX_IMAGE_SIDE:
        raise ImageValidationError(422, f"Obraz jest za duży ({width}x{height}); maksimum to {config.MAX_IMAGE_SIDE} px na bok.")
    if width * height > config.MAX_IMAGE_PIXELS:
        raise ImageValidationError(
            422, f"Obraz ma za dużo pikseli ({width}x{height}); maksimum to {config.MAX_IMAGE_PIXELS // 1_000_000} Mpx."
        )

    try:
        return decode_image(data)
    except ValueError:
        raise ImageValidationError(400, "Nie udało się odczytać obrazu (plik może być uszkodzony).")
