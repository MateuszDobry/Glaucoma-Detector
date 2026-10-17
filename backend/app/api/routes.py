"""HTTP endpoints: GET /health, POST /analyze."""
import asyncio
import logging

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from app import config
from app.schemas import AnalysisResponse, ErrorResponse, HealthResponse
from app.services import AnalysisService, ImageValidationError, validate_and_decode

logger = logging.getLogger(__name__)
router = APIRouter()


def get_analysis_service(request: Request) -> AnalysisService:
    service = getattr(request.app.state, "analysis_service", None)
    if service is None:
        raise HTTPException(503, "Modele nie są jeszcze załadowane.")
    return service


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(request: Request) -> HealthResponse:
    service = getattr(request.app.state, "analysis_service", None)
    return HealthResponse(
        status="ok",
        models_loaded=service is not None,
        device=service.device if service else "unknown",
    )


@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    tags=["analysis"],
    summary="Analiza zdjęcia dna oka",
    responses={
        400: {"model": ErrorResponse, "description": "Pusty lub uszkodzony plik"},
        413: {"model": ErrorResponse, "description": "Plik większy niż 10 MB"},
        415: {"model": ErrorResponse, "description": "Format inny niż JPG/PNG"},
        422: {"model": ErrorResponse, "description": "Niepoprawne wymiary obrazu lub brak pliku"},
        500: {"model": ErrorResponse, "description": "Błąd inferencji"},
        503: {"model": ErrorResponse, "description": "Modele niezaładowane"},
        504: {"model": ErrorResponse, "description": "Przekroczono limit czasu analizy"},
    },
)
async def analyze(
    file: UploadFile = File(..., description="Zdjęcie dna oka (JPG, JPEG lub PNG, maks. 10 MB)"),
    include_images: bool = Query(True, description="Dołącz obrazy wynikowe (base64 PNG)"),
    service: AnalysisService = Depends(get_analysis_service),
) -> AnalysisResponse:
    try:
        data = await file.read(config.MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()  # removes the temporary upload file

    try:
        raw_bgr = validate_and_decode(data)
    except ImageValidationError as e:
        raise HTTPException(e.status_code, e.detail)

    try:
        return await asyncio.wait_for(
            run_in_threadpool(service.analyze, raw_bgr, include_images),
            timeout=config.ANALYSIS_TIMEOUT_S,
        )
    except asyncio.TimeoutError:
        raise HTTPException(504, "Przekroczono limit czasu analizy.")
    except Exception:
        # Log the traceback only - never the uploaded image.
        logger.exception("Inference failed")
        raise HTTPException(500, "Analiza nie powiodła się z powodu błędu serwera.")
