"""FastAPI application. Run locally from the `backend` folder:

    uvicorn app.main:app --reload

Swagger UI: http://127.0.0.1:8000/docs
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import config
from app.api import router
from app.pipeline import GlaucomaPipeline
from app.schemas.analysis import DISCLAIMER
from app.services import AnalysisService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Models are loaded once per process (container), not per request.
    # On Modal they are already loaded in the container's @modal.enter() hook - don't load twice.
    if getattr(app.state, "analysis_service", None) is None:
        logger.info("Loading models...")
        app.state.analysis_service = AnalysisService(GlaucomaPipeline())
        logger.info("Models loaded on %s", app.state.analysis_service.device)
    yield
    app.state.analysis_service = None


app = FastAPI(
    title="Glaucoma AI API",
    version="0.2.0",
    description=f"Analiza zdjęć dna oka pod kątem jaskry.\n\n**{DISCLAIMER}**",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_origin_regex=config.CORS_ORIGIN_REGEX,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.include_router(router)
