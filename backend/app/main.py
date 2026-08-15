import asyncio
import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

load_dotenv()

from app.routes.analysis import router as analysis_router
from app.routes.transcription import router as transcription_router
from app.services.whisper_service import whisper_service

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _load_whisper_model() -> None:
    _ = whisper_service.model
    logger.info("Whisper model loaded and ready.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading Whisper model in background (first run may download ~500 MB)...")
    asyncio.create_task(asyncio.to_thread(_load_whisper_model))
    yield


app = FastAPI(
    title="AI Citizen Call Intelligence Platform API",
    description="Multilingual Speech-to-Text and AI Complaint Analysis API.",
    lifespan=lifespan,
)

app.include_router(transcription_router)
app.include_router(analysis_router)


@app.get("/")
def home():
    return {"message": "Multilingual STT API is running"}


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logging.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Please try again later."},
    )
