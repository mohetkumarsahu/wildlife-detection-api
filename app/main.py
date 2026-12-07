
import uuid
from pathlib import Path
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.services.storage_service import initialize_storage
from app.services.model_loader import load_models
from app.services.registry_service import RegistryStore
from app.services.image_processor import process_wildlife_image
from app.services.video_processor import process_wildlife_video


BASE_DIR = Path(__file__).resolve().parents[1]
STORAGE_DIR = Path(__import__("os").getenv("WILDLIFE_STORAGE_DIR", str(BASE_DIR)))
UPLOAD_DIR = STORAGE_DIR / "uploads"
OUTPUT_DIR = STORAGE_DIR / "outputs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}

runtime_models = None
registry_store = None

app = FastAPI(
    title="Wildlife Detection and Re-Identification API",
    description="Wildlife detection, segmentation and DINOv2 re-identification.",
    version="1.0.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://wildlife-detection-frontend.vercel.app",
        "https://wildlife-detection-frontend-ovhzf9du5-mohet89089-1333s-projects.vercel.app",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount(
    "/outputs",
    StaticFiles(directory=str(OUTPUT_DIR)),
    name="outputs"
)
@app.on_event("startup")
def startup_event():
    global runtime_models, registry_store

    print("Initializing persistent storage...")
    initialize_storage()

    print("Loading wildlife models...")
    runtime_models = load_models()

    print("Loading animal registry...")
    registry_store = RegistryStore()

    print("Wildlife API ready.")


@app.get("/")
def home():
    return {
        "project": "Wildlife Detection and Re-Identification",
        "status": "running",
        "version": "1.0.0",
        "endpoints": [
            "/health",
            "/api/v1/detect/image",
            "/api/v1/detect/video",
            "/docs"
        ]
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "models_loaded": runtime_models is not None,
        "registry_loaded": registry_store is not None
    }


async def save_upload(file: UploadFile, allowed_extensions):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {extension}"
        )

    destination = UPLOAD_DIR / f"{uuid.uuid4().hex}{extension}"

    try:
        with open(destination, "wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
    finally:
        await file.close()

    return destination


@app.post("/api/v1/detect/image")
async def detect_image(file: UploadFile = File(...)):
    if runtime_models is None or registry_store is None:
        raise HTTPException(status_code=503, detail="Models are not ready.")

    image_path = await save_upload(file, IMAGE_EXTENSIONS)

    try:
        instances, report, output_path = await run_in_threadpool(
            process_wildlife_image,
            image_path,
            runtime_models,
            registry_store
        )

        return {
            "status": "success",
            "total_animals": len(instances),
            "report": report,
            "annotated_image_url": f"/outputs/{Path(output_path).name}"
        }

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.post("/api/v1/detect/video")
async def detect_video(file: UploadFile = File(...)):
    if runtime_models is None or registry_store is None:
        raise HTTPException(status_code=503, detail="Models are not ready.")

    video_path = await save_upload(file, VIDEO_EXTENSIONS)

    try:
        report, output_path = await run_in_threadpool(
            process_wildlife_video,
            video_path,
            runtime_models,
            registry_store
        )

        return {
            "status": "success",
            "report": report,
            "annotated_video_url": f"/outputs/{Path(output_path).name}"
        }

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


app.mount(
    "/outputs",
    StaticFiles(directory=str(OUTPUT_DIR)),
    name="outputs"
)
