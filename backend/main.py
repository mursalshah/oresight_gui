from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from oresight_pipeline import OreSightPipeline

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")

STATE = {"imagery_filename": None, "geodata_filename": None}

# ---- SET THESE 2 CORRECTLY ----
MODEL_PATH = MODEL_DIR / "best_model_7band.pth"  # your actual filename
NUM_CHANNELS = 6  # your pipeline/model expects 6-band imagery

pipeline = None


@app.get("/health")
def health():
    return {"ok": True, "pipeline_loaded": pipeline is not None}


@app.on_event("startup")
def startup():
    global pipeline
    try:
        pipeline = OreSightPipeline(
            model_path=MODEL_PATH,
            num_channels=NUM_CHANNELS,
            tile_size=128,
            overlap=16,
            device="cpu",
        )
        print("✅ Pipeline loaded.")
    except Exception as e:
        print("❌ Pipeline load error:", e)
        pipeline = None


@app.post("/upload/imagery")
async def upload_imagery(file: UploadFile = File(...)):
    dest = UPLOAD_DIR / file.filename
    dest.write_bytes(await file.read())
    STATE["imagery_filename"] = file.filename
    return {"filename": file.filename}


@app.post("/upload/geodata")
async def upload_geodata(file: UploadFile = File(...)):
    dest = UPLOAD_DIR / file.filename
    dest.write_bytes(await file.read())
    STATE["geodata_filename"] = file.filename
    return {"filename": file.filename}


@app.post("/run")
def run_analysis(
    confidence: float = Form(...),
    tile_size: str = Form(...),
):
    if pipeline is None:
        return JSONResponse(
            {"error": "Pipeline/model not loaded. Check backend logs."},
            status_code=500,
        )

    if not STATE["imagery_filename"]:
        return JSONResponse({"error": "No imagery uploaded."}, status_code=400)

    img_path = UPLOAD_DIR / STATE["imagery_filename"]
    if not img_path.exists():
        return JSONResponse({"error": "Uploaded imagery file not found."}, status_code=400)

    # parse "128 x 128"
    try:
        ts = int(tile_size.split("x")[0].strip())
    except Exception:
        ts = 128

    # Update tiling
    pipeline.tile_size = ts
    pipeline.overlap = 16
    pipeline.stride = pipeline.tile_size - pipeline.overlap

    # clear outputs
    for p in OUTPUT_DIR.glob("*"):
        try:
            p.unlink()
        except Exception:
            pass

    # IMPORTANT: new pipeline does NOT accept save_overlay anymore
    stats = pipeline.process_full_image(
        image_path=img_path,
        output_dir=OUTPUT_DIR,
        threshold=float(confidence),
    )

    return {
        "tiles": stats.total_tiles,
        "targets": stats.mineral_pixels,
        "elapsed_sec": stats.elapsed_sec,
        "overlay_url": "/outputs/overlay.png",
        "heatmap_url": "/outputs/prob_heatmap.png",
        "mask_url": "/outputs/mask.png",
        "rgb_preview_url": "/outputs/rgb_preview.png",
        "stats_url": "/outputs/stats.json",
    }


@app.get("/export")
def export_results():
    stats_file = OUTPUT_DIR / "stats.json"
    if not stats_file.exists():
        return JSONResponse({"error": "No results yet. Run analysis first."}, status_code=400)
    return PlainTextResponse(stats_file.read_text(), media_type="application/json")