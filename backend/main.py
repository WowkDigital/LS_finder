"""
FastAPI server for LS Finder.

Run from the ls-finder/ root:
    uvicorn backend.main:app --reload --port 8000
"""

import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
import database as db
from pipeline import EmbeddingPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

pipeline = EmbeddingPipeline()


@dataclass
class IndexState:
    status: str = "idle"          # idle | running | done | error
    progress: float = 0.0
    current_file: str = ""
    indexed: int = 0
    total: int = 0
    error: str = ""
    task_id: str = ""


index_state = IndexState()


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(title="LS Finder", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    config.THUMBS_DIR.mkdir(parents=True, exist_ok=True)
    config.REFERENCES_DIR.mkdir(parents=True, exist_ok=True)
    db.init_db()
    logger.info("Database initialised.")
    logger.info("Loading models — this may take a minute…")
    pipeline.load_models()
    logger.info("Startup complete.")


# ---------------------------------------------------------------------------
# Serve frontend
# ---------------------------------------------------------------------------

FRONTEND_DIR = config.BASE_DIR / "frontend"


@app.get("/")
async def serve_frontend():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(str(index_path))


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class IndexRequest(BaseModel):
    collection_path: str
    reindex: bool = False


class ReindexRefsResponse(BaseModel):
    status: str
    ref_count: int


# ---------------------------------------------------------------------------
# Background indexing helpers
# ---------------------------------------------------------------------------

def _run_index_collection(collection_path: str, reindex: bool, task_id: str):
    global index_state
    index_state.status = "running"
    index_state.task_id = task_id
    index_state.indexed = 0
    index_state.progress = 0.0
    index_state.error = ""

    def progress_cb(current: int, total: int, current_file: str):
        index_state.total = total
        index_state.indexed = current
        index_state.current_file = current_file
        index_state.progress = current / total if total > 0 else 0.0

    try:
        from indexer import index_collection
        result = index_collection(collection_path, progress_callback=progress_cb, reindex=reindex)
        index_state.status = "done"
        index_state.indexed = result["indexed"]
        index_state.progress = 1.0
    except Exception as exc:
        logger.exception("Indexing failed")
        index_state.status = "error"
        index_state.error = str(exc)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/index")
async def start_index(request: IndexRequest, background_tasks: BackgroundTasks):
    global index_state
    if index_state.status == "running":
        return JSONResponse({"status": "already_running", "task_id": index_state.task_id})
    task_id = str(uuid.uuid4())
    background_tasks.add_task(
        _run_index_collection, request.collection_path, request.reindex, task_id
    )
    return {"status": "started", "task_id": task_id}


@app.get("/api/index/status")
async def index_status():
    return {
        "status": index_state.status,
        "progress": index_state.progress,
        "current_file": index_state.current_file,
        "indexed": index_state.indexed,
        "total": index_state.total,
        "error": index_state.error,
    }


@app.post("/api/references/reindex")
async def reindex_references():
    if pipeline.clip_model is None:
        raise HTTPException(status_code=503, detail="Models not loaded yet, please wait.")
    from indexer import index_references
    try:
        result = index_references()
    except Exception as exc:
        logger.exception("Reference reindex failed")
        raise HTTPException(status_code=500, detail=str(exc))
    return {"status": "ok", "ref_count": result["ref_count"]}


@app.get("/api/search")
async def search(q: str = "", top: int = 50, threshold: float = 0.55):
    if pipeline.clip_model is None:
        raise HTTPException(status_code=503, detail="Models not loaded yet.")

    centroid_data = db.load_centroid()
    if centroid_data is None:
        return JSONResponse(
            status_code=200,
            content={
                "error": "no_centroid",
                "message": "Add reference images to references/ folder and reindex",
            },
        )

    import numpy as np

    clip_centroid = centroid_data["clip_centroid"]
    dino_centroid = centroid_data["dino_centroid"]

    images = db.get_all_images()
    if not images:
        return {"results": [], "total": 0, "query_time_ms": 0}

    t0 = time.perf_counter()
    results = pipeline.rank_images(
        images,
        clip_centroid,
        dino_centroid,
        text_query=q if q.strip() else None,
        top_n=top,
        threshold=threshold,
    )
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    # Build thumb_url from id
    for r in results:
        r["thumb_url"] = f"/api/thumb/{r['id']}"

    return {"results": results, "total": len(results), "query_time_ms": elapsed_ms}


@app.get("/api/thumb/{image_id}")
async def serve_thumb(image_id: int):
    with db._connect() as conn:
        row = conn.execute(
            "SELECT thumb_path FROM images WHERE id=?", (image_id,)
        ).fetchone()
    if row is None or row["thumb_path"] is None:
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    thumb = Path(row["thumb_path"])
    if not thumb.exists():
        raise HTTPException(status_code=404, detail="Thumbnail file missing")
    return FileResponse(str(thumb), media_type="image/jpeg")


@app.get("/api/image/{image_id}/original")
async def serve_original(image_id: int):
    with db._connect() as conn:
        row = conn.execute(
            "SELECT path FROM images WHERE id=?", (image_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Image not found")
    orig = Path(row["path"])
    if not orig.exists():
        raise HTTPException(status_code=404, detail="Original file missing from disk")
    return FileResponse(str(orig))


@app.get("/api/stats")
async def stats():
    s = db.get_stats()
    centroid = db.load_centroid()
    return {
        "images": s["images_count"],
        "indexed": s["indexed_count"],
        "refs": s["refs_count"],
        "centroid_ready": centroid is not None,
        "centroid_ref_count": centroid["ref_count"] if centroid else 0,
    }
