"""Sudoku-from-a-photo web service.

    uvicorn app.main:app --reload

Endpoints
    GET  /                 upload page
    GET  /health           liveness + model check
    POST /api/solve-image  multipart file field "file" -> detected grid + solution
    POST /api/solve-grid   JSON {"grid": 9x9 ints}      -> solution (for corrected digits)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sudoku import pipeline, vision

MAX_UPLOAD_BYTES = int(os.environ.get("SUDOKU_MAX_UPLOAD_MB", "8")) * 1024 * 1024
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Sudoku from a photo", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


Row = Annotated[List[int], Field(min_length=9, max_length=9)]


class GridIn(BaseModel):
    grid: Annotated[List[Row], Field(min_length=9, max_length=9, description="9x9 grid, 0 for empty cells")]


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html", media_type="text/html")


@app.get("/health")
def health():
    try:
        pipeline.get_classifier()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {"status": "ok"}


async def _read_limited(file: UploadFile) -> bytes:
    """Read the upload, refusing anything over the size limit without buffering it all."""
    chunks, size = [], 0
    while True:
        chunk = await file.read(256 * 1024)
        if not chunk:
            break
        size += len(chunk)
        if size > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"File too large (max {MAX_UPLOAD_BYTES // 2**20} MB).")
        chunks.append(chunk)
    return b"".join(chunks)


@app.post("/api/solve-image")
async def solve_image(file: UploadFile = File(...)):
    data = await _read_limited(file)
    try:
        return await run_in_threadpool(pipeline.solve_image, data)
    except vision.ImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except vision.BoardNotFound as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except FileNotFoundError as exc:  # model weights missing
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/api/solve-grid")
async def solve_grid(body: GridIn):
    return await run_in_threadpool(pipeline.solve_grid, body.grid)
