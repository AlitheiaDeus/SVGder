"""Auto-rebuilding Gallery Server for Celmite Lab.

Run:
    .venv\\Scripts\\python.exe research/celmite_lab/serve.py --port 8767
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys
import threading

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

LAB_DIR = Path(__file__).resolve().parent
OUT_DIR = LAB_DIR / "outputs"
DEFAULT_IMG = LAB_DIR / "cel-shading_13.jpg"

if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import build_gallery
import celmite_phase1
import celmite_phase2
import celmite_phase3

app = FastAPI(title="Celmite Lab Gallery Server")
_LOCK = threading.Lock()
_LAST_CROP: tuple[int, int, int, int] | None = (487, 790, 73, 91)


def _rebuild(crop: tuple[int, int, int, int] | None = None) -> Path:
    with _LOCK:
        importlib.reload(celmite_phase1)
        importlib.reload(celmite_phase2)
        importlib.reload(celmite_phase3)
        importlib.reload(build_gallery)
        return build_gallery.build_gallery(DEFAULT_IMG, OUT_DIR, crop=crop)


@app.get("/", response_class=HTMLResponse)
def index(crop: str | None = None) -> str:
    global _LAST_CROP
    if crop:
        parts = [int(v.strip()) for v in crop.split(",")]
        if len(parts) == 4:
            _LAST_CROP = (parts[0], parts[1], parts[2], parts[3])
    gal_path = _rebuild(_LAST_CROP)
    return gal_path.read_text(encoding="utf-8")


@app.post("/api/rebuild")
def api_rebuild() -> dict:
    gal_path = _rebuild(_LAST_CROP)
    return {"ok": True, "path": str(gal_path)}


OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "gallery").mkdir(parents=True, exist_ok=True)
app.mount("/gallery", StaticFiles(directory=str(OUT_DIR / "gallery")), name="gallery")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
