"""FastAPI server for the interactive SVGder Studio."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import time
import zipfile

import cv2
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import uvicorn

from svgder.engines.blobs import BlobOptions, vectorize_blobs
from svgder.engines.canny import CannyOptions, vectorize_canny
from svgder.engines.celmite import CelmiteOptions, preview_celmite, vectorize_celmite
from svgder.engines.floodfill import FloodFillOptions, preview_floodfill, vectorize_floodfill
from svgder.engines.gremlin import GremlinOptions, preview_gremlin, vectorize_gremlin
from svgder.engines.lowpoly import LowPolyOptions, vectorize_lowpoly
from svgder.engines.stringart import StringArtOptions, vectorize_stringart
from svgder.engines.tesselisk import TesseliskOptions, preview_tesselisk, vectorize_tesselisk
from svgder.engines.unlimited_svg import (
    UnlimitedSVGOptions,
    is_unlimited_svg_available,
    stream_unlimited_svg,
    vectorize_unlimited_svg,
)
from svgder.layers import LayerSpec, SUPPORTED_LAYER_MODES, vectorize_layers
from svgder.segmenter import get_session_store, is_sam_available

STATIC_DIR = Path(__file__).parent / "static"
WORKSPACE_ROOT = Path.cwd()

app = FastAPI(title="SVGder Studio")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _decode_image_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or unsupported image file.")
    # Guard max dimension at 1600px for responsive web preview
    h, w = img.shape[:2]
    max_dim = max(h, w)
    if max_dim > 1600:
        scale = 1600.0 / max_dim
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


_FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <defs>
    <linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#ff6fb5"/>
      <stop offset="100%" stop-color="#8be9fd"/>
    </linearGradient>
  </defs>
  <rect width="64" height="64" rx="14" fill="#130f1a"/>
  <rect x="12" y="14" width="8" height="8" rx="1.5" fill="#ff6fb5" opacity="0.9"/>
  <rect x="22" y="14" width="8" height="8" rx="1.5" fill="#ff6fb5" opacity="0.55"/>
  <rect x="12" y="24" width="8" height="8" rx="1.5" fill="#ff6fb5" opacity="0.55"/>
  <path d="M 16 48 C 20 22, 44 42, 48 16" fill="none" stroke="url(#g)" stroke-width="4.5" stroke-linecap="round"/>
  <circle cx="16" cy="48" r="4" fill="#ff6fb5"/>
  <circle cx="48" cy="16" r="4" fill="#8be9fd"/>
  <rect x="44" y="42" width="7" height="7" rx="1.5" fill="#8be9fd" opacity="0.85"/>
</svg>"""


@app.get("/favicon.ico")
def favicon() -> HTMLResponse:
    return HTMLResponse(_FAVICON_SVG, media_type="image/svg+xml")


@app.get("/api/sample")
def get_sample() -> FileResponse:
    sample = WORKSPACE_ROOT / "Ramapillar.jpeg"
    if not sample.exists():
        raise HTTPException(status_code=404, detail="Ramapillar.jpeg not found in workspace.")
    return FileResponse(sample, media_type="image/jpeg")


def _prepare_work_image(
    raw_bytes: bytes | None,
    use_sample: bool,
    mask_png_b64: str,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Load input image and apply optional foreground mask for non-mask-aware engines."""
    if raw_bytes is not None:
        img = _decode_image_bytes(raw_bytes)
    elif use_sample:
        sample = WORKSPACE_ROOT / "Ramapillar.jpeg"
        if not sample.exists():
            raise HTTPException(status_code=404, detail="Ramapillar.jpeg not found.")
        img = cv2.imread(str(sample), cv2.IMREAD_COLOR)
    else:
        raise HTTPException(status_code=400, detail="Provide an image file or set use_sample=true.")

    fg_mask_bool: np.ndarray | None = None
    work_img = img
    if mask_png_b64.strip():
        raw_mask = base64.b64decode(mask_png_b64.strip())
        arr = np.frombuffer(raw_mask, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if decoded is None:
            raise HTTPException(status_code=400, detail="Invalid mask_png_b64.")
        h, w = img.shape[:2]
        if decoded.shape != (h, w):
            decoded = cv2.resize(decoded, (w, h), interpolation=cv2.INTER_NEAREST)
        fg_mask_bool = decoded > 0
        if mode not in ("gremlin", "floodfill", "tesselisk", "celmite"):
            work_img = np.full_like(img, 255)
            work_img[fg_mask_bool] = img[fg_mask_bool]
    return img, work_img, fg_mask_bool


@app.post("/api/vectorize")
async def api_vectorize(
    file: UploadFile | None = File(default=None),
    use_sample: bool = Form(default=False),
    mode: str = Form(default="gremlin"),
    colors: int = Form(default=24),
    tolerance: float = Form(default=0.85),
    background: str = Form(default="auto"),
    ink_on_top: bool = Form(default=True),
    canny_style: str = Form(default="ink"),
    stroke_width: float = Form(default=2.0),
    sigma: float = Form(default=0.33),
    n_blobs: int = Form(default=220),
    soft_gaussian: bool = Form(default=True),
    poly_points: int = Form(default=800),
    wireframe: bool = Form(default=False),
    flood_color_tol: float = Form(default=18.0),
    flood_edge_sens: float = Form(default=28.0),
    flood_min_area: float = Form(default=20.0),
    flood_max_stroke: float = Form(default=12.0),
    flood_detect_strokes: bool = Form(default=True),
    string_lines: int = Form(default=1200),
    string_pins: int = Form(default=360),
    string_ring_scale: float = Form(default=3.0),
    string_color: str = Form(default="color"),
    string_crop: str = Form(default="rect"),
    string_opacity: float = Form(default=0.30),
    tesselisk_merge_de: float = Form(default=4.5),
    tesselisk_rgf_sigma: float = Form(default=0.75),
    tesselisk_bridge_radius: int = Form(default=4),
    tesselisk_residual_passes: int = Form(default=1),
    tesselisk_residual_de: float = Form(default=8.5),
    tesselisk_cutout: bool = Form(default=False),
    celmite_l_weight: float = Form(default=0.55),
    celmite_merge_de: float = Form(default=4.5),
    celmite_track: str = Form(default="bbox"),
    celmite_infect_px: int = Form(default=2),
    max_new_tokens: int = Form(default=8192),
    mask_png_b64: str = Form(default=""),
) -> JSONResponse:
    raw = await file.read() if file is not None else None
    img, work_img, fg_mask_bool = _prepare_work_image(raw, use_sample, mask_png_b64, mode)

    t0 = time.perf_counter()
    if mode == "gremlin":
        svg, stats = vectorize_gremlin(
            img,
            GremlinOptions(
                colors=max(2, min(48, colors)),
                tolerance=max(0.2, min(5.0, tolerance)),
                background="transparent" if fg_mask_bool is not None else background,  # type: ignore[arg-type]
                ink_on_top=ink_on_top,
            ),
            fg_mask=fg_mask_bool,
        )
    elif mode == "canny":
        svg, stats = vectorize_canny(
            work_img,
            CannyOptions(
                sigma=max(0.05, min(0.9, sigma)),
                tolerance=max(0.2, min(5.0, tolerance)),
                stroke_width=max(0.5, min(10.0, stroke_width)),
                style=canny_style,  # type: ignore[arg-type]
            ),
        )
    elif mode == "blobs":
        svg, stats = vectorize_blobs(
            work_img,
            BlobOptions(
                n_blobs=max(20, min(600, n_blobs)),
                soft_gaussian=soft_gaussian,
            ),
        )
    elif mode == "lowpoly":
        svg, stats = vectorize_lowpoly(
            work_img,
            LowPolyOptions(
                points=max(80, min(3000, poly_points)),
                wireframe=wireframe,
            ),
        )
    elif mode == "floodfill":
        svg, stats = vectorize_floodfill(
            img,
            FloodFillOptions(
                color_tolerance=max(3.0, min(60.0, flood_color_tol)),
                edge_sensitivity=max(0.0, min(80.0, flood_edge_sens)),
                tolerance=max(0.2, min(5.0, tolerance)),
                min_area=max(4.0, min(500.0, flood_min_area)),
                max_stroke_width=max(2.0, min(30.0, flood_max_stroke)),
                detect_strokes=flood_detect_strokes,
            ),
            fg_mask=fg_mask_bool,
        )
    elif mode == "stringart":
        svg, stats = vectorize_stringart(
            work_img,
            StringArtOptions(
                lines=max(50, min(5000, string_lines)),
                pins=max(36, min(1080, string_pins)),
                ring_scale=max(1.0, min(6.0, string_ring_scale)),
                color_mode=string_color if string_color in ("color", "mono", "cmyk") else "color",  # type: ignore[arg-type]
                crop=string_crop if string_crop in ("rect", "circle") else "rect",  # type: ignore[arg-type]
                line_opacity=max(0.05, min(1.0, string_opacity)),
            ),
        )
    elif mode == "tesselisk":
        svg, stats = vectorize_tesselisk(
            img,
            TesseliskOptions(
                merge_delta_e=max(1.0, min(20.0, tesselisk_merge_de)),
                rgf_sigma=max(0.3, min(3.0, tesselisk_rgf_sigma)),
                bridge_radius=max(0, min(24, tesselisk_bridge_radius)),
                residual_passes=max(0, min(5, tesselisk_residual_passes)),
                residual_delta_e=max(1.5, min(20.0, tesselisk_residual_de)),
                tolerance=max(0.2, min(5.0, tolerance)),
                background="transparent" if fg_mask_bool is not None else background,  # type: ignore[arg-type]
                ink_on_top=ink_on_top,
                cutout=tesselisk_cutout,
            ),
            fg_mask=fg_mask_bool,
        )
    elif mode == "celmite":
        svg, stats = vectorize_celmite(
            img,
            CelmiteOptions(
                l_weight=max(0.2, min(1.5, celmite_l_weight)),
                narrow_merge_de=max(1.5, min(12.0, celmite_merge_de)),
                track=celmite_track if celmite_track in ("bbox", "volume") else "bbox",  # type: ignore[arg-type]
                infect_px=max(0, min(6, celmite_infect_px)),
                tolerance=max(0.2, min(5.0, tolerance)),
                background="transparent" if fg_mask_bool is not None else background,  # type: ignore[arg-type]
            ),
            fg_mask=fg_mask_bool,
        )
    elif mode == "unlimited_svg":
        try:
            svg, stats = vectorize_unlimited_svg(
                work_img,
                UnlimitedSVGOptions(
                    max_new_tokens=max(512, min(32768, max_new_tokens)),
                ),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}")

    stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000)
    stats["bytes"] = len(svg.encode("utf-8"))
    return JSONResponse({"svg": svg, "stats": stats})


@app.post("/api/vectorize/stream")
async def api_vectorize_stream(
    file: UploadFile | None = File(default=None),
    use_sample: bool = Form(default=False),
    mode: str = Form(default="unlimited_svg"),
    max_new_tokens: int = Form(default=8192),
    mask_png_b64: str = Form(default=""),
) -> StreamingResponse:
    if mode != "unlimited_svg":
        raise HTTPException(status_code=400, detail="Streaming is only supported for unlimited_svg mode.")

    raw = await file.read() if file is not None else None
    _, work_img, _ = _prepare_work_image(raw, use_sample, mask_png_b64, mode)
    opts = UnlimitedSVGOptions(max_new_tokens=max(512, min(32768, max_new_tokens)))

    def _event_stream():
        t0 = time.perf_counter()
        try:
            for event in stream_unlimited_svg(work_img, opts):
                if event["type"] == "done":
                    stats = event["stats"]
                    stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000)
                    stats["bytes"] = len(event["svg"].encode("utf-8"))
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:  # noqa: BLE001
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/segment/auto")
def api_segment_auto(payload: dict = Body(...)) -> JSONResponse:
    session_id = str(payload.get("session_id", ""))
    detail = int(payload.get("detail", 5))
    auto_tune = bool(payload.get("auto_tune", False))
    threshold = float(payload.get("threshold", 0.25))
    punch_bg = bool(payload.get("punch_bg", True))
    if not session_id:
        raise HTTPException(status_code=400, detail="Missing session_id.")

    try:
        chosen_detail, segs = get_session_store().auto_segment(
            session_id,
            detail=detail,
            auto_tune=auto_tune,
            threshold=threshold,
            punch_bg=punch_bg,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    encoded = []
    for s in segs:
        ok, buf = cv2.imencode(".png", s["mask"])
        if not ok:
            continue
        encoded.append({
            "id": s["id"],
            "name": s.get("name", s["id"]),
            "mask_png_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
            "area_px": s["area_px"],
            "bbox": s["bbox"],
        })

    sess = get_session_store().get_session(session_id)
    tuned_d, tuned_thresh, tuned_bg = (
        sess.last_auto_params
        if (sess is not None and sess.last_auto_params is not None)
        else (chosen_detail, threshold, punch_bg)
    )
    return JSONResponse({
        "detail": tuned_d,
        "threshold": tuned_thresh,
        "punch_bg": tuned_bg,
        "segments": encoded,
    })


@app.post("/api/vectorize-layers-zip")
def api_vectorize_layers_zip(payload: dict = Body(...)) -> Response:
    session_id = str(payload.get("session_id", ""))
    mode = str(payload.get("mode", "gremlin"))
    include_remainder = bool(payload.get("include_remainder", False))
    raw_layers = payload.get("layers") or []
    opts_in = payload.get("options") or {}

    if mode not in SUPPORTED_LAYER_MODES:
        raise HTTPException(status_code=400, detail=f"Unsupported layer mode: {mode}")
    sess = get_session_store().get_session(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Segment session not found or expired.")

    h, w = sess.orig_size
    specs: list[LayerSpec] = []
    for item in raw_layers:
        b64 = item.get("mask_png_b64", "")
        if not b64:
            continue
        arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if decoded is None:
            continue
        if decoded.shape != (h, w):
            decoded = cv2.resize(decoded, (w, h), interpolation=cv2.INTER_NEAREST)
        specs.append(LayerSpec(id=item.get("id"), name=str(item.get("name") or "layer"), mask=decoded > 0))

    if not specs:
        raise HTTPException(status_code=400, detail="Provide at least one non-empty layer mask.")

    gremlin_opts = GremlinOptions(
        colors=max(2, min(48, int(opts_in.get("colors", 24)))),
        tolerance=max(0.2, min(5.0, float(opts_in.get("tolerance", 0.85)))),
        background="transparent",
        ink_on_top=bool(opts_in.get("ink_on_top", True)),
    )
    flood_opts = FloodFillOptions(
        color_tolerance=max(3.0, min(60.0, float(opts_in.get("flood_color_tol", 18.0)))),
        edge_sensitivity=max(0.0, min(80.0, float(opts_in.get("flood_edge_sens", 28.0)))),
        tolerance=max(0.2, min(5.0, float(opts_in.get("tolerance", 0.85)))),
        min_area=max(4.0, min(500.0, float(opts_in.get("flood_min_area", 20.0)))),
        max_stroke_width=max(2.0, min(30.0, float(opts_in.get("flood_max_stroke", 12.0)))),
        detect_strokes=bool(opts_in.get("flood_detect_strokes", True)),
    )
    tesselisk_opts = TesseliskOptions(
        merge_delta_e=max(1.0, min(20.0, float(opts_in.get("tesselisk_merge_de", 4.5)))),
        rgf_sigma=max(0.3, min(3.0, float(opts_in.get("tesselisk_rgf_sigma", 0.75)))),
        bridge_radius=max(0, min(24, int(opts_in.get("tesselisk_bridge_radius", 4)))),
        residual_passes=max(0, min(5, int(opts_in.get("tesselisk_residual_passes", 1)))),
        residual_delta_e=max(1.5, min(20.0, float(opts_in.get("tesselisk_residual_de", 8.5)))),
        tolerance=max(0.2, min(5.0, float(opts_in.get("tolerance", 0.85)))),
        background="transparent",
        ink_on_top=bool(opts_in.get("ink_on_top", True)),
        cutout=bool(opts_in.get("tesselisk_cutout", False)),
    )
    celmite_opts = CelmiteOptions(
        l_weight=max(0.2, min(1.5, float(opts_in.get("celmite_l_weight", 0.55)))),
        narrow_merge_de=max(1.5, min(12.0, float(opts_in.get("celmite_merge_de", 4.5)))),
        track=opts_in.get("celmite_track", "bbox") if opts_in.get("celmite_track", "bbox") in ("bbox", "volume") else "bbox",
        infect_px=max(0, min(6, int(opts_in.get("celmite_infect_px", 2)))),
        tolerance=max(0.2, min(5.0, float(opts_in.get("tolerance", 0.85)))),
        background="transparent",
    )

    combined_svg, combined_stats = vectorize_layers(
        sess.image_bgr,
        specs,
        mode=mode,
        gremlin_options=gremlin_opts,
        floodfill_options=flood_opts,
        tesselisk_options=tesselisk_opts,
        celmite_options=celmite_opts,
        include_remainder=include_remainder,
    )

    zip_buf = io.BytesIO()
    manifest_layers: list[dict] = []
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("combined.svg", combined_svg)
        for spec in specs:
            single_svg, single_stats = vectorize_layers(
                sess.image_bgr,
                [spec],
                mode=mode,
                gremlin_options=gremlin_opts,
                floodfill_options=flood_opts,
                tesselisk_options=tesselisk_opts,
                celmite_options=celmite_opts,
                include_remainder=False,
            )
            detail_info = single_stats["layer_details"][0] if single_stats.get("layer_details") else {"id": spec.name, "paths": 0}
            fname = f"layers/{detail_info['id']}.svg"
            zf.writestr(fname, single_svg)
            ys, xs = np.where(spec.mask)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(ys) else [0, 0, 0, 0]
            manifest_layers.append({
                "id": detail_info["id"],
                "name": spec.name,
                "file": fname,
                "paths": detail_info["paths"],
                "bbox": bbox,
            })
        zf.writestr("manifest.json", json.dumps({
            "width": w,
            "height": h,
            "engine": mode,
            "combined_file": "combined.svg",
            "layers": manifest_layers,
        }, indent=2))

    return Response(
        content=zip_buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="svgder_layers.zip"'},
    )


def _wrap_raster_preview_svg(bgr: np.ndarray, orig_w: int, orig_h: int) -> str:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode preview PNG.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {orig_w} {orig_h}" '
        f'width="{orig_w}" height="{orig_h}">'
        f'<image href="data:image/png;base64,{b64}" width="{orig_w}" height="{orig_h}" '
        f'preserveAspectRatio="none"/></svg>'
    )


@app.post("/api/preview")
async def api_preview(
    file: UploadFile | None = File(default=None),
    use_sample: bool = Form(default=False),
    mode: str = Form(default="gremlin"),
    colors: int = Form(default=24),
    tolerance: float = Form(default=0.85),
    background: str = Form(default="auto"),
    ink_on_top: bool = Form(default=True),
    canny_style: str = Form(default="ink"),
    stroke_width: float = Form(default=2.0),
    sigma: float = Form(default=0.33),
    n_blobs: int = Form(default=220),
    soft_gaussian: bool = Form(default=True),
    poly_points: int = Form(default=800),
    wireframe: bool = Form(default=False),
    flood_color_tol: float = Form(default=18.0),
    flood_edge_sens: float = Form(default=28.0),
    flood_min_area: float = Form(default=20.0),
    string_lines: int = Form(default=1200),
    string_pins: int = Form(default=360),
    string_ring_scale: float = Form(default=3.0),
    string_color: str = Form(default="color"),
    string_crop: str = Form(default="rect"),
    string_opacity: float = Form(default=0.30),
    tesselisk_merge_de: float = Form(default=4.5),
    tesselisk_rgf_sigma: float = Form(default=0.75),
    tesselisk_bridge_radius: int = Form(default=4),
    tesselisk_cutout: bool = Form(default=False),
    celmite_l_weight: float = Form(default=0.55),
    celmite_merge_de: float = Form(default=4.5),
    celmite_track: str = Form(default="bbox"),
    celmite_infect_px: int = Form(default=2),
) -> JSONResponse:
    if file is not None:
        raw = await file.read()
        img = _decode_image_bytes(raw)
    elif use_sample:
        sample = WORKSPACE_ROOT / "Ramapillar.jpeg"
        if not sample.exists():
            raise HTTPException(status_code=404, detail="Ramapillar.jpeg not found.")
        img = cv2.imread(str(sample), cv2.IMREAD_COLOR)
    else:
        raise HTTPException(status_code=400, detail="Provide an image file or set use_sample=true.")

    orig_h, orig_w = img.shape[:2]
    max_dim = max(orig_h, orig_w)
    if max_dim > 560:
        scale = 560.0 / max_dim
        small = cv2.resize(img, (max(1, int(orig_w * scale)), max(1, int(orig_h * scale))), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        small = img

    t0 = time.perf_counter()
    if mode == "gremlin":
        prev_bgr = preview_gremlin(
            small,
            GremlinOptions(
                colors=max(2, min(48, colors)),
                background=background,  # type: ignore[arg-type]
                ink_on_top=ink_on_top,
            ),
        )
        svg = _wrap_raster_preview_svg(prev_bgr, orig_w, orig_h)
    elif mode == "floodfill":
        scaled_area = max(4.0, flood_min_area * (scale * scale))
        prev_bgr = preview_floodfill(
            small,
            FloodFillOptions(
                color_tolerance=max(3.0, min(60.0, flood_color_tol)),
                edge_sensitivity=max(0.0, min(80.0, flood_edge_sens)),
                min_area=scaled_area,
            ),
        )
        svg = _wrap_raster_preview_svg(prev_bgr, orig_w, orig_h)
    elif mode == "canny":
        svg, _ = vectorize_canny(
            small,
            CannyOptions(
                sigma=max(0.05, min(0.9, sigma)),
                tolerance=max(0.2, min(5.0, tolerance)),
                stroke_width=max(0.5, min(10.0, stroke_width)),
                style=canny_style,  # type: ignore[arg-type]
            ),
        )
    elif mode == "blobs":
        svg, _ = vectorize_blobs(
            small,
            BlobOptions(
                n_blobs=max(20, min(160, n_blobs)),
                soft_gaussian=soft_gaussian,
            ),
        )
    elif mode == "lowpoly":
        svg, _ = vectorize_lowpoly(
            small,
            LowPolyOptions(
                points=max(80, min(1200, poly_points)),
                wireframe=wireframe,
            ),
        )
    elif mode == "stringart":
        svg, _ = vectorize_stringart(
            small,
            StringArtOptions(
                lines=max(50, min(300, string_lines)),
                pins=max(36, min(1080, string_pins)),
                ring_scale=max(1.0, min(6.0, string_ring_scale)),
                color_mode=string_color if string_color in ("color", "mono", "cmyk") else "color",  # type: ignore[arg-type]
                crop=string_crop if string_crop in ("rect", "circle") else "rect",  # type: ignore[arg-type]
                line_opacity=max(0.05, min(1.0, string_opacity)),
                work_size=160,
            ),
        )
    elif mode == "tesselisk":
        scaled_min_area = max(3.0, 12.0 * (scale * scale))
        prev_bgr = preview_tesselisk(
            small,
            TesseliskOptions(
                merge_delta_e=max(1.0, min(20.0, tesselisk_merge_de)),
                min_area=scaled_min_area,
                rgf_sigma=max(0.4, tesselisk_rgf_sigma * max(0.7, scale)),
                bridge_radius=max(0, int(round(tesselisk_bridge_radius * scale))),
                background=background,  # type: ignore[arg-type]
                ink_on_top=ink_on_top,
                cutout=tesselisk_cutout,
            ),
        )
        svg = _wrap_raster_preview_svg(prev_bgr, orig_w, orig_h)
    elif mode == "celmite":
        prev_bgr = preview_celmite(
            small,
            CelmiteOptions(
                l_weight=max(0.2, min(1.5, celmite_l_weight)),
                narrow_merge_de=max(1.5, min(12.0, celmite_merge_de)),
                track=celmite_track if celmite_track in ("bbox", "volume") else "bbox",  # type: ignore[arg-type]
                infect_px=max(0, min(6, celmite_infect_px)),
                background=background,  # type: ignore[arg-type]
            ),
        )
        svg = _wrap_raster_preview_svg(prev_bgr, orig_w, orig_h)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000)
    return JSONResponse({"svg": svg, "elapsed_ms": elapsed_ms, "mode": mode})


def _norm_mae_pct(orig_bgr: np.ndarray, approx_bgr: np.ndarray) -> float:
    o = orig_bgr.astype(np.float32)
    a = approx_bgr.astype(np.float32)
    mean_c = np.mean(o, axis=(0, 1), keepdims=True)
    base = float(np.sum(np.abs(o - mean_c)))
    err = float(np.sum(np.abs(o - a)))
    if base < 1.0:
        return 0.0 if err < 1.0 else 100.0
    return (err / base) * 100.0


@app.post("/api/autotune")
async def api_autotune(
    file: UploadFile | None = File(default=None),
    use_sample: bool = Form(default=False),
    mode: str = Form(default="gremlin"),
    background: str = Form(default="auto"),
    ink_on_top: bool = Form(default=True),
) -> JSONResponse:
    if file is not None:
        raw = await file.read()
        img = _decode_image_bytes(raw)
    elif use_sample:
        sample = WORKSPACE_ROOT / "Ramapillar.jpeg"
        if not sample.exists():
            raise HTTPException(status_code=404, detail="Ramapillar.jpeg not found.")
        img = cv2.imread(str(sample), cv2.IMREAD_COLOR)
    else:
        raise HTTPException(status_code=400, detail="Provide an image file or set use_sample=true.")

    orig_h, orig_w = img.shape[:2]
    max_dim = max(orig_h, orig_w)
    scale = min(1.0, 320.0 / max_dim)
    small = (
        cv2.resize(img, (max(1, int(orig_w * scale)), max(1, int(orig_h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else img
    )

    t0 = time.perf_counter()
    params: dict = {}

    # Estimate subject mask so large uniform backgrounds don't dilute metrics
    from svgder.engines.gremlin import _detect_background_mask

    small_lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    bg_mask, _ = _detect_background_mask(small_lab)
    fg_mask = ~bg_mask
    if float(np.mean(fg_mask)) < 0.05:
        fg_mask = np.ones(small.shape[:2], dtype=bool)

    if mode == "gremlin":
        best_loss = 1e9
        best_c = 24
        scaled_min_area = max(2.0, 14.0 * (scale * scale))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        lap_var = float(np.var(cv2.Laplacian(gray, cv2.CV_32F)[fg_mask]))
        for c in (16, 20, 24, 32, 44):
            prev = preview_gremlin(
                small,
                GremlinOptions(
                    colors=c,
                    min_area=scaled_min_area,
                    background=background,  # type: ignore[arg-type]
                    ink_on_top=ink_on_top,
                ),
            )
            diff_pct = _norm_mae_pct(small[fg_mask], prev[fg_mask]) if np.any(fg_mask) else _norm_mae_pct(small, prev)
            loss = diff_pct + 0.02 * c
            if loss < best_loss:
                best_loss = loss
                best_c = c
        best_tol = 0.65 if lap_var > 350.0 else 0.80
        params = {"colors": best_c, "tolerance": best_tol}
    elif mode == "floodfill":
        best_loss = 1e9
        fg_frac = float(np.mean(fg_mask))
        rec_area = 12 if fg_frac < 0.65 else 18
        best_pair = (14, 24, rec_area)
        for tol_v, edge_v in ((10, 20), (14, 24), (18, 28), (26, 36)):
            scaled_area = max(3.0, rec_area * (scale * scale))
            prev = preview_floodfill(
                small,
                FloodFillOptions(color_tolerance=float(tol_v), edge_sensitivity=float(edge_v), min_area=scaled_area),
            )
            diff_pct = _norm_mae_pct(small[fg_mask], prev[fg_mask]) if np.any(fg_mask) else _norm_mae_pct(small, prev)
            loss = diff_pct + max(0.0, (20.0 - tol_v) * 0.04)
            if loss < best_loss:
                best_loss = loss
                best_pair = (tol_v, edge_v, rec_area)
        params = {
            "flood_color_tol": best_pair[0],
            "flood_edge_sens": best_pair[1],
            "flood_min_area": best_pair[2],
        }
    elif mode == "canny":
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        med = float(np.median(gray[fg_mask]))
        best_sig = 0.33
        best_dist = 1e9
        for sig in (0.18, 0.27, 0.33, 0.45, 0.58):
            lo = int(max(0, (1.0 - sig) * med))
            hi = int(min(255, (1.0 + sig) * med))
            edges = cv2.Canny(gray, lo, hi)
            density = float(np.mean(edges[fg_mask] > 0))
            dist = abs(density - 0.085)
            if dist < best_dist:
                best_dist = dist
                best_sig = sig
        params = {"sigma": best_sig}
    elif mode == "lowpoly":
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        lap_var = float(np.var(lap[fg_mask]))
        pts = int(np.clip(350 + lap_var * 0.55, 350, 1800))
        pts = int(round(pts / 50.0) * 50)
        params = {"poly_points": pts}
    elif mode == "blobs":
        lab = small_lab.astype(np.float32)
        color_std = float(np.mean(np.std(lab[fg_mask], axis=0)))
        nb = int(np.clip(80 + color_std * 6.0, 100, 380))
        nb = int(round(nb / 20.0) * 20)
        params = {"n_blobs": nb}
    elif mode == "stringart":
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        lap_var = float(np.var(lap[fg_mask]))
        slines = int(np.clip(800 + lap_var * 0.45, 800, 2200))
        slines = int(round(slines / 100.0) * 100)
        params = {"string_lines": slines, "string_ring_scale": 3.0}
    elif mode == "tesselisk":
        from svgder.engines.tesselisk import _run_stages_0_to_2

        scaled_min_area = max(3.0, 12.0 * (scale * scale))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        lap_var = float(np.var(cv2.Laplacian(gray, cv2.CV_32F)[fg_mask]))
        est_res_de = 8.0 if lap_var < 500.0 else 8.5

        def _eval_tesselisk_cfg(merge_de: float, rgf_sig: float, bridge_r: int) -> float:
            opts_cand = TesseliskOptions(
                merge_delta_e=merge_de,
                min_area=scaled_min_area,
                rgf_sigma=max(0.4, rgf_sig * max(0.7, scale)),
                bridge_radius=max(0, int(round(bridge_r * scale))),
                background=background,  # type: ignore[arg-type]
                ink_on_top=ink_on_top,
            )
            _, _, _, bg_hex, comps, draw_order = _run_stages_0_to_2(small, opts_cand)
            sh, sw = small.shape[:2]
            if bg_hex and bg_hex.startswith("#") and len(bg_hex) == 7:
                hv = bg_hex.lstrip("#")
                bg_c = (int(hv[4:6], 16), int(hv[2:4], 16), int(hv[0:2], 16))
            else:
                bg_c = (255, 255, 255)
            prev = np.empty((sh, sw, 3), dtype=np.uint8)
            prev[:] = bg_c
            for idx in draw_order:
                c = comps[idx]
                cx, cy, cw, ch = c.bbox
                prev[cy : cy + ch, cx : cx + cw][c.local_mask > 0] = (c.rgb[2], c.rgb[1], c.rgb[0])
            diff_pct = _norm_mae_pct(small[fg_mask], prev[fg_mask]) if np.any(fg_mask) else _norm_mae_pct(small, prev)
            return diff_pct + 0.12 * float(np.sqrt(max(1, len(comps))))

        best_loss = 1e9
        best_merge = 4.5
        best_rgf = 0.75
        for merge_de in (3.0, 4.0, 5.5, 7.0):
            for rgf_sig in (0.6, 0.9):
                loss = _eval_tesselisk_cfg(merge_de, rgf_sig, 4)
                if loss < best_loss:
                    best_loss = loss
                    best_merge = merge_de
                    best_rgf = rgf_sig

        best_bridge = 4
        for bridge_r in (2, 4):
            loss = _eval_tesselisk_cfg(best_merge, best_rgf, bridge_r)
            if loss < best_loss:
                best_loss = loss
                best_bridge = bridge_r

        params = {
            "tesselisk_merge_de": best_merge,
            "tesselisk_rgf_sigma": best_rgf,
            "tesselisk_bridge_radius": best_bridge,
            "tesselisk_residual_passes": 1,
            "tesselisk_residual_de": est_res_de,
        }
    elif mode == "celmite":
        params = {
            "celmite_l_weight": 0.55,
            "celmite_merge_de": 4.5,
            "celmite_track": "bbox",
            "celmite_infect_px": 2,
        }
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000)
    return JSONResponse({"mode": mode, "params": params, "elapsed_ms": elapsed_ms})


@app.get("/api/segment/status")
def api_segment_status() -> JSONResponse:
    return JSONResponse(is_sam_available())


@app.get("/api/engines/status")
def api_engines_status() -> JSONResponse:
    return JSONResponse({"unlimited_svg": is_unlimited_svg_available()})


@app.post("/api/segment/init")
async def api_segment_init(
    file: UploadFile | None = File(default=None),
    use_sample: bool = Form(default=False),
    backend: str = Form(default="cv"),
) -> JSONResponse:
    if file is not None:
        raw = await file.read()
        img = _decode_image_bytes(raw)
    elif use_sample:
        sample = WORKSPACE_ROOT / "Ramapillar.jpeg"
        if not sample.exists():
            raise HTTPException(status_code=404, detail="Ramapillar.jpeg not found.")
        img = cv2.imread(str(sample), cv2.IMREAD_COLOR)
    else:
        raise HTTPException(status_code=400, detail="Provide an image file or set use_sample=true.")

    try:
        sess = get_session_store().init_session(img, backend=backend)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to initialize segmenter: {exc}") from exc

    h, w = sess.orig_size
    return JSONResponse({"session_id": sess.session_id, "backend": sess.backend, "width": w, "height": h})


@app.post("/api/segment/text")
def api_segment_text(payload: dict = Body(...)) -> JSONResponse:
    session_id = str(payload.get("session_id", ""))
    prompts = payload.get("prompts") or []
    threshold = float(payload.get("threshold", 0.25))
    punch_bg = bool(payload.get("punch_bg", True))
    if not session_id:
        raise HTTPException(status_code=400, detail="Missing session_id.")

    try:
        items = get_session_store().predict_text_layers(
            session_id,
            prompts=[str(p) for p in prompts],
            threshold=threshold,
            punch_bg=punch_bg,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    encoded = []
    for item in items:
        ok, buf = cv2.imencode(".png", item["mask"])
        if not ok:
            continue
        encoded.append({
            "id": item["id"],
            "name": item["name"],
            "mask_png_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
            "area_px": item["area_px"],
            "bbox": item["bbox"],
        })
    return JSONResponse({"layers": encoded})


@app.post("/api/segment/prompt")
def api_segment_prompt(payload: dict = Body(...)) -> JSONResponse:
    session_id = str(payload.get("session_id", ""))
    points = payload.get("points") or []
    box = payload.get("box")
    threshold = float(payload.get("threshold", 0.25))
    punch_bg = bool(payload.get("punch_bg", True))
    if not session_id:
        raise HTTPException(status_code=400, detail="Missing session_id.")

    try:
        mask = get_session_store().predict_mask(
            session_id,
            points=points,
            box=box,
            threshold=threshold,
            punch_bg=punch_bg,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    ok, buf = cv2.imencode(".png", mask)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode mask PNG.")
    ys, xs = np.where(mask > 0)
    area_px = int(len(ys))
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if area_px > 0 else [0, 0, 0, 0]
    return JSONResponse({
        "mask_png_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
        "area_px": area_px,
        "bbox": bbox,
    })


@app.post("/api/vectorize-layers")
def api_vectorize_layers(payload: dict = Body(...)) -> JSONResponse:
    session_id = str(payload.get("session_id", ""))
    mode = str(payload.get("mode", "gremlin"))
    include_remainder = bool(payload.get("include_remainder", False))
    raw_layers = payload.get("layers") or []
    opts_in = payload.get("options") or {}

    if mode not in SUPPORTED_LAYER_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Mode '{mode}' does not support masked layers. Use: {', '.join(SUPPORTED_LAYER_MODES)}",
        )
    sess = get_session_store().get_session(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Segment session not found or expired.")

    h, w = sess.orig_size
    specs: list[LayerSpec] = []
    for item in raw_layers:
        b64 = item.get("mask_png_b64", "")
        if not b64:
            continue
        raw_bytes = base64.b64decode(b64)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if decoded is None:
            raise HTTPException(status_code=400, detail=f"Invalid mask PNG for layer '{item.get('name', 'layer')}'.")
        if decoded.shape != (h, w):
            decoded = cv2.resize(decoded, (w, h), interpolation=cv2.INTER_NEAREST)
        specs.append(LayerSpec(
            id=item.get("id"),
            name=str(item.get("name") or "layer"),
            mask=decoded > 0,
        ))

    if not specs:
        raise HTTPException(status_code=400, detail="Provide at least one non-empty layer mask.")

    t0 = time.perf_counter()
    gremlin_opts = GremlinOptions(
        colors=max(2, min(48, int(opts_in.get("colors", 24)))),
        tolerance=max(0.2, min(5.0, float(opts_in.get("tolerance", 0.85)))),
        background="transparent",
        ink_on_top=bool(opts_in.get("ink_on_top", True)),
    )
    flood_opts = FloodFillOptions(
        color_tolerance=max(3.0, min(60.0, float(opts_in.get("flood_color_tol", 18.0)))),
        edge_sensitivity=max(0.0, min(80.0, float(opts_in.get("flood_edge_sens", 28.0)))),
        tolerance=max(0.2, min(5.0, float(opts_in.get("tolerance", 0.85)))),
        min_area=max(4.0, min(500.0, float(opts_in.get("flood_min_area", 20.0)))),
        max_stroke_width=max(2.0, min(30.0, float(opts_in.get("flood_max_stroke", 12.0)))),
        detect_strokes=bool(opts_in.get("flood_detect_strokes", True)),
    )
    tesselisk_opts = TesseliskOptions(
        merge_delta_e=max(1.0, min(20.0, float(opts_in.get("tesselisk_merge_de", 4.5)))),
        rgf_sigma=max(0.3, min(3.0, float(opts_in.get("tesselisk_rgf_sigma", 0.75)))),
        bridge_radius=max(0, min(24, int(opts_in.get("tesselisk_bridge_radius", 4)))),
        residual_passes=max(0, min(5, int(opts_in.get("tesselisk_residual_passes", 1)))),
        residual_delta_e=max(1.5, min(20.0, float(opts_in.get("tesselisk_residual_de", 8.5)))),
        tolerance=max(0.2, min(5.0, float(opts_in.get("tolerance", 0.85)))),
        background="transparent",
        ink_on_top=bool(opts_in.get("ink_on_top", True)),
        cutout=bool(opts_in.get("tesselisk_cutout", False)),
    )

    svg, stats = vectorize_layers(
        sess.image_bgr,
        specs,
        mode=mode,
        gremlin_options=gremlin_opts,
        floodfill_options=flood_opts,
        tesselisk_options=tesselisk_opts,
        include_remainder=include_remainder,
    )
    stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000)
    stats["bytes"] = len(svg.encode("utf-8"))
    return JSONResponse({"svg": svg, "stats": stats})


@app.post("/api/vectorize/stream")
async def api_vectorize_stream(
    file: UploadFile | None = File(default=None),
    use_sample: bool = Form(default=False),
    mode: str = Form(default="unlimited_svg"),
    max_new_tokens: int = Form(default=8192),
    mask_png_b64: str = Form(default=""),
) -> StreamingResponse:
    if mode != "unlimited_svg":
        raise HTTPException(status_code=400, detail="Streaming is only supported for unlimited_svg mode.")

    raw = await file.read() if file is not None else None
    _, work_img, _ = _prepare_work_image(raw, use_sample, mask_png_b64, mode)
    opts = UnlimitedSVGOptions(max_new_tokens=max(512, min(32768, max_new_tokens)))

    def _event_stream():
        t0 = time.perf_counter()
        try:
            for event in stream_unlimited_svg(work_img, opts):
                if event["type"] == "done":
                    stats = event["stats"]
                    stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000)
                    stats["bytes"] = len(event["svg"].encode("utf-8"))
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:  # noqa: BLE001
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/segment/auto")
def api_segment_auto(payload: dict = Body(...)) -> JSONResponse:
    session_id = str(payload.get("session_id", ""))
    detail = int(payload.get("detail", 5))
    auto_tune = bool(payload.get("auto_tune", False))
    threshold = float(payload.get("threshold", 0.25))
    punch_bg = bool(payload.get("punch_bg", True))
    if not session_id:
        raise HTTPException(status_code=400, detail="Missing session_id.")

    try:
        chosen_detail, segs = get_session_store().auto_segment(
            session_id,
            detail=detail,
            auto_tune=auto_tune,
            threshold=threshold,
            punch_bg=punch_bg,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    encoded = []
    for s in segs:
        ok, buf = cv2.imencode(".png", s["mask"])
        if not ok:
            continue
        encoded.append({
            "id": s["id"],
            "name": s.get("name", s["id"]),
            "mask_png_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
            "area_px": s["area_px"],
            "bbox": s["bbox"],
        })

    sess = get_session_store().get_session(session_id)
    tuned_d, tuned_thresh, tuned_bg = (
        sess.last_auto_params
        if (sess is not None and sess.last_auto_params is not None)
        else (chosen_detail, threshold, punch_bg)
    )
    return JSONResponse({
        "detail": tuned_d,
        "threshold": tuned_thresh,
        "punch_bg": tuned_bg,
        "segments": encoded,
    })


@app.post("/api/vectorize-layers-zip")
def api_vectorize_layers_zip(payload: dict = Body(...)) -> Response:
    session_id = str(payload.get("session_id", ""))
    mode = str(payload.get("mode", "gremlin"))
    include_remainder = bool(payload.get("include_remainder", False))
    raw_layers = payload.get("layers") or []
    opts_in = payload.get("options") or {}

    if mode not in SUPPORTED_LAYER_MODES:
        raise HTTPException(status_code=400, detail=f"Unsupported layer mode: {mode}")
    sess = get_session_store().get_session(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Segment session not found or expired.")

    h, w = sess.orig_size
    specs: list[LayerSpec] = []
    for item in raw_layers:
        b64 = item.get("mask_png_b64", "")
        if not b64:
            continue
        arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if decoded is None:
            continue
        if decoded.shape != (h, w):
            decoded = cv2.resize(decoded, (w, h), interpolation=cv2.INTER_NEAREST)
        specs.append(LayerSpec(id=item.get("id"), name=str(item.get("name") or "layer"), mask=decoded > 0))

    if not specs:
        raise HTTPException(status_code=400, detail="Provide at least one non-empty layer mask.")

    gremlin_opts = GremlinOptions(
        colors=max(2, min(48, int(opts_in.get("colors", 24)))),
        tolerance=max(0.2, min(5.0, float(opts_in.get("tolerance", 0.85)))),
        background="transparent",
        ink_on_top=bool(opts_in.get("ink_on_top", True)),
    )
    flood_opts = FloodFillOptions(
        color_tolerance=max(3.0, min(60.0, float(opts_in.get("flood_color_tol", 18.0)))),
        edge_sensitivity=max(0.0, min(80.0, float(opts_in.get("flood_edge_sens", 28.0)))),
        tolerance=max(0.2, min(5.0, float(opts_in.get("tolerance", 0.85)))),
        min_area=max(4.0, min(500.0, float(opts_in.get("flood_min_area", 20.0)))),
        max_stroke_width=max(2.0, min(30.0, float(opts_in.get("flood_max_stroke", 12.0)))),
        detect_strokes=bool(opts_in.get("flood_detect_strokes", True)),
    )
    tesselisk_opts = TesseliskOptions(
        merge_delta_e=max(1.0, min(20.0, float(opts_in.get("tesselisk_merge_de", 4.5)))),
        rgf_sigma=max(0.3, min(3.0, float(opts_in.get("tesselisk_rgf_sigma", 0.75)))),
        bridge_radius=max(0, min(24, int(opts_in.get("tesselisk_bridge_radius", 4)))),
        residual_passes=max(0, min(5, int(opts_in.get("tesselisk_residual_passes", 1)))),
        residual_delta_e=max(1.5, min(20.0, float(opts_in.get("tesselisk_residual_de", 8.5)))),
        tolerance=max(0.2, min(5.0, float(opts_in.get("tolerance", 0.85)))),
        background="transparent",
        ink_on_top=bool(opts_in.get("ink_on_top", True)),
        cutout=bool(opts_in.get("tesselisk_cutout", False)),
    )
    celmite_opts = CelmiteOptions(
        l_weight=max(0.2, min(1.5, float(opts_in.get("celmite_l_weight", 0.55)))),
        narrow_merge_de=max(1.5, min(12.0, float(opts_in.get("celmite_merge_de", 4.5)))),
        track=opts_in.get("celmite_track", "bbox") if opts_in.get("celmite_track", "bbox") in ("bbox", "volume") else "bbox",
        infect_px=max(0, min(6, int(opts_in.get("celmite_infect_px", 2)))),
        tolerance=max(0.2, min(5.0, float(opts_in.get("tolerance", 0.85)))),
        background="transparent",
    )

    combined_svg, combined_stats = vectorize_layers(
        sess.image_bgr,
        specs,
        mode=mode,
        gremlin_options=gremlin_opts,
        floodfill_options=flood_opts,
        tesselisk_options=tesselisk_opts,
        celmite_options=celmite_opts,
        include_remainder=include_remainder,
    )

    zip_buf = io.BytesIO()
    manifest_layers: list[dict] = []
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("combined.svg", combined_svg)
        for spec in specs:
            single_svg, single_stats = vectorize_layers(
                sess.image_bgr,
                [spec],
                mode=mode,
                gremlin_options=gremlin_opts,
                floodfill_options=flood_opts,
                tesselisk_options=tesselisk_opts,
                celmite_options=celmite_opts,
                include_remainder=False,
            )
            detail_info = single_stats["layer_details"][0] if single_stats.get("layer_details") else {"id": spec.name, "paths": 0}
            fname = f"layers/{detail_info['id']}.svg"
            zf.writestr(fname, single_svg)
            ys, xs = np.where(spec.mask)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(ys) else [0, 0, 0, 0]
            manifest_layers.append({
                "id": detail_info["id"],
                "name": spec.name,
                "file": fname,
                "paths": detail_info["paths"],
                "bbox": bbox,
            })
        zf.writestr("manifest.json", json.dumps({
            "width": w,
            "height": h,
            "engine": mode,
            "combined_file": "combined.svg",
            "layers": manifest_layers,
        }, indent=2))

    return Response(
        content=zip_buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="svgder_layers.zip"'},
    )


def run_server(host: str = "127.0.0.1", port: int = 8765) -> None:
    uvicorn.run(app, host=host, port=port, log_level="info")
