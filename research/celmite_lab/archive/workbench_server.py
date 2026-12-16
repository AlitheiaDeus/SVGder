"""Interactive Raster Lab Server for Step 1 Colour & Island Exploration.

Run:
    .venv\\Scripts\\python.exe scratch/raster_lab/workbench_server.py --port 8766
"""

from __future__ import annotations

import argparse
import base64
from pathlib import Path
import threading

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
import numpy as np
from pydantic import BaseModel
import uvicorn

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent.parent
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

app = FastAPI(title="SVGder Raster Lab Workbench")

_LOCK = threading.Lock()
_CUSTOM_IMAGES: dict[str, np.ndarray] = {}


def _list_images() -> list[str]:
    names: list[str] = []
    for folder in (LAB_DIR, REPO_ROOT / "test_library"):
        if folder.is_dir():
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(("panel_", "auto_panel_", "hue_panel_", "step1_", "color_wheel")):
                    rel = p.name if folder == LAB_DIR else f"test_library/{p.name}"
                    if rel not in names:
                        names.append(rel)
    for k in _CUSTOM_IMAGES:
        if k not in names:
            names.append(k)
    return names


def _load_image(name: str) -> np.ndarray:
    if name in _CUSTOM_IMAGES:
        return _CUSTOM_IMAGES[name]
    p = (REPO_ROOT / name) if name.startswith("test_library/") else (LAB_DIR / name)
    if not p.is_file():
        raise HTTPException(status_code=404, detail=f"Image not found: {name}")
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {name}")
    return img


def _bgr_to_lab_std(bgr_u8: np.ndarray) -> np.ndarray:
    lab_cv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = np.empty_like(lab_cv)
    out[..., 0] = lab_cv[..., 0] * (100.0 / 255.0)
    out[..., 1] = lab_cv[..., 1] - 128.0
    out[..., 2] = lab_cv[..., 2] - 128.0
    return out


def _lab_std_to_rgb_u8(lab_std: np.ndarray) -> np.ndarray:
    reshaped = False
    orig_shape = lab_std.shape
    arr = lab_std[:, None, :] if lab_std.ndim == 2 else lab_std
    if lab_std.ndim == 2:
        reshaped = True
    lab_cv = np.empty_like(arr, dtype=np.float32)
    lab_cv[..., 0] = np.clip(arr[..., 0] * (255.0 / 100.0), 0.0, 255.0)
    lab_cv[..., 1] = np.clip(arr[..., 1] + 128.0, 0.0, 255.0)
    lab_cv[..., 2] = np.clip(arr[..., 2] + 128.0, 0.0, 255.0)
    rgb = cv2.cvtColor(lab_cv.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return rgb.reshape(orig_shape) if reshaped else rgb


def _ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = np.power(C_bar, 7)
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7 + 1e-12)))
    a1_p, a2_p = (1.0 + G) * a1, (1.0 + G) * a2
    C1_p, C2_p = np.hypot(a1_p, b1), np.hypot(a2_p, b2)
    h1_p = np.degrees(np.arctan2(b1, a1_p)) % 360.0
    h2_p = np.degrees(np.arctan2(b2, a2_p)) % 360.0
    dL_p, dC_p = L2 - L1, C2_p - C1_p
    prod_C = C1_p * C2_p
    dh_raw = h2_p - h1_p
    dh_p = np.where(prod_C < 1e-6, 0.0, np.where(np.abs(dh_raw) <= 180.0, dh_raw, np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0)))
    dH_p = 2.0 * np.sqrt(np.maximum(prod_C, 0.0)) * np.sin(np.radians(0.5 * dh_p))
    L_bar_p, C_bar_p = 0.5 * (L1 + L2), 0.5 * (C1_p + C2_p)
    h_sum = h1_p + h2_p
    h_bar_p = np.where(prod_C < 1e-6, h_sum, np.where(np.abs(h1_p - h2_p) <= 180.0, 0.5 * h_sum, np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0))))
    T = 1.0 - 0.17 * np.cos(np.radians(h_bar_p - 30.0)) + 0.24 * np.cos(np.radians(2.0 * h_bar_p)) + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0)) - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    d_theta = 30.0 * np.exp(-np.power((h_bar_p - 275.0) / 25.0, 2))
    C_bar_p7 = np.power(C_bar_p, 7)
    R_C = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7 + 1e-12))
    S_L = 1.0 + (0.015 * np.power(L_bar_p - 50.0, 2)) / np.sqrt(20.0 + np.power(L_bar_p - 50.0, 2))
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C
    return np.sqrt(np.power(dL_p / S_L, 2) + np.power(dC_p / S_C, 2) + np.power(dH_p / S_H, 2) + R_T * (dC_p / S_C) * (dH_p / S_H))


def _encode_png_b64(img_bgr_or_gray: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr_or_gray)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _process_image(image_bgr: np.ndarray, smooth: float, merge_strength: float, min_island: int) -> dict:
    h, w = image_bgr.shape[:2]

    # 1. Edge-preserving noise smoothing
    if smooth > 0.0:
        sigma_c = 8.0 + smooth * 32.0
        work_bgr = cv2.bilateralFilter(image_bgr, d=5, sigmaColor=sigma_c, sigmaSpace=4)
    else:
        work_bgr = image_bgr

    work_lab = _bgr_to_lab_std(work_bgr)
    flat_lab = work_lab.reshape(-1, 3)

    # 2. Flat interior mask (ignore 1-2px edge transitions)
    wdx = np.pad(np.linalg.norm(work_lab[:, 1:, :] - work_lab[:, :-1, :], axis=-1), ((0, 0), (0, 1)), mode="edge")
    wdy = np.pad(np.linalg.norm(work_lab[1:, :, :] - work_lab[:-1, :, :], axis=-1), ((0, 1), (0, 0)), mode="edge")
    wdx_l = np.pad(wdx[:, :-1], ((0, 0), (1, 0)), mode="edge")
    wdy_u = np.pad(wdy[:-1, :], ((1, 0), (0, 0)), mode="edge")
    local_edge = np.maximum(np.maximum(wdx, wdy), np.maximum(wdx_l, wdy_u)).ravel()
    is_flat = local_edge <= (3.5 + smooth * 3.0)
    if float(np.mean(is_flat)) < 0.25:
        is_flat = local_edge <= float(np.percentile(local_edge, 50))
    pool_lab = flat_lab[is_flat]

    # 3. 3D CIELAB density peaks
    bin_step = 2.0 + merge_strength * 2.0
    q = np.round(pool_lab / bin_step).astype(np.int32)
    uniq_q, inv, bin_counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    bin_labs = np.zeros((len(uniq_q), 3), dtype=np.float32)
    np.add.at(bin_labs, inv, pool_lab)
    bin_labs /= bin_counts[:, None]

    coord_to_idx = {tuple(c): i for i, c in enumerate(uniq_q.tolist())}
    smooth_counts = np.zeros(len(uniq_q), dtype=np.float32)
    offsets = [(dl, da, db) for dl in (-1, 0, 1) for da in (-1, 0, 1) for db in (-1, 0, 1)]
    for i, (ql, qa, qb) in enumerate(uniq_q.tolist()):
        s = 0.0
        for dl, da, db in offsets:
            j = coord_to_idx.get((ql + dl, qa + da, qb + db))
            if j is not None:
                s += float(bin_counts[j]) * (2.0 if (dl == 0 and da == 0 and db == 0) else 1.0)
        smooth_counts[i] = s

    min_support = max(20.0, len(pool_lab) * 0.0002)
    peak_indices: list[int] = []
    for i, (ql, qa, qb) in enumerate(uniq_q.tolist()):
        sc = smooth_counts[i]
        if sc < min_support:
            continue
        if all(
            (j := coord_to_idx.get((ql + dl, qa + da, qb + db))) is None or smooth_counts[j] <= sc
            for dl, da, db in offsets
            if not (dl == 0 and da == 0 and db == 0)
        ):
            peak_indices.append(i)

    if not peak_indices:
        peak_indices = [int(np.argmax(smooth_counts))]

    peak_indices.sort(key=lambda idx: -smooth_counts[idx])
    merge_rad = 3.0 + merge_strength * 9.0
    peaks: list[np.ndarray] = []
    peak_w: list[float] = []
    for idx in peak_indices:
        p = bin_labs[idx]
        w_i = float(smooth_counts[idx])
        if not peaks:
            peaks.append(p)
            peak_w.append(w_i)
            continue
        dists = _ciede2000(np.array(peaks, dtype=np.float32), np.broadcast_to(p[None, :], (len(peaks), 3)))
        nearest = int(np.argmin(dists))
        if dists[nearest] <= merge_rad:
            tot = peak_w[nearest] + w_i
            peaks[nearest] = (peaks[nearest] * peak_w[nearest] + p * w_i) / tot
            peak_w[nearest] = tot
        else:
            peaks.append(p)
            peak_w.append(w_i)

    palette = np.array(peaks[:250], dtype=np.float32)

    # Assign all pixels
    n = len(flat_lab)
    best_idx = np.empty(n, dtype=np.int32)
    for start in range(0, n, 200_000):
        end = min(n, start + 200_000)
        d = np.linalg.norm(flat_lab[start:end, None, :] - palette[None, :, :], axis=-1)
        best_idx[start:end] = np.argmin(d, axis=1)
    label_map = best_idx.reshape(h, w)

    # 4. Absorb small islands < min_island
    if min_island > 1:
        for lbl in np.unique(label_map):
            mask = (label_map == lbl).astype(np.uint8)
            num, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for k in range(1, num):
                if int(stats[k, cv2.CC_STAT_AREA]) >= min_island:
                    continue
                x, y, bw, bh, _ = (int(v) for v in stats[k])
                x0, y0 = max(0, x - 1), max(0, y - 1)
                x1, y1 = min(w, x + bw + 1), min(h, y + bh + 1)
                sub_cc = cc[y0:y1, x0:x1] == k
                dil = cv2.dilate(sub_cc.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
                sub_lbl = label_map[y0:y1, x0:x1]
                nbrs = sub_lbl[dil & (~sub_cc)]
                nbrs = nbrs[nbrs != lbl]
                if len(nbrs) > 0:
                    vals, cnts = np.unique(nbrs, return_counts=True)
                    sub_lbl[sub_cc] = int(vals[int(np.argmax(cnts))])

    # Sort palette by area descending and count islands per color
    counts = np.bincount(label_map.ravel(), minlength=len(palette))
    keep = counts > 0
    kept_ids = np.flatnonzero(keep)
    counts = counts[keep]
    palette = palette[keep]
    order = np.argsort(-counts)
    palette = palette[order]
    counts = counts[order]
    old_to_new = np.full(len(keep), -1, dtype=np.int32)
    for new_id, old_id in enumerate(kept_ids[order]):
        old_to_new[old_id] = new_id
    label_map = old_to_new[label_map]

    palette_rgb = _lab_std_to_rgb_u8(palette)
    mapped_rgb = palette_rgb[label_map]
    mapped_bgr = cv2.cvtColor(mapped_rgb, cv2.COLOR_RGB2BGR)

    # Build Islands view (each connected component gets a distinct tint) + Borders view
    rng = np.random.default_rng(123)
    islands_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    island_counts: list[int] = []
    for cid in range(len(palette)):
        num, cc = cv2.connectedComponents((label_map == cid).astype(np.uint8), connectivity=8)
        island_counts.append(max(0, num - 1))
        lut = rng.integers(45, 245, size=(num, 3), dtype=np.uint8)
        lut[0] = 0
        mask_c = cc > 0
        islands_bgr[mask_c] = lut[cc[mask_c]]

    # Borders view: 1px boundaries where label_map changes, overlaid on dimmed original
    border = np.zeros((h, w), dtype=bool)
    border[:, :-1] |= label_map[:, 1:] != label_map[:, :-1]
    border[:-1, :] |= label_map[1:, :] != label_map[:-1, :]
    borders_bgr = (image_bgr.astype(np.float32) * 0.35).astype(np.uint8)
    borders_bgr[border] = np.array([0, 240, 255], dtype=np.uint8)

    total_pix = h * w
    palette_meta = []
    for cid, (rgb, cnt, n_isl) in enumerate(zip(palette_rgb, counts, island_counts)):
        palette_meta.append(
            {
                "id": cid,
                "hex": f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}",
                "pct": round(100.0 * int(cnt) / total_pix, 2),
                "pixels": int(cnt),
                "islands": int(n_isl),
            }
        )

    return {
        "width": w,
        "height": h,
        "total_islands": sum(island_counts),
        "palette": palette_meta,
        "mapped_url": _encode_png_b64(mapped_bgr),
        "islands_url": _encode_png_b64(islands_bgr),
        "borders_url": _encode_png_b64(borders_bgr),
        "labels_url": _encode_png_b64(label_map.astype(np.uint8)),
    }


class ProcessReq(BaseModel):
    image: str = "cel-shading_13.jpg"
    smooth: float = 0.35
    merge_strength: float = 0.45
    min_island: int = 9


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (LAB_DIR / "workbench.html").read_text(encoding="utf-8")


@app.get("/api/images")
def list_images() -> dict:
    return {"images": _list_images()}


@app.get("/api/image")
def get_image(name: str = "cel-shading_13.jpg") -> FileResponse:
    p = (REPO_ROOT / name) if name.startswith("test_library/") else (LAB_DIR / name)
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(p)


@app.post("/api/upload")
async def upload_image(file: UploadFile = File(...)) -> dict:
    data = await file.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image")
    key = f"upload:{file.filename or 'image.png'}"
    _CUSTOM_IMAGES[key] = img
    return {"name": key, "original_url": _encode_png_b64(img)}


@app.post("/api/process")
def process(req: ProcessReq) -> dict:
    with _LOCK:
        img = _load_image(req.image)
        res = _process_image(img, req.smooth, req.merge_strength, req.min_island)
        if req.image.startswith("upload:"):
            res["original_url"] = _encode_png_b64(img)
        return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
