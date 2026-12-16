"""Celmite Phase 3: Tight-BBox Sub-Pixel Bezier SVG Vectorizer & Local Rasterizer QA.

Consumes the z-ordered, neighbor-infected `layer_maps` from `celmite_phase2.py`
(defaulting to the BBox track) and fits corner-preserving cubic Bezier SVG paths
using SVGder's production `svgder.curves` engine (`curves-rs` accelerated when built).

Outputs:
  - Layered SVG (`<g id="layer-0"> ... <g id="layer-N">` with `fill-rule="evenodd"`)
  - Exact Bezier-evaluated raster preview + pixel diff against the input raster.

Run standalone:
    .venv\\Scripts\\python.exe research/celmite_lab/celmite_phase3.py research/celmite_lab/cel-shading_13.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import time

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from svgder.curves import fit_closed_contour_to_commands, rgb_to_hex

from celmite_phase1 import run_celmite_phase1
from celmite_phase2 import run_celmite_phase2


# ---------------------------------------------------------------------------
# Tight-Crop Sub-Pixel Contour & Bezier Extraction
# ---------------------------------------------------------------------------

def _layer_tile_bboxes(c_map: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Return `(val, y0, y1, x0, x1)` for every positive tile present in one layer map."""
    ys, xs = np.nonzero(c_map > 0)
    if len(ys) == 0:
        return []
    vals = c_map[ys, xs]
    order = np.argsort(vals, kind="mergesort")
    s_vals = vals[order]
    s_ys = ys[order]
    s_xs = xs[order]

    uniq, starts = np.unique(s_vals, return_index=True)
    ends = np.append(starts[1:], len(s_vals))
    boxes: list[tuple[int, int, int, int, int]] = []
    for v, st, en in zip(uniq.tolist(), starts.tolist(), ends.tolist()):
        boxes.append((
            v,
            int(s_ys[st:en].min()),
            int(s_ys[st:en].max()) + 1,
            int(s_xs[st:en].min()),
            int(s_xs[st:en].max()) + 1,
        ))
    return boxes


def _crop_mask_to_svg_paths(
    crop_mask_u8: np.ndarray,
    x0: int,
    y0: int,
    full_w: int,
    full_h: int,
    tolerance: float = 0.85,
    corner_angle_deg: float = 42.0,
    min_area: float = 2.5,
    upscale: int = 2,
    smooth_sigma: float = 0.55,
) -> list[str]:
    """Fit sub-pixel smooth outer+hole Bezier path(s) for a tight bbox mask and shift to canvas coords."""
    if np.count_nonzero(crop_mask_u8) == 0:
        return []

    ch, cw = crop_mask_u8.shape[:2]
    touches_top = y0 == 0
    touches_bot = (y0 + ch) >= full_h
    touches_left = x0 == 0
    touches_right = (x0 + cw) >= full_w

    pad = 2
    if upscale > 1:
        padded = cv2.copyMakeBorder(crop_mask_u8, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        # Replicate real image-edge rows/cols inside pad so blur doesn't round corners off [0..W, 0..H]
        if touches_top:
            padded[:pad, :] = padded[pad : pad + 1, :]
        if touches_bot:
            padded[-pad:, :] = padded[-pad - 1 : -pad, :]
        if touches_left:
            padded[:, :pad] = padded[:, pad : pad + 1]
        if touches_right:
            padded[:, -pad:] = padded[:, -pad - 1 : -pad]

        up = cv2.resize(
            padded,
            ((cw + 2 * pad) * upscale, (ch + 2 * pad) * upscale),
            interpolation=cv2.INTER_LINEAR,
        )
        if smooth_sigma > 0:
            up = cv2.GaussianBlur(up, (0, 0), smooth_sigma * upscale)
        _, binary = cv2.threshold(up, 127, 255, cv2.THRESH_BINARY)
        offset = float(pad)
    else:
        binary = cv2.copyMakeBorder(crop_mask_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        offset = 1.0

    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return []

    hier = hierarchy[0]
    scale_f = float(upscale)
    min_area_scaled = min_area * (scale_f * scale_f)

    outer_groups: dict[int, list[int]] = {}
    for idx, c in enumerate(contours):
        parent = int(hier[idx][3])
        area = cv2.contourArea(c)
        if parent == -1:
            if area >= min_area_scaled:
                outer_groups[idx] = []
        elif parent in outer_groups and area >= max(3.0, min_area_scaled * 0.35):
            outer_groups[parent].append(idx)

    paths: list[str] = []
    for outer_idx, hole_indices in outer_groups.items():
        subpaths: list[str] = []
        for c_idx in (outer_idx, *hole_indices):
            raw = contours[c_idx].reshape(-1, 2).astype(np.float64)
            pts = (raw + 0.5) / scale_f - offset
            pts[:, 0] = np.clip(pts[:, 0] + float(x0), 0.0, float(full_w))
            pts[:, 1] = np.clip(pts[:, 1] + float(y0), 0.0, float(full_h))
            d = fit_closed_contour_to_commands(
                pts,
                tolerance=tolerance,
                corner_angle_deg=corner_angle_deg,
                closed=True,
            )
            if d:
                subpaths.append(d)
        if subpaths:
            paths.append(" ".join(subpaths))
    return paths


# ---------------------------------------------------------------------------
# Fast Pure-NumPy / OpenCV Bezier SVG Evaluator for Local Diff QA
# ---------------------------------------------------------------------------

_CMD_TOKEN_RE = re.compile(r"[MLCZ]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _flatten_svg_path_polys(d_str: str, scale: int = 2, bez_steps: int = 6) -> list[np.ndarray]:
    """Flatten M/L/C/Z path string (even-odd compound subpaths) into int32 scaled polygons."""
    tokens = _CMD_TOKEN_RE.findall(d_str)
    polys: list[np.ndarray] = []
    cur_pts: list[tuple[float, float]] = []
    cx, cy = 0.0, 0.0
    i = 0
    cmd = ""
    ts = np.linspace(0.0, 1.0, bez_steps + 1, dtype=np.float32)[1:]
    omt = 1.0 - ts
    w0 = omt * omt * omt
    w1 = 3.0 * omt * omt * ts
    w2 = 3.0 * omt * ts * ts
    w3 = ts * ts * ts

    n_tok = len(tokens)
    while i < n_tok:
        tok = tokens[i]
        if tok in ("M", "L", "C", "Z"):
            cmd = tok
            i += 1
            if cmd == "Z":
                if len(cur_pts) >= 3:
                    arr = np.round(np.array(cur_pts, dtype=np.float32) * scale).astype(np.int32)
                    polys.append(arr)
                cur_pts = []
            continue

        if cmd == "M":
            if len(cur_pts) >= 3:
                polys.append(np.round(np.array(cur_pts, dtype=np.float32) * scale).astype(np.int32))
                cur_pts = []
            cx, cy = float(tokens[i]), float(tokens[i + 1])
            cur_pts.append((cx, cy))
            i += 2
            cmd = "L"
        elif cmd == "L":
            cx, cy = float(tokens[i]), float(tokens[i + 1])
            cur_pts.append((cx, cy))
            i += 2
        elif cmd == "C":
            x1, y1 = float(tokens[i]), float(tokens[i + 1])
            x2, y2 = float(tokens[i + 2]), float(tokens[i + 3])
            x3, y3 = float(tokens[i + 4]), float(tokens[i + 5])
            px = w0 * cx + w1 * x1 + w2 * x2 + w3 * x3
            py = w0 * cy + w1 * y1 + w2 * y2 + w3 * y3
            cur_pts.extend(zip(px.tolist(), py.tolist()))
            cx, cy = x3, y3
            i += 6
        else:
            i += 1

    if len(cur_pts) >= 3:
        polys.append(np.round(np.array(cur_pts, dtype=np.float32) * scale).astype(np.int32))
    return polys


def _rasterize_layered_svg(
    w: int,
    h: int,
    backdrop_rgb: tuple[int, int, int],
    layers_paths: list[list[tuple[str, tuple[int, int, int], str]]],
    ssaa: int = 2,
) -> np.ndarray:
    """Render our generated cubic Bezier SVG bottom-up at `ssaa`x supersampling -> uint8 BGR."""
    sh, sw = h * ssaa, w * ssaa
    canvas = np.empty((sh, sw, 3), dtype=np.uint8)
    canvas[:, :] = np.array([backdrop_rgb[2], backdrop_rgb[1], backdrop_rgb[0]], dtype=np.uint8)

    for layer_items in layers_paths:
        for d_str, rgb, _hex in layer_items:
            polys = _flatten_svg_path_polys(d_str, scale=ssaa, bez_steps=6)
            if polys:
                bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
                cv2.fillPoly(canvas, polys, bgr, lineType=cv2.LINE_AA)

    if ssaa > 1:
        return cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
    return canvas


# ---------------------------------------------------------------------------
# Public Celmite Phase 3 Pipeline
# ---------------------------------------------------------------------------

def run_celmite_phase3(
    image_bgr: np.ndarray,
    s1_res: dict | None = None,
    s2_res: dict | None = None,
    track: str = "bbox",
    tolerance: float = 0.85,
    corner_angle_deg: float = 42.0,
    min_area: float = 2.5,
    upscale: int = 2,
    smooth_sigma: float = 0.55,
    infect_px: int = 2,
    enclosure_ratio: float = 0.65,
) -> dict:
    """Vectorize Celmite Phase 2 layer maps into a z-ordered layered SVG + rasterized QA."""
    t0 = time.perf_counter()
    h, w = image_bgr.shape[:2]

    s1 = s1_res if s1_res is not None else run_celmite_phase1(image_bgr)
    if s2_res is not None and s2_res.get("active_track") == track:
        s2 = s2_res
    else:
        s2 = run_celmite_phase2(
            image_bgr, s1_res=s1, enclosure_ratio=enclosure_ratio, infect_px=infect_px, active_track=track
        )
    t_prep = time.perf_counter()

    layer_maps: list[np.ndarray] = s2["layer_maps"]
    palette_rgb: np.ndarray = s2["palette_rgb"]
    rmap: np.ndarray = s2["rmap"]

    # Pick most frequent outer-border color as solid fallback backdrop behind Layer 0
    border_ids = np.concatenate([rmap[0, :], rmap[-1, :], rmap[:, 0], rmap[:, -1]])
    b_uniq, b_cnt = np.unique(border_ids, return_counts=True)
    bg_tile = int(b_uniq[np.argmax(b_cnt)])
    backdrop_rgb = (int(palette_rgb[bg_tile, 0]), int(palette_rgb[bg_tile, 1]), int(palette_rgb[bg_tile, 2]))
    backdrop_hex = rgb_to_hex(backdrop_rgb)

    layers_paths: list[list[tuple[str, tuple[int, int, int], str]]] = []
    svg_lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        f'  <rect width="{w}" height="{h}" fill="{backdrop_hex}"/>',
    ]

    total_paths = 0
    pad_crop = 4
    for L_idx, c_map in enumerate(layer_maps):
        boxes = _layer_tile_bboxes(c_map)
        if not boxes:
            layers_paths.append([])
            continue

        layer_items: list[tuple[str, tuple[int, int, int], str]] = []
        svg_lines.append(f'  <g id="layer-{L_idx}">')
        for val, y0, y1, x0, x1 in boxes:
            tile_id = val - 1
            rgb = (int(palette_rgb[tile_id, 0]), int(palette_rgb[tile_id, 1]), int(palette_rgb[tile_id, 2]))
            hex_c = rgb_to_hex(rgb)
            cy0 = max(0, y0 - pad_crop)
            cy1 = min(h, y1 + pad_crop)
            cx0 = max(0, x0 - pad_crop)
            cx1 = min(w, x1 + pad_crop)
            sub_u8 = np.where(c_map[cy0:cy1, cx0:cx1] == val, 255, 0).astype(np.uint8)
            d_list = _crop_mask_to_svg_paths(
                sub_u8,
                cx0,
                cy0,
                w,
                h,
                tolerance=tolerance,
                corner_angle_deg=corner_angle_deg,
                min_area=min_area,
                upscale=upscale,
                smooth_sigma=smooth_sigma,
            )
            for d_str in d_list:
                layer_items.append((d_str, rgb, hex_c))
                svg_lines.append(f'    <path d="{d_str}" fill="{hex_c}" fill-rule="evenodd"/>')
                total_paths += 1
        svg_lines.append("  </g>")
        layers_paths.append(layer_items)

    svg_lines.append("</svg>")
    svg_text = "\n".join(svg_lines)
    t_fit = time.perf_counter()

    rendered_bgr = _rasterize_layered_svg(w, h, backdrop_rgb, layers_paths, ssaa=2)
    t_rast = time.perf_counter()

    diff_abs = np.abs(image_bgr.astype(np.float32) - rendered_bgr.astype(np.float32))
    mean_rgb_diff_pct = float(diff_abs.mean() / 255.0 * 100.0)
    amp_diff_bgr = np.clip(diff_abs * 5.0, 0, 255).astype(np.uint8)

    return {
        "svg_text": svg_text,
        "byte_size": len(svg_text.encode("utf-8")),
        "path_count": total_paths,
        "layer_count": sum(1 for x in layers_paths if x),
        "track": track,
        "rendered_bgr": rendered_bgr,
        "amp_diff_bgr": amp_diff_bgr,
        "mean_rgb_diff_pct": round(mean_rgb_diff_pct, 3),
        "prep_ms": round((t_prep - t0) * 1000.0, 1),
        "fit_ms": round((t_fit - t_prep) * 1000.0, 1),
        "rast_ms": round((t_rast - t_fit) * 1000.0, 1),
        "total_ms": round((t_rast - t0) * 1000.0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Celmite Phase 3: Layered Cubic Bezier SVG")
    parser.add_argument("image", type=Path)
    parser.add_argument("--track", choices=("bbox", "volume"), default="bbox")
    parser.add_argument("--tol", type=float, default=0.85)
    parser.add_argument("--out-svg", type=Path, default=Path("research/celmite_lab/outputs/celmite_output.svg"))
    args = parser.parse_args()

    img = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")

    res = run_celmite_phase3(img, track=args.track, tolerance=args.tol)
    args.out_svg.parent.mkdir(parents=True, exist_ok=True)
    args.out_svg.write_text(res["svg_text"], encoding="utf-8")
    cv2.imwrite(str(args.out_svg.with_name("celmite_phase3_rendered.png")), res["rendered_bgr"])

    kb = res["byte_size"] / 1024.0
    print(f"Celmite Phase 3 ({res['track']}) -> {args.out_svg}")
    print(
        f"  Paths: {res['path_count']:,} across {res['layer_count']} non-empty layers | "
        f"Size: {kb:.1f} KB ({res['byte_size']:,} bytes)"
    )
    print(
        f"  Timings: prep={res['prep_ms']:.0f}ms | fit={res['fit_ms']:.0f}ms | "
        f"raster_qa={res['rast_ms']:.0f}ms | Mean RGB diff: {res['mean_rgb_diff_pct']:.3f}%"
    )


if __name__ == "__main__":
    main()
